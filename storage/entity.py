"""Entity matching + personal isolation — the hard privacy boundary.

PERSONAL ISOLATION IS A CORE PART of the engine's contract: one person's
memory (facts, files, prompt sections, anything entity-scoped) must NEVER
enter another person's context — not in selection, not in fetch, not in
recall, not in the preload fast path.

Design (mirrors never_include's enforcement style — structural, not
prompt-based):
  - every entity-scoped item carries entity_id; entity_id == '' means
    GLOBAL/SHARED (tools, system prompt sections) and stays visible to all.
  - entity_guard(item_entity_id, run_entity_id) is the single decision
    function used by EVERY path that can move item content into a context:
    engine candidate scoping, FETCH, fetch_hidden_context, fetch_pages.
  - a cross-entity request is REFUSED loudly (IsolationViolation /
    refusal reasons), never silently dropped and never served.

Entity matching (EntityResolver) is DETERMINISTIC by design — no LLM, no
network, no probabilistic linkage without an explicit embedding gate:
  - normalize_name: unicode NFKD, accent strip, casefold, punctuation
    collapse, whitespace squeeze (stable across processes)
  - entity_id_for: 'e:' + sha256(normalized)[:16] — same person name always
    maps to the same id; no central sequence, safe across shards
  - resolution order: exact canonical -> alias table -> (optional) embedding
    cosine >= threshold, with the threshold configurable and the linkage
    RECORDED as an alias so later resolutions are exact again

This module is a LEAF (stdlib only): imported by engine/runtime.py and
the storage tier — it must never import compiler, storage clients, or
http.
"""
from __future__ import annotations

import hashlib
import math
import unicodedata
from dataclasses import dataclass, field


class IsolationViolation(Exception):
    """A cross-entity access was attempted. Raised by guards; refused
    (never raised silently) by recall paths, which log + count it instead."""


def normalize_name(name: str) -> str:
    """Deterministic name normalization: NFKD, strip combining marks
    (accents), casefold, drop punctuation, squeeze whitespace."""
    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    lowered = stripped.casefold()
    cleaned = "".join(ch if (ch.isalnum() or ch.isspace()) else " "
                      for ch in lowered)
    return " ".join(cleaned.split())


def entity_id_for(name: str) -> str:
    """Stable entity id from a canonical name: 'e:' + sha256[:16].
    Same input -> same id, across processes and runs (no PYTHONHASHSEED
    dependence: sha256, not hash())."""
    norm = normalize_name(name)
    if not norm:
        raise ValueError("cannot derive an entity id from an empty name")
    return "e:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class EntityRecord:
    """A registered person/tenant. aliases are additional names that resolve
    to the same entity (recorded by link_alias after a gated fuzzy match)."""
    entity_id: str
    canonical_name: str
    aliases: tuple[str, ...] = ()

    def all_names(self) -> tuple[str, ...]:
        return (self.canonical_name,) + tuple(self.aliases)


@dataclass
class EntityRegistry:
    """In-memory registry of known entities (loaded from the entities
    table by callers that have a durable tier; the pure logic is here)."""
    entities: dict[str, EntityRecord] = field(default_factory=dict)

    def register(self, canonical_name: str,
                 aliases: tuple[str, ...] = ()) -> EntityRecord:
        eid = entity_id_for(canonical_name)
        rec = EntityRecord(entity_id=eid, canonical_name=canonical_name,
                           aliases=tuple(aliases))
        self.entities[eid] = rec
        return rec

    def link_alias(self, entity_id: str, alias: str) -> None:
        """Record an alias after a (caller-gated) fuzzy match so future
        resolutions are exact. Refuses to add an alias that would collide
        with another entity's canonical name."""
        if entity_id not in self.entities:
            raise KeyError(f"unknown entity {entity_id!r}")
        norm = normalize_name(alias)
        if not norm:
            raise ValueError("empty alias")
        for other in self.entities.values():
            if other.entity_id != entity_id:
                if normalize_name(other.canonical_name) == norm:
                    raise IsolationViolation(
                        f"alias {alias!r} is another entity's canonical "
                        f"name ({other.canonical_name!r})")
        rec = self.entities[entity_id]
        if norm not in (normalize_name(a) for a in rec.aliases):
            self.entities[entity_id] = EntityRecord(
                entity_id=rec.entity_id,
                canonical_name=rec.canonical_name,
                aliases=rec.aliases + (alias,))


class EntityResolver:
    """Deterministic entity matching. resolve() is exact-only (normalized
    canonical + alias); fuzzy_link() is the OPTIONAL embedding-gated path
    (threshold default 0.92 — conservative; caller records the link)."""

    def __init__(self, threshold: float = 0.92):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold

    def resolve(self, name: str,
                registry: EntityRegistry) -> str | None:
        """Exact match on normalized canonical names, then aliases.
        Returns entity_id or None. Pure: same inputs -> same answer."""
        norm = normalize_name(name)
        if not norm:
            return None
        for rec in registry.entities.values():
            if normalize_name(rec.canonical_name) == norm:
                return rec.entity_id
        for rec in registry.entities.values():
            if any(normalize_name(a) == norm for a in rec.aliases):
                return rec.entity_id
        return None

    def fuzzy_link(self, name: str, name_embedding: list[float],
                   registry: EntityRegistry,
                   embeddings: dict[str, list[float]],
                   ) -> str | None:
        """Embedding-gated linkage: return the entity whose embedding
        cosine >= threshold; ties broken by (score, entity_id) for
        determinism. This NEVER auto-writes an alias — the caller decides
        and records it via registry.link_alias / the durable tier."""
        if not embeddings:
            return None
        best_id, best_score = None, -1.0
        for eid, emb in embeddings.items():
            if eid not in registry.entities:
                continue
            score = _cosine(name_embedding, emb)
            if score > best_score or (score == best_score
                                      and eid < (best_id or "")):
                best_id, best_score = eid, score
        if best_id is not None and best_score >= self.threshold:
            return best_id
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return -1.0
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    if da == 0.0 or db == 0.0:
        return -1.0
    return num / (da * db)


def entity_guard(item_entity_id: str | None,
                 run_entity_id: str | None) -> bool:
    """THE single isolation decision.

    allow iff: item is global/shared (entity_id '' / None)  OR  item's
    entity is exactly the run's entity. Everything else is a cross-entity
    access and must be refused by the caller — never silently served."""
    ie = item_entity_id or ""
    re_ = run_entity_id or ""
    return ie == "" or ie == re_


def refusal_reason(item_entity_id: str | None,
                   run_entity_id: str | None) -> str:
    """Deterministic refusal message for cross-entity access (used by the
    engine recall paths so the refusal is loud and auditable)."""
    return (f"cross-entity isolation refusal: item belongs to "
            f"entity {item_entity_id or '<unknown>'!r}, run is "
            f"entity {run_entity_id or '<none>'!r}")


def scope_catalog_items(items, entity_id: str | None):
    """Filter an iterable of items (anything carrying .attrs['entity_id']
    or .entity_id) down to what the entity may see. Pure; order-preserving."""
    out = []
    for it in items:
        ie = ""
        if hasattr(it, "entity_id"):
            ie = getattr(it, "entity_id", "") or ""
        attrs = getattr(it, "attrs", None)
        if isinstance(attrs, dict):
            ie = attrs.get("entity_id", ie) or ""
        if entity_guard(ie, entity_id):
            out.append(it)
    return out
