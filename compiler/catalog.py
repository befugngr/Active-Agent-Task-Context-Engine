"""Candidate catalog + pre-filter (deterministic safety net #1).

The catalog is the indexed universe of context items (tools, files, prompt
sections, docs, memory blocks) the selector model picks from. When more than
MAX_DIRECT candidates are visible, a pre-filter hands the model only the top
prefilter_top_k most relevant ones, so the model's context is never flooded
(the 'Pre-Filter Over 30 Candidates' rule from the system spec).

Scoring: cosine similarity on embeddings when both sides carry vectors;
otherwise a lexical overlap score (token Jaccard x IDF-lite weighting) that
requires no model and stays fully deterministic.
"""
from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field

MAX_DIRECT = 30          # above this, pre-filter before the model sees it
EMBEDDING_DIM = 1024     # must match storage/schema.sql


@dataclass
class CatalogItem:
    id: str                          # catalog id, e.g. "T12", "F3", "P1"
    kind: str                        # tool | file | prompt | doc | memory
    name: str
    description: str = ""
    tokens: int = 0
    content: str = ""                # full payload (tool schema, file body,
                                     # doc text, block value) — what FETCH
                                     # delivers into the agent context
    embedding: list[float] | None = None
    attrs: dict = field(default_factory=dict)


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return -1.0
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    if da == 0.0 or db == 0.0:
        return -1.0
    return num / (da * db)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) > 1}


_STOP = {"the", "and", "for", "with", "this", "that", "from", "into",
         "user", "data", "get", "set"}


# PERF (static-path p99 contract, 2026-11-18): on a 3k-item catalog the
# prefilter used to pay 2 regex passes per ITEM per STEP (534k _tokens
# calls for 30 steps — the measured 31 ms p99 hotspot). Two pure caches:
#   - _query_tokens: per distinct query string (a step scores its whole
#     catalog against ONE query; lru 256 is bounded and deterministic)
#   - _item_tokens: per item, keyed on (name, description) so a mutated
#     item re-tokenizes; CatalogItems are persistent engine objects, and
#     per-step synthesized items (memory blocks) simply miss and compute
# Both return the EXACT token sets the uncached path produced — same
# scores, same order, just not recomputed.
@functools.lru_cache(maxsize=256)
def _query_tokens(query_text: str) -> frozenset[str]:
    return frozenset(_tokens(query_text) - _STOP)


def _item_tokens(item: "CatalogItem") -> tuple[frozenset[str],
                                                frozenset[str]]:
    key = (item.name, item.description)
    cached = getattr(item, "_lex_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    name_t = frozenset(_tokens(item.name))
    desc_t = frozenset(_tokens(item.description))
    try:
        item._lex_cache = (key, name_t, desc_t)   # type: ignore[attr-defined]
    except AttributeError:                        # pragma: no cover
        pass                                      # slotted/odd objects
    return name_t, desc_t


def lexical_score(query_text: str, item: CatalogItem) -> float:
    """Deterministic lexical relevance: overlap of salient query tokens with
    the item's name (weighted 3x) + description (1x). Uses the transparent
    token-set caches (_query_tokens / _item_tokens) — identical scores to
    the uncached path, at a fraction of the cost on large catalogs."""
    q = _query_tokens(query_text)
    if not q:
        return 0.0
    name_t, desc_t = _item_tokens(item)
    score = 0.0
    for t in q:
        if t in name_t:
            score += 3.0
        elif t in desc_t:
            score += 1.0
    return score / (3.0 * len(q))


def relevance(query_text: str, query_embedding: list[float] | None,
              item: CatalogItem) -> float:
    """Relevance of ONE item to the step query — the shared scoring
    family used by the candidate pre-filter AND both budget-trim layers
    (compiler _budget_trim, engine attention guard), so the menu ranking
    and the drop ordering can never disagree about what matters this
    step. Embedding cosine when both sides carry vectors; the
    deterministic lexical score otherwise. Pure: same inputs, same
    score, across processes."""
    if query_embedding is not None and item.embedding is not None:
        return cosine(query_embedding, item.embedding)
    return lexical_score(query_text, item)


class Catalog:
    def __init__(self, items: list[CatalogItem] | None = None):
        self.items: dict[str, CatalogItem] = {}
        for it in items or []:
            self.add(it)

    def add(self, item: CatalogItem) -> None:
        if item.id in self.items:
            raise ValueError(f"duplicate catalog id: {item.id}")
        self.items[item.id] = item

    def get(self, item_id: str) -> CatalogItem | None:
        return self.items.get(item_id)

    def ids(self) -> set[str]:
        return set(self.items)

    def all(self) -> list[CatalogItem]:
        return list(self.items.values())


def prefilter(catalog: Catalog, query_text: str,
              query_embedding: list[float] | None = None,
              k: int = 25) -> list[CatalogItem]:
    """Rank visible items and cap at k. Embedding cosine when vectors exist
    on BOTH sides for at least one item; lexical otherwise. Fully
    deterministic given the same inputs.

    QUERY CONTRACT — what the ranking runs against. The caller (context.
    _candidate_window, the single choke point) passes the COMBINED text
    `user_message + " " + last_action_outcome`: the request anchors the
    ranking and the previous step's result steers it, so the candidate
    menu SHIFTS as the task moves along (request "charged twice" -> the
    dispute tool; outcome "found duplicate charge, issue refund" -> the
    refund tool enters the window). Ranking against the request alone
    would freeze the menu while the small model's picks keep moving.

    query_embedding, when supplied, MUST be the embedding of that SAME
    combined text: on the embedding branch query_text is ignored for
    embedded items (pure cosine), so an embedding of the request-only
    text would silently freeze the menu exactly the way described above.
    """
    if len(catalog.items) <= MAX_DIRECT:
        return catalog.all()
    items = catalog.all()
    has_emb = (query_embedding is not None
               and any(it.embedding is not None for it in items))
    if has_emb and query_embedding is not None:
        def score(it: CatalogItem) -> float:
            if it.embedding is None:
                # fall back to lexical for un-embedded items, scaled down
                return lexical_score(query_text, it) * 0.01
            return cosine(query_embedding, it.embedding)
    else:
        def score(it: CatalogItem) -> float:
            return lexical_score(query_text, it)
    # heapq.nsmallest is documented-equivalent to sorted(...)[:k] (same
    # key — INCLUDING the id tie-break — same stability) at O(n log k)
    # instead of O(n log n); on a 3k-item store the full sort is a
    # measured chunk of the static-path budget
    import heapq
    return heapq.nsmallest(k, items,
                           key=lambda it: (-score(it), it.id))
