"""Developer policy layer — deterministic, hard-enforced.

The developer console can set:
  always_keep   ids forced into every step context
  never_include ids hard-removed even if the model or a block requests them
  phase_policy  phase -> explicit visible-id list (the conceptual cycle the
                developer wants to pin)
  memory_blocks named blocks (Letta-style: name + description + value,
                extended with scope/update_policy) that ride along when their
                scope matches the current phase

Precedence (documented, unit-tested — the conflict rule matters):
  1. never_include WINS over everything, including always_keep. Rationale:
     never_include is the privacy/safety lever (secrets, PII); a developer
     listing an id in both lists is a conflict, resolved toward safety and
     reported in the enforcement result.
  2. always_keep forces ids in (survives pre-filtering and model omission).
  3. phase_policy narrows the visible set when the current phase has an
     explicit list; always_keep is re-added afterward.
  4. Model selections are intersected with the visible set; ids outside the
     catalog are hallucinations and are dropped + reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import CatalogItem


@dataclass
class MemoryBlock:
    """Named memory block — the developer-control unit.

    scope:        global (every step) | phase (only when phase matches) |
                  step (only when explicitly selected)
    update_policy:auto (system may rewrite content) | manual (only developer
                  edits) | frozen (immutable)
    entity_id:    '' = global/shared block; a set entity_id scopes the block
                  to that person (personal isolation — the engine refuses
                  cross-entity visibility, see storage/entity.py)
    """
    name: str
    description: str = ""
    content: str = ""
    scope: str = "global"            # global | phase | step
    phase: str | None = None         # required when scope == "phase"
    update_policy: str = "auto"      # auto | manual | frozen
    entity_id: str = ""              # '' = global/shared; else personal
    item_id: str = ""                # catalog id once indexed, e.g. "M1"

    def __post_init__(self) -> None:
        if self.scope == "phase" and not self.phase:
            raise ValueError("phase-scoped memory block needs a phase name")
        if self.scope not in ("global", "phase", "step"):
            raise ValueError(f"invalid scope: {self.scope}")
        if self.update_policy not in ("auto", "manual", "frozen"):
            raise ValueError(f"invalid update_policy: {self.update_policy}")


@dataclass
class DeveloperPolicy:
    always_keep: list[str] = field(default_factory=list)
    never_include: list[str] = field(default_factory=list)
    phase_policy: dict[str, list[str]] = field(default_factory=dict)
    memory_blocks: list[MemoryBlock] = field(default_factory=list)
    prefilter_top_k: int = 25
    max_context_tokens: int = 8192
    # Lost-in-the-Middle guards (compiler/paging.py). page_tokens: items
    # larger than one page are delivered as ledger + first page, never as a
    # blob. attention_budget_tokens: hard ceiling for the ASSEMBLED step
    # prompt, deliberately below the ~30k attention-degradation onset.
    # Over-budget degradation order (engine assembly): page blocks first,
    # then WHOLE small items largest-first — many small picked items (each
    # under page_tokens, so paging cannot help them) CAN sum past the
    # ceiling on their own and are dropped until the prompt fits; every
    # drop stays exactly recallable (fetch_pages / fetch_hidden_context).
    # Bytes are never trimmed.
    page_tokens: int = 2048
    attention_budget_tokens: int = 24576
    # Zero-evidence verifier (engine/verifier.py): demote model-included
    # doc/file items (>= 64 tokens) justified NOWHERE — not in the turn,
    # not in the selector's own rationale — to address-only presence
    # (payload out, one ledger line in, one-call recall). Measured on 393
    # real past decisions: 0 gold mistakes. Off = trust the selector.
    verifier_demote: bool = True
    # TRIM NOTICE (the agent-facing half of the recall-visibility
    # contract; 2026-11-18 reversal of the silent-trim design): when any
    # guard removes an item from the step window, the engine appends a
    # capped TRIM-NOTICE block NAMING every dropped id (pointers only —
    # bytes are never summarized, the zero-loss guarantee is untouched).
    # Default 384 tokens ≈ 1.5% of the 24,576 budget caps the worst-case
    # notice cost; under tighter headroom the notice degrades to bare
    # ids, then a one-line pointer to fetch_trimmed_manifest().
    trim_notice_tokens: int = 384
    # MENU OVERFLOW (recall reachability, 2026-11-18): when the catalog
    # is large enough that a candidate menu was capped (visible >
    # MAX_DIRECT), the engine also appends a capped MENU-OVERFLOW block
    # naming the highest-ranked ids that did NOT make it into the step
    # window — an item the agent cannot name is unreachable in practice,
    # no matter that its bytes are stored. Same pointer-only contract:
    # bytes are never summarized; the full ranked overflow list is
    # demand-pull via fetch_overflow_manifest() (paged) and the whole
    # visible set is re-rankable on demand via search_visible(query).
    # Default 256 tokens ≈ 1% of the 24,576 budget.
    overflow_notice_tokens: int = 256

    def visible_ids(self, all_ids: set[str], phase: str | None) -> set[str]:
        """Deterministic visible-set computation (precedence rules 1-3)."""
        vis = set(all_ids)
        if phase is not None and phase in self.phase_policy:
            vis &= set(self.phase_policy[phase])
        vis |= {i for i in self.always_keep if i in all_ids}
        vis -= set(self.never_include)
        return vis


@dataclass
class EnforcedSelection:
    final_ids: list[str]
    forced_in: list[str]         # always_keep added back
    removed: list[str]           # dropped by never_include / phase / catalog
    hallucinated: list[str]      # model-named ids that don't exist
    conflicts: list[str]         # ids listed in BOTH always_keep and never_include


def enforce(policy: DeveloperPolicy, selected: list[str],
            catalog_ids: set[str], phase: str | None) -> EnforcedSelection:
    """Apply the policy to a model (or default) selection. Pure function."""
    conflict = sorted(set(policy.always_keep) & set(policy.never_include))
    visible = policy.visible_ids(catalog_ids, phase)

    sel = list(dict.fromkeys(selected))       # dedupe, keep order
    hallucinated = [i for i in sel if i not in catalog_ids]
    in_catalog = [i for i in sel if i in catalog_ids]

    kept: list[str] = []
    removed: list[str] = []
    for i in in_catalog:
        if i in visible:
            kept.append(i)
        else:
            removed.append(i)

    forced_in = [i for i in policy.always_keep
                 if i in visible and i not in kept]
    final = kept + forced_in
    # never_include wins last, even over always_keep (rule 1)
    if policy.never_include:
        nev = set(policy.never_include)
        final = [i for i in final if i not in nev]
        removed = sorted(set(removed) | {i for i in kept + forced_in
                                         if i in nev})
    return EnforcedSelection(final_ids=final, forced_in=forced_in,
                             removed=removed, hallucinated=hallucinated,
                             conflicts=conflict)


def blocks_for_phase(policy: DeveloperPolicy,
                     phase: str | None) -> list[MemoryBlock]:
    """Memory blocks whose scope matches the current phase (global always;
    phase only on match; step only when the model selected them — filtered
    upstream in context.compile_step_context)."""
    out = []
    for b in policy.memory_blocks:
        if b.scope == "global":
            out.append(b)
        elif b.scope == "phase" and phase is not None and b.phase == phase:
            out.append(b)
    return out


def blocks_to_items(blocks: list[MemoryBlock]) -> list[CatalogItem]:
    """Index memory blocks as catalog items so the model can also select
    step-scoped blocks explicitly. The block's entity_id rides along in
    attrs so the engine's isolation guard can see it."""
    items = []
    for b in blocks:
        if not b.item_id:
            b.item_id = "M:" + b.name
        items.append(CatalogItem(id=b.item_id, kind="memory", name=b.name,
                                 description=b.description,
                                 tokens=max(1, len(b.content) // 4),
                                 content=b.content,
                                 attrs={"entity_id": b.entity_id}))
    return items
