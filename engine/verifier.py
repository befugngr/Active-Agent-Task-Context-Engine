"""The zero-evidence verifier — the precision half of the no-loss contract.

STATUS AFTER MEASUREMENT (full history in 4-misc/docs/VERIFIER.md and
results/verifier/replay-report.json): the aggressive v1 (demote ANY
zero-evidence item) was measured against the model's real past decisions
and FAILED its own goal — 268 demotions, 88 of them gold (33% mistake
rate), negative net token savings, as-measured precision DOWN. The corpus
proved that over-inclusion is mostly SEMANTICALLY ADJACENT material the
turn does not lexically name (unnamed tools are needed 78% of the time) —
a gold-blind lexical gate cannot tell adjacent-needed from
adjacent-unneeded. That distinction is the SELECTOR's job (the fine-tune
in flight). The shipped v2 below is the measured-safe subset:

  v2 RULE — demote only when ALL hold (anything less keeps the item):
    1. real catalog id; not developer-forced (always_keep); not a
       critical kind (prompt / memory); not phase-pinned; not oversized
       (already ledgered by paging)
    2. kind is doc or file — REFERENCE material, where zero evidence is a
       real junk signal (tools are action affordances: lexically silent
       tools were needed 78% of the time in the design set and are never
       demoted)
    3. ZERO evidence in the turn (user message + last action outcome,
       name 3x / description 1x, snake_case-aware) AND ZERO evidence in
       the selector's OWN rationale for this step (self-consistency: an
       item the model included but did not justify anywhere is hedge)
    4. tokens >= DEMOTE_MIN_TOKENS (24): a demotion must pay for its
       ledger line, never lose window budget
    5. CONTRAST PRINCIPLE: if NO included item has turn evidence, the
       turn is too poor a signal to demote against — demote nothing
    6. the turn must carry salient tokens at all (empty turn -> nothing)

Effect: payload leaves the window, ONE ledger line rides instead (id,
kind, name, size + recall instruction), the full verbatim payload stays
one fetch_hidden_context(id) call away. A demotion error costs ONE
recall call — engine-side, digest-checked, no model round — never a lost
detail. Measured on 393 real past model decisions: 0 gold mistakes across
design AND held-out sets (v1: 88); the token and precision gains are
small and honestly reported as such. The heavy lifting on precision
belongs to the fine-tuned selector; this gate is the structural backstop
that scales with payload size (a 2k-token irrelevant doc is caught and
saves its full window cost).

GOLD-BLIND BY CONSTRUCTION: the gate sees only the turn text, the
selector's own rationale, item metadata and the developer policy — never
gold labels.
"""
from __future__ import annotations

from typing import Any

from compiler.catalog import _STOP, _tokens

# Kinds whose presence is behavior-critical even without lexical evidence:
# system-prompt sections and memory blocks (persona, policy, long-term
# memory). Cheap to keep, catastrophic to demote.
CRITICAL_KINDS = frozenset({"prompt", "memory"})

# v2: only REFERENCE kinds are demotable. Tools are action affordances —
# measured on the design set, lexically-silent included tools were gold
# 78% of the time; docs/files with zero evidence anywhere were the junk
# signal (see VERIFIER.md).
DEMOTABLE_KINDS = frozenset({"doc", "file"})

# A demotion must pay for its FULL ledger cost (header ~45 tokens,
# amortized per step, + ~15 tokens per line): below this floor removing
# the payload saves nothing. Measured on the validation corpus the gain
# is zero (its items are small); the floor targets the production case —
# an irrelevant 2k-token doc demoted saves its full window cost.
DEMOTE_MIN_TOKENS = 64

LEDGER_HEADER = (
    "verifier: the reference items below were included but carry zero "
    "evidence in this turn and were not justified by the selector's own "
    "rationale; their payload is withheld to protect the attention "
    "budget. Nothing is lost — recall any of them verbatim with "
    "fetch_hidden_context(item_id).")


def _name_tokens(item: Any) -> set[str]:
    """Item-side evidence tokens from id + name: the tokenizer's tokens
    PLUS their snake_case parts (the pre-filter's `_tokens` keeps
    'invoice_lookup' as one token; a word-level turn saying 'invoice'
    must still match it)."""
    out: set[str] = set()
    for chunk in (item.name, item.id):
        for t in _tokens(chunk):
            out.add(t)
            out.update(p for p in t.split("_") if len(p) > 1)
    return out


def _evidence_score(query_tokens: set[str], item: Any) -> float:
    """Same scoring philosophy as compiler.catalog.lexical_score: name (and
    id) matches weigh 3x, description matches 1x. Returns the RAW score —
    the gate only ever asks 'is it exactly zero?'."""
    name_t = _name_tokens(item)
    desc_t = _tokens(getattr(item, "description", "") or "")
    score = 0.0
    for t in query_tokens:
        if t in name_t:
            score += 3.0
        elif t in desc_t:
            score += 1.0
    return score


def verifier_prune(final_ids: list[str], state: Any, items: dict[str, Any],
                   policy: Any, rationale: str = ""
                   ) -> tuple[list[str], list[str]]:
    """Pure, deterministic, gold-blind. Returns (kept_ids, demoted_ids).

    final_ids  post-enforcement selection (engine step [4] output)
    state      StepState (uses user_message + last_action_outcome)
    items      id -> CatalogItem map (catalog + memory blocks)
    policy     DeveloperPolicy (always_keep / phase_policy / page_tokens /
               verifier_demote)
    rationale  the selector's own rationale for THIS step (self-consistency
               signal; '' on the auto path is fine — auto selections are
               protected memory blocks anyway)
    """
    if not getattr(policy, "verifier_demote", True):
        return list(final_ids), []

    turn = f"{state.user_message} {state.last_action_outcome}"
    q_turn = _tokens(turn) - _STOP
    if not q_turn:
        # no salient turn tokens: no evidence basis to demote — fail-safe
        return list(final_ids), []

    q_ration = _tokens(rationale or "") - _STOP

    pinned: set[str] = set()
    if state.phase is not None:
        pinned = set(policy.phase_policy.get(state.phase) or [])

    forced = set(policy.always_keep)
    # first pass — per-item verdicts + the CONTRAST anchor: demotion fires
    # only when the turn positively justifies at least one included item.
    verdicts: list[tuple[str, bool]] = []   # (id, protected_or_evidenced)
    anchored = False
    for iid in final_ids:
        it = items.get(iid)
        if it is None:                       # pseudo-id / already removed
            verdicts.append((iid, True))
            continue
        protected = (iid in forced
                     or it.kind in CRITICAL_KINDS
                     or iid in pinned
                     or it.tokens > policy.page_tokens)
        evidenced = (_evidence_score(q_turn, it) > 0.0
                     or (bool(q_ration)
                         and _evidence_score(q_ration, it) > 0.0))
        if _evidence_score(q_turn, it) > 0.0:
            anchored = True                  # anchor = TURN evidence only
        verdicts.append((iid, protected or evidenced))
    if not anchored:
        # the turn justifies NOTHING in the selection: too poor a signal
        # to demote against — keep everything (fail-safe).
        return list(final_ids), []

    kept: list[str] = []
    demoted: list[str] = []
    for iid, ok in verdicts:
        if ok:
            kept.append(iid)
            continue
        it = items.get(iid)
        # v2 narrowing: reference kinds only, and the demotion must pay
        # for its own ledger line
        if it is not None and it.kind in DEMOTABLE_KINDS \
                and it.tokens >= DEMOTE_MIN_TOKENS:
            demoted.append(iid)
        else:
            kept.append(iid)
    return kept, demoted


def verifier_ledger_lines(demoted: list[str], items: dict[str, Any]) -> str:
    """The one-line-per-item pointer block that replaces demoted payloads.
    ~12-15 tokens per item instead of the full content — the abstain tier."""
    lines = [LEDGER_HEADER]
    for iid in demoted:
        it = items.get(iid)
        if it is None:
            continue
        lines.append(f"- {iid} ({it.kind}/{it.name}, {it.tokens}t): "
                     f"zero evidence; fetch_hidden_context('{iid}') "
                     f"recalls it verbatim")
    return "\n".join(lines)
