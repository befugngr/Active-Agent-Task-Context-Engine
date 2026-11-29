"""Static context compiler — wipe + assemble (NO model in this path).

This module is the STATIC part of the pipeline, by explicit design:
  - Context is WIPED every step: compile_step_context is a pure function that
    rebuilds the step context from zero. Nothing from step N-1's compiled
    context survives into step N unless it is re-derived from the current
    step's inputs (policy, catalog, memory blocks, model selection). There is
    no hidden carry-over state in this module — the wipe IS the
    implementation.
  - Storage writes and context clearing are deterministic code paths; the
    MODEL's only responsibilities are (a) which subset of the visible catalog
    this step needs and (b) which subset to preload for the next step.

Assembly order (all deterministic, all logged in CompiledContext.stats):
  1. wipe (fresh build)
  2. visible set = policy.visible_ids(catalog, phase)
  3. memory blocks with matching scope become catalog items + auto-selected
  4. if len(visible) > MAX_DIRECT: pre-filter to top-k
  5. model selection (if provided) intersected with visible; hallucinated
     ids dropped and reported; if no model output yet -> deterministic
     default = auto-scoped memory blocks + always_keep
  6. hard policy enforcement (never_include wins; always_keep forced)
  7. token budget: drop trim candidates until under budget — least
     relevant to the step query first, then largest window cost;
     dropped ids are REPORTED (stats["budget_dropped_ids"]) so the
     engine's TRIM-NOTICE can name them to the agent
  8. emit USER layout (JSON) + frozen SYSTEM prompt reference
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from model.prompt import FROZEN_SYSTEM_PROMPT, build_user_prompt
from .catalog import MAX_DIRECT, Catalog, CatalogItem, prefilter, relevance
from .paging import effective_window_tokens
from .policy import (DeveloperPolicy, blocks_for_phase, blocks_to_items,
                     enforce)


@dataclass
class StepState:
    """Everything the compiler needs about the CURRENT step (post-wipe)."""
    run_id: str
    step_number: int
    agent_name: str = ""
    framework: str = "custom"
    phase: str | None = None
    user_message: str = ""
    last_action_outcome: str = ""      # summarized outcome of step N-1
    query_embedding: list[float] | None = None


@dataclass
class CompiledContext:
    system_prompt: str
    user_prompt: str                   # JSON string (the USER layout)
    payload: dict[str, Any]            # the layout dict before serialization
    final_ids: list[str]
    stats: dict[str, Any] = field(default_factory=dict)


def _budget_trim(final: list[str], items: dict[str, CatalogItem],
                 forced: set[str], max_tokens: int,
                 page_tokens: int = 2048,
                 query_text: str = "",
                 query_embedding: list[float] | None = None
                 ) -> tuple[list[str], list[str]]:
    """Drop trim candidates until the budget holds; return (kept, dropped).

    Ranking (implemented, deterministic — the docstring's old 'fewest
    lexical ties' promise is now real code, 2026-11-18): forced items
    are NEVER candidates; among the rest, LEAST RELEVANT to the step
    query drops first (catalog.relevance — the same scoring family as
    the candidate pre-filter), then LARGEST window cost, then id.

    Window cost uses effective_window_tokens: an oversized item (> one
    page) costs its manifest + first page, not its full blob — the FETCH
    stage delivers it paged (compiler/paging.py). Without this, a
    genuinely needed 60k-token file would be dropped WHOLE by an 8k
    budget: the agent would lose the item it selected. With it, the item
    rides as ~2k tokens of exact, verifiable pointer + first page.

    The dropped ids are RETURNED (not just counted) so the engine can
    name every compiler drop in the agent-visible TRIM-NOTICE block —
    a trimmed item the agent cannot name is lost in practice, no matter
    that its bytes stay stored.
    """
    def win_tokens(iid: str) -> int:
        return effective_window_tokens(items[iid].tokens, page_tokens)

    def priority(iid: str) -> tuple[int, float, int, str]:
        # ascending: forced (1) sorts after non-forced (0); among
        # non-forced, LOWEST relevance first (least relevant drops
        # first), then LARGEST window cost, then id — all deterministic.
        return (1 if iid in forced else 0,
                relevance(query_text, query_embedding, items[iid]),
                -win_tokens(iid), iid)

    order = sorted(final, key=priority)   # drop candidates first
    kept = list(final)
    total = sum(win_tokens(i) for i in kept)
    dropped: list[str] = []
    for iid in order:
        if total <= max_tokens:
            break
        if iid in forced:
            continue
        kept.remove(iid)
        total -= win_tokens(iid)
        dropped.append(iid)
    return kept, dropped


def _candidate_window(state: StepState, catalog: Catalog,
                      policy: DeveloperPolicy):
    """Assembly steps 1-4: wipe (fresh build), auto memory blocks, visible
    set, pre-filter. Returns (working, vis_catalog, candidates, blocks)."""
    return candidate_window(state, catalog, policy)


def candidate_window(state: StepState, catalog: Catalog,
                     policy: DeveloperPolicy):
    """Public form of the wipe stages 1-4 (see _candidate_window).

    PERF (static-path p99, 2026-11-18): begin_step used to run this
    TWICE per step — once for selector_prompt, once for
    compile_step_context — and each run pays the full prefilter on a
    large catalog. The engine now computes it ONCE and passes the
    result down through the `window=` parameter below; both consumers
    accept it, and the pure-function contract is unchanged (the window
    is a deterministic function of (state, catalog, policy)).

    ZERO-COPY REUSE (same change): when no memory blocks are in scope
    the working catalog IS the input catalog (same item set — the
    object is reused, not rebuilt), and when nothing is filtered out
    the visible catalog IS the working catalog. On a 3k-item store
    this removes two full dict rebuilds and one 3k sort from EVERY
    step's static path. Both orders stay deterministic (dict
    insertion order is as process-independent as the sorted build).
    """
    phase = state.phase
    blocks = blocks_for_phase(policy, phase)
    block_items = blocks_to_items(blocks)
    if block_items:
        working = Catalog(catalog.all() + block_items)
    else:
        working = catalog                 # zero-copy: identical items
    visible = policy.visible_ids(working.ids(), phase)
    if visible == working.ids():
        vis_catalog = working             # nothing filtered: same set
    else:
        # sorted: set iteration order is process-dependent (PYTHONHASHSEED)
        # — without the sort, prompt byte-content would vary across
        # processes, breaking reproducibility of datasets AND production
        # prompt caching
        vis_catalog = Catalog([working.get(i) for i in sorted(visible)
                               if working.get(i) is not None])
    if len(vis_catalog.items) > MAX_DIRECT:
        # Ranking query = request ANCHOR + live OUTCOME: the request keeps
        # the menu on task, last_action_outcome lets it shift as the task
        # moves along (see prefilter's QUERY CONTRACT). Ranking against the
        # request alone would freeze the candidate menu.
        candidates = prefilter(vis_catalog,
                               f"{state.user_message} {state.last_action_outcome}",
                               state.query_embedding, k=policy.prefilter_top_k)
    else:
        candidates = vis_catalog.all()
    return working, vis_catalog, candidates, blocks


def _layout_payload(state: StepState, policy: DeveloperPolicy,
                    items: dict[str, CatalogItem], item_ids: list[str],
                    phase: str | None) -> dict[str, Any]:
    """The frozen USER layout. item_ids names the items the receiving side
    sees: CANDIDATES for the selector prompt, FINAL for the agent context."""
    catalog_entries = [{"id": items[i].id, "kind": items[i].kind,
                        "name": items[i].name,
                        "summary": items[i].description[:160]}
                       for i in item_ids]
    return {
        "step_number": state.step_number,
        "agent": {"name": state.agent_name, "framework": state.framework},
        "phase": phase,
        "user_message": state.user_message,
        "last_action_outcome": state.last_action_outcome,
        "developer_overrides": {
            "always_keep": policy.always_keep,
            "never_include": policy.never_include,
            "phase_policy_for_phase":
                policy.phase_policy.get(phase) if phase else None,
        },
        "catalog": catalog_entries,
    }


def selector_prompt(state: StepState, catalog: Catalog,
                    policy: DeveloperPolicy, window=None
                    ) -> tuple[CompiledContext, set[str]]:
    """The SELECTOR's view of the step: wipe + visible + pre-filter -> USER
    layout whose catalog is the CANDIDATE window (what the model picks FROM).
    Pure. The engine sends user_prompt to the model, then feeds the returned
    include set back through compile_step_context for enforcement.

    window: optional PRECOMPUTED (working, vis_catalog, candidates, blocks)
    from candidate_window() — same inputs -> same window, so passing the
    engine's already-computed window is equivalence-preserving and skips
    the second prefilter pass (see candidate_window)."""
    if window is None:
        window = candidate_window(state, catalog, policy)
    working, vis_catalog, candidates, _blocks = window
    items = {it.id: it for it in working.all()}
    cand_ids = [it.id for it in candidates]
    payload = _layout_payload(state, policy, items, cand_ids, state.phase)
    stats = {
        "n_visible": len(vis_catalog.items),
        "n_prefiltered": len(cand_ids),
        "visible_ids": sorted(vis_catalog.ids()),
    }
    return CompiledContext(
        system_prompt=FROZEN_SYSTEM_PROMPT,
        user_prompt=build_user_prompt(payload),
        payload=payload, final_ids=cand_ids, stats=stats), set(cand_ids)


def compile_step_context(state: StepState, catalog: Catalog,
                         policy: DeveloperPolicy,
                         model_selection: list[str] | None = None,
                         window=None,
                         ) -> CompiledContext:
    """Pure: same inputs -> same context. The wipe is structural.

    window: optional precomputed candidate window (see selector_prompt)
    — equivalence-preserving reuse of the wipe stages 1-4."""
    # 1-4. wipe; blocks; visible set; pre-filter (shared with selector_prompt)
    phase = state.phase
    if window is None:
        window = candidate_window(state, catalog, policy)
    working, vis_catalog, candidates, blocks = window
    auto_ids = [b.item_id for b in blocks]
    candidate_ids = {it.id for it in candidates}
    n_visible = len(vis_catalog.items)

    # 5. selection: model if available, else deterministic default
    if model_selection is not None:
        selected = list(model_selection) + [i for i in auto_ids
                                            if i in candidate_ids]
        selection_source = "model"
    else:
        selected = list(auto_ids)
        selection_source = "auto"

    # 6. hard enforcement
    enf = enforce(policy, selected, working.ids(), phase)
    forced = set(policy.always_keep)
    # final selection lives inside the prefilted candidate window, EXCEPT
    # developer-forced (always_keep) and auto-scoped memory blocks, which
    # bypass the pre-filter cap by design.
    final = [i for i in enf.final_ids
             if i in candidate_ids or i in auto_ids or i in forced]

    # 7. token budget — in WINDOW tokens (oversized items cost their
    #    paged form, not their blob; see _budget_trim). Drop order:
    #    least relevant first, then largest; dropped ids are reported
    #    for the agent-visible TRIM-NOTICE (engine side).
    items = {it.id: it for it in working.all()}
    final, dropped_ids = _budget_trim(
        final, items, forced, policy.max_context_tokens,
        policy.page_tokens,
        query_text=(f"{state.user_message} "
                    f"{state.last_action_outcome}").strip(),
        query_embedding=state.query_embedding)
    final = list(dict.fromkeys(final))

    # 8. USER layout (frozen contract with the 8B selector)
    payload = _layout_payload(state, policy, items, final, phase)
    stats = {
        "selection_source": selection_source,
        "n_visible": n_visible,
        "n_prefiltered": len(candidate_ids),
        "n_selected_raw": len(selected) if model_selection is not None
        else len(auto_ids),
        "n_final": len(final),
        "tokens": sum(items[i].tokens for i in final),
        "window_tokens": sum(
            effective_window_tokens(items[i].tokens, policy.page_tokens)
            for i in final),
        "paged_ids": [i for i in final
                      if items[i].tokens > policy.page_tokens],
        "forced_in": enf.forced_in,
        "removed": enf.removed,
        "hallucinated": enf.hallucinated,
        "conflicts": enf.conflicts,
        "budget_dropped": len(dropped_ids),
        "budget_dropped_ids": dropped_ids,
    }
    return CompiledContext(
        system_prompt=FROZEN_SYSTEM_PROMPT,
        user_prompt=build_user_prompt(payload),
        payload=payload, final_ids=final, stats=stats)
