"""The JIT engine runtime — the physical loop built around the model.

Every step of every framework (LangGraph / CrewAI / LlamaIndex / custom)
flows through this exact cycle:

    OTel span (any framework) -> JITSpanProcessor -> engine.ingest_event()
      |
      v  on STEP_BOUNDARY
    [1] WIPE        selector_prompt(): rebuild the step from zero (pure)
    [2] SWAP-IN     PreloadWindow.take() -> fast path when the previous
                    step's model call already predicted this step
    [3] SELECT      THE MODEL (the nucleus of the engine): one call returns
                    BOTH the current-step include set AND the next-step
                    preload set (frozen prompt contract)
                      - fast path: 0 ms model latency on the critical path
                      - cold path: synchronous call; model unreachable or
                        unparseable -> deterministic auto fallback keeps
                        the agent running (blocks + always_keep)
    [4] ENFORCE     compile_step_context(): never_include wins, always_keep
                    forced, phase policy, token budget (static, hard)
    [5] FETCH       payload CONTENT for each final id (catalog + blocks);
                    OVERSIZED items (> policy.page_tokens) go through the
                    zero-loss paged ledger: manifest + first page in-window,
                    every remaining byte addressable verbatim via
                    fetch_pages() (the lost-in-the-middle guard)
    [6] ASSEMBLE    AgentContext: invariant header + ledger + pages +
                    payloads + turn, edge-anchored, under the hard
                    attention budget (policy.attention_budget_tokens)
    [7] PRELOAD     store needs_next into the window for step N+1 — free,
                    it came from the same model response as [3]
    [8] RECALL      (on demand, mid-step) fetch_hidden_context() pulls back
                    anything the model missed; refuses never_include ids.
                    A capped TRIM-NOTICE block names every id any guard
                    dropped (fetch_trimmed_manifest() serves the full
                    list); mid-step recalls count against the same
                    attention budget as assembly

Responsibility split (explicit, by design):
    static  = track, wipe, store, enforce, fetch, assemble, guards, recall
    model   = WHICH items this step needs + WHICH items to preload next
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from hashlib import md5
from typing import Any, Protocol

from compiler import (Catalog, CompiledContext, DeveloperPolicy, StepState,
                      compile_step_context)
from compiler.catalog import MAX_DIRECT, relevance
from compiler.context import candidate_window, selector_prompt
from compiler.paging import (PageManifest, PagedItem, est_tokens,
                             page_content, render_ledger, render_page,
                             verify_page, verify_paged)
from model.client import ModelUnavailable
from model.prompt import Selection
from otel.canonical import CanonicalEvent, EventKind
from storage.entity import entity_guard, refusal_reason
from .context import AgentContext, ContextBlock
from .preload import PreloadWindow
from .recall import RecallResult
from .verifier import verifier_ledger_lines, verifier_prune

OUTCOME_MAX = 240
PREAMBLE_TOKENS = 64
TRIM_NOTICE_ID = "TRIM-NOTICE"      # item_id of the agent-visible trim
                                   # notice block (pointers, never bytes)
OVERFLOW_BLOCK_ID = "MENU-OVERFLOW"  # item_id of the menu-overflow digest
RECENT_BLOCK_ID = "RECENT-OUTCOMES"  # bounded recent-outcomes window
# RECENT-OUTCOMES (2026-11-18, defect #7 "no recent chat"): the run keeps
# the last RECENT_OUTCOMES_STORED full outcome strings (each already capped
# at OUTCOME_MAX at capture — these are the exact captured bytes, never
# re-edited) and the assembled prompt carries the last SHOWN of them as a
# hard-capped block, oldest entries dropped first when the cap binds.
# MemGPT-style bounded FIFO in main context; the current step's outcome
# still renders at the tail (PREVIOUS STEP OUTCOME), so the window never
# duplicates it.
RECENT_OUTCOMES_STORED = 8
RECENT_OUTCOMES_SHOWN = 6
RECENT_BLOCK_TOKENS_MAX = 320
# MENU-OVERFLOW + search_visible (2026-11-18, defect #10 "menu can miss
# things"): recall REACHABILITY. The overflow digest names the ids that
# ranked but did not make the window; fetch_overflow_manifest serves the
# full ranked list in bounded pages; search_visible re-ranks the whole
# entity-scoped visible set against a caller-chosen query (the search-
# engine answer to "the menu was built with the wrong query": reformulate).
OVERFLOW_MANIFEST_PAGE = 50
OVERFLOW_MANIFEST_MAX = 200
SEARCH_VISIBLE_MAX_K = 25
# Durable handoff notes per RECEIVING agent kept menu-visible/fetchable
# by the multi-agent coordinator (newest first; older notes stay in the
# workflow's HandoffRecord audit trail). Bounds menu growth on long
# handoff-heavy workflows.
HANDOFF_ITEM_KEEP = 64
RECALL_LOG_MAX = 1000              # bounded ops log (diagnostics only —
                                   # never agent memory; overflow counted)


class SelectorBackend(Protocol):
    """The model seam. Implementations: model.client.ModelClient (vLLM on
    Modal), model.zai.ZaiClient (off-the-shelf GLM via the z-ai CLI)."""

    def select(self, user_prompt: str, catalog_ids: set[str]) -> Selection:
        ...  # pragma: no cover


@dataclass
class RunState:
    run_id: str
    user_message: str = ""
    phase: str | None = None
    entity_id: str = ""               # personal-isolation scope ('' = none)
    last_outcome: str = ""
    last_was_error: bool = False
    max_step: int = 0
    current: "StepResult | None" = None
    # bounded FIFO of PRIOR outcome strings (exact captured bytes, each
    # already <= OUTCOME_MAX); see RECENT_OUTCOMES_* above. Only grows to
    # RECENT_OUTCOMES_STORED entries — hard cap in code, oldest dropped.
    recent_outcomes: list[str] = field(default_factory=list)


@dataclass
class StepResult:
    state: StepState
    compiled: CompiledContext
    agent_context: AgentContext
    selection_source: str            # model | preload | auto
    model_latency_ms: float          # 0.0 on the fast path (nothing ran)
    static_latency_ms: float         # wipe + swap + enforce + fetch + assemble
    preload_stored: list[str]
    full_context_tokens: int         # all visible items (the no-JIT arm)
    parse_ok: bool = True
    rejected_ids: list[str] = field(default_factory=list)
    rationale: str = ""
    recalls: list[str] = field(default_factory=list)
    trimmed_pages: list[str] = field(default_factory=list)
    trimmed_small: list[str] = field(default_factory=list)
    trimmed_forced_pages: list[str] = field(default_factory=list)
    trimmed_forced_small: list[str] = field(default_factory=list)
    # ranked overflow for THIS step: visible ids that did not make the
    # window (candidates not selected, then beyond-menu ids), EXCLUDING
    # ids already named by the TRIM-NOTICE. Demand-pull tail served by
    # fetch_overflow_manifest(); the capped MENU-OVERFLOW block shows
    # the head of this list.
    overflow_ids: list[str] = field(default_factory=list)
    # zero-evidence verifier (engine/verifier.py): ids demoted to
    # address-only presence this step (payload out, ledger line in,
    # one-call recall) — measured against real decisions: 0 gold mistakes
    verifier_demoted: list[str] = field(default_factory=list)


def _push_outcome(run: RunState, outcome_text: str) -> None:
    """Record one step outcome: the PREVIOUS last_outcome graduates into
    the bounded recency FIFO (exact bytes), the new text becomes
    last_outcome (capped at OUTCOME_MAX). Duplicate texts (frameworks
    that emit the same output twice) do not double-stack the FIFO."""
    text = outcome_text[:OUTCOME_MAX]
    if run.last_outcome and run.last_outcome != text:
        run.recent_outcomes.append(run.last_outcome)
        if len(run.recent_outcomes) > RECENT_OUTCOMES_STORED:
            del run.recent_outcomes[:len(run.recent_outcomes)
                                    - RECENT_OUTCOMES_STORED]
    run.last_outcome = text


def _digest(text: str) -> str:
    return md5(text.encode("utf-8", "replace")).hexdigest()[:12]


def _render_trim_notice(groups: list[tuple[str, list[str]]],
                        items: dict[str, Any],
                        manifests: dict[str, PageManifest],
                        cap_tokens: int) -> tuple[str, int]:
    """The agent-visible TRIM NOTICE: names EVERY id removed from this
    step's window, as pointers — bytes are never summarized, never
    re-injected (content stays demand-pull; the notice only makes the
    ids NAMEABLE, because an agent cannot ask for something it does
    not know exists).

    Deterministic degrade ladder under the cap (worst case ~1.5% of
    the 24,576 budget, pol.trim_notice_tokens):
      1. grouped lines with kind + recall verb
      2. bare ids, one per line
      3. as many ids as fit + "+k more" tail pointing at
         fetch_trimmed_manifest()
      4. one-line pointer (bounded honest residual if even that
         exceeds a starved headroom)
    Returns (text, tokens).
    """
    total_ids = sum(len(ids) for _, ids in groups)
    header = ("TRIMMED THIS STEP — nothing lost: every id below is held "
              "byte-exact by the engine. Recover with "
              'fetch_hidden_context("<id>"), or fetch_pages("<id>", [n]) '
              "for page slices of large items.")

    def line(iid: str) -> str:
        it = items.get(iid)
        kind = it.kind if it is not None else "?"
        m = manifests.get(iid)
        if m is not None:
            return (f'  {iid} ({kind}, p1 of {m.n_pages}) — '
                    f'fetch_pages("{iid}", [1])')
        return f'  {iid} ({kind}) — fetch_hidden_context("{iid}")'

    # ladder 1: grouped full lines
    body: list[str] = []
    for label, ids in groups:
        if not ids:
            continue
        body.append(f"{label}:")
        body.extend(line(i) for i in ids)
    text = header + "\n" + "\n".join(body)
    if est_tokens(text) <= cap_tokens:
        return text, est_tokens(text)

    # ladder 2: bare ids
    flat = [i for _, ids in groups for i in ids]
    text = header + "\n" + "\n".join(f"  {i}" for i in flat)
    if est_tokens(text) <= cap_tokens:
        return text, est_tokens(text)

    # ladder 3: as many ids as fit + manifest tail
    acc: list[str] = []
    for i in flat:
        probe = (header + "\n" + "\n".join(acc + [f"  {i}"])
                 + f"\n  (+{total_ids - len(acc) - 1} more — "
                   "fetch_trimmed_manifest())")
        if est_tokens(probe) > cap_tokens:
            break
        acc.append(f"  {i}")
    if acc:
        text = (header + "\n" + "\n".join(acc)
                + f"\n  (+{max(total_ids - len(acc), 0)} more — "
                  "fetch_trimmed_manifest())")
        if est_tokens(text) <= cap_tokens:
            return text, est_tokens(text)

    # ladder 4: one-line pointer (bounded honest residual if even this
    # exceeds a starved headroom — counted in notice_residual_tokens)
    text = (f"{total_ids} items trimmed this step — full list: "
            "fetch_trimmed_manifest()")
    return text, est_tokens(text)


def _render_overflow_notice(overflow_ids: list[str], items: dict[str, Any],
                            cap_tokens: int) -> tuple[str, int]:
    """The agent-visible MENU-OVERFLOW digest: names the highest-ranked
    ids that did not make this step's window (pointers only — bytes stay
    demand-pull, exactly like the trim notice). Deterministic degrade
    ladder under the cap (pol.overflow_notice_tokens):
      1. id + kind + name lines with the recall verb
      2. bare ids, one per line
      3. as many full lines as fit + "+k more" tail pointing at
         fetch_overflow_manifest()
      4. one-line pointer (bounded honest residual).
    PERF: on a huge store the overflow list is thousands of ids; the
    ladders therefore decide from PER-LINE token sums (single pass, no
    whole-text est_tokens on a 150 KB render) so the hit path stays
    well under the static-latency budget.
    Returns (text, tokens)."""
    n = len(overflow_ids)
    header = ("MENU OVERFLOW — the items below were visible this step "
              "but not placed in your window (nothing lost; bytes held "
              "exactly). Recover any of them with "
              'fetch_hidden_context("<id>").')
    pointer = (f"{n} more visible items exist beyond your window — "
               "fetch_overflow_manifest() lists them in ranked pages; "
               "search_visible(query) re-ranks the whole store on demand.")
    pointer_t = est_tokens(pointer)
    if pointer_t >= cap_tokens:                    # starved headroom
        return pointer, pointer_t

    def line(iid: str) -> str:
        it = items.get(iid)
        if it is None:
            return f'  {iid} — fetch_hidden_context("{iid}")'
        return (f'  {iid} ({it.kind}) {it.name} — '
                f'fetch_hidden_context("{iid}")')

    head_t = est_tokens(header)
    # ladder 2 budget first (bare ids are strictly cheaper than full
    # lines, so this single cheap pass decides ladders 1+2 together):
    bare_ts = [est_tokens(f"  {i}") for i in overflow_ids]
    if head_t + sum(bare_ts) <= cap_tokens:
        full_lines = [line(i) for i in overflow_ids]
        full_ts = [est_tokens(l) for l in full_lines]
        # ladder 1: full lines (id + kind + name + recall verb)
        if head_t + sum(full_ts) <= cap_tokens:
            text = header + "\n" + "\n".join(full_lines)
            return text, head_t + sum(full_ts)
        # ladder 2: bare ids, one per line
        text = header + "\n" + "\n".join(
            f"  {i}" for i in overflow_ids)
        return text, head_t + sum(bare_ts)

    # ladder 3: as many full lines as fit, built LAZILY (a huge store
    # overflows the cap a hundred ids in — no O(n) rendering here)
    tail_t = est_tokens(f"  (+{n} more — fetch_overflow_manifest())")
    acc: list[str] = []
    acc_t = head_t
    for i in overflow_ids:
        l = line(i)
        t = est_tokens(l)
        if acc_t + t + tail_t > cap_tokens:
            break
        acc.append(l)
        acc_t += t
    if acc:
        text = (header + "\n" + "\n".join(acc)
                + f"\n  (+{max(n - len(acc), 0)} more — "
                  "fetch_overflow_manifest())")
        t_total = est_tokens(text)
        if t_total <= cap_tokens:
            return text, t_total

    # ladder 4: one-line pointer (bounded honest residual)
    return pointer, pointer_t


class PageRegistry:
    """Per-run paged store: oversized items held VERBATIM as pages.

    The registry is the engine-side half of the zero-loss ledger: the
    manifest rides in the live window (a pointer, not a blob) while the
    exact pages stay here, sha256-pinned, retrievable one page at a time
    via JitEngine.fetch_pages. Pages are never mutated, never summarized,
    never evicted for the life of the run — only ADDRESSED."""

    def __init__(self) -> None:
        self._d: dict[str, dict[str, PagedItem]] = {}
        self._lock = threading.Lock()

    def register(self, run_id: str, paged: PagedItem) -> PagedItem:
        with self._lock:
            self._d.setdefault(run_id, {})[paged.manifest.item_id] = paged
        return paged

    def get(self, run_id: str, item_id: str) -> PagedItem | None:
        with self._lock:
            return self._d.get(run_id, {}).get(item_id)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"runs": len(self._d),
                    "items": sum(len(v) for v in self._d.values())}


class JitEngine:
    """One instance per deployment. Concurrency contract (explicit):

    - DIFFERENT runs are isolated: run bookkeeping lives under a lock and
      per-call catalog/policy overrides are locals, so concurrent agents
      (the multi-agent coordinator's run_parallel) never compile against
      each other's view.
    - WITHIN one run, steps MUST execute sequentially. Every framework
      path and the coordinator guarantee this (one agent = one thread of
      control). The run's mutable fields (last_outcome, user_message,
      max_step, current) and the preload window's one-shot take->consume
      are safe ONLY under that assumption; do not drive two concurrent
      begin_step calls for the SAME run_id.
    - The model backend governs its own concurrency and call timeouts.
    """

    def __init__(self, catalog: Catalog, policy: DeveloperPolicy,
                 model: SelectorBackend | None, hot_store=None):
        self.catalog = catalog
        self.policy = policy
        self.model = model
        self.window = PreloadWindow(hot_store)
        self.paged = PageRegistry()
        self.runs: dict[str, RunState] = {}
        self.recall_log: list[dict[str, Any]] = []
        self.stats = {"steps": 0, "model": 0, "preload": 0, "auto": 0,
                      "recalls": 0, "recalls_refused": 0,
                      "paged_items": 0, "pages_served": 0,
                      "page_integrity_failures": 0,
                      "attention_page_trims": 0,
                      "attention_small_trims": 0,
                      "attention_forced_page_trims": 0,
                      "attention_forced_small_trims": 0,
                      "recall_budget_refusals": 0,
                      "recall_evictions": 0,
                      "notice_residual_tokens": 0,
                      "overflow_blocks": 0,
                      "overflow_ids_total": 0,
                      "overflow_residual_tokens": 0,
                      "recency_blocks": 0,
                      "searches": 0,
                      "recall_log_overflow": 0,
                      "entity_refusals": 0,
                      "verifier_demotions": 0}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # run intent + OTel ingestion (any framework)
    # ------------------------------------------------------------------
    def set_run_intent(self, run_id: str, user_message: str,
                       phase: str | None = None,
                       entity_id: str | None = None) -> None:
        """entity_id scopes the run to one person (personal isolation):
        set it and every selection / fetch / recall path refuses items
        belonging to any OTHER entity. '' or None = unattributed run
        (sees global/shared items only)."""
        with self._lock:
            run = self.runs.setdefault(run_id, RunState(run_id=run_id))
            run.user_message = user_message
            if phase is not None:
                run.phase = phase
            if entity_id is not None:
                run.entity_id = entity_id

    def record_outcome(self, run_id: str, outcome_text: str,
                       is_error: bool = False) -> None:
        """Report step N's outcome so step N+1 gets it as
        last_action_outcome (drives the error-pivot guard). The prior
        outcome graduates into the bounded RECENT-OUTCOMES FIFO."""
        with self._lock:
            run = self.runs.setdefault(run_id, RunState(run_id=run_id))
            _push_outcome(run, outcome_text)
            run.last_was_error = is_error

    def ingest_event(self, ev: CanonicalEvent,
                     payloads: dict[str, str],
                     catalog: Catalog | None = None,
                     policy: DeveloperPolicy | None = None) -> StepResult | None:
        """OTel sink entry point. Every canonical event updates run state;
        STEP_BOUNDARY events run the full per-step cycle.

        catalog / policy optional per-call OVERRIDES (thread-safe locals —
        never engine attribute swaps): the multi-agent coordinator passes
        each agent's effective view this way so concurrent agents can never
        compile against each other's catalog/policy."""
        with self._lock:
            run = self.runs.setdefault(ev.run_id, RunState(run_id=ev.run_id))
        if payloads.get("output"):
            _push_outcome(run, str(payloads["output"]))
        if ev.status.value == "error":
            run.last_was_error = True
        attrs = ev.attributes or {}
        um = attrs.get("jit.user_message")
        if isinstance(um, str) and um:
            run.user_message = um
        ph = attrs.get("jit.phase")
        if isinstance(ph, str) and ph:
            run.phase = ph
        en = attrs.get("jit.entity_id")
        if isinstance(en, str) and en:
            run.entity_id = en
        if ev.kind is not EventKind.STEP_BOUNDARY:
            return None
        step_number = ev.step_number
        if step_number is None:
            # framework did not provide a step number: the engine keeps its
            # own monotonic logical counter for the preload window
            step_number = run.max_step + 1
        run.max_step = max(run.max_step, step_number)
        state = StepState(
            run_id=ev.run_id, step_number=step_number,
            agent_name=ev.agent_name, framework=ev.framework.value,
            phase=run.phase, user_message=run.user_message,
            last_action_outcome=run.last_outcome)
        err = run.last_was_error
        run.last_was_error = False       # consumed by this boundary
        result = self.begin_step(state, last_was_error=err,
                                 catalog=catalog, policy=policy)
        with self._lock:
            run.current = result
        return result

    def context_for(self, run_id: str) -> AgentContext | None:
        run = self.runs.get(run_id)
        return run.current.agent_context if run and run.current else None

    # ------------------------------------------------------------------
    # PERSONAL ISOLATION — entity scoping (structural, pre-selection)
    # ------------------------------------------------------------------
    def _scoped_for_entity(self, cat: Catalog, pol: DeveloperPolicy,
                           entity_id: str) -> tuple[Catalog, DeveloperPolicy, int]:
        """Filter catalog + policy memory blocks to what THIS entity may
        see, BEFORE the selector prompt is built — another person's items
        never enter the candidate window, so the model cannot select them,
        FETCH cannot deliver them, and the preload fast path (whose include
        list is re-checked against candidate_ids) cannot smuggle them in.
        Global/shared items (entity_id '') stay visible to everyone.
        Returns (scoped_catalog, scoped_policy, n_hidden)."""
        if not entity_id:
            return cat, pol, 0
        items = [it for it in cat.all()
                 if entity_guard(it.attrs.get("entity_id", ""), entity_id)]
        blocks = [b for b in pol.memory_blocks
                  if entity_guard(getattr(b, "entity_id", ""), entity_id)]
        n_hidden = (len(cat.all()) - len(items)
                    + len(pol.memory_blocks) - len(blocks))
        if n_hidden == 0:
            return cat, pol, 0
        scoped_pol = replace(pol, memory_blocks=blocks)
        return Catalog(items), scoped_pol, n_hidden

    def _run_entity(self, run_id: str) -> str:
        run = self.runs.get(run_id)
        return run.entity_id if run else ""

    def _isolation_refusal(self, run_id: str, item_id: str,
                           item_entity: str) -> None:
        """Loud, counted, logged cross-entity refusal (recall paths)."""
        self._log_recall(run_id, item_id, ok=False,
                         reason=refusal_reason(item_entity,
                                               self._run_entity(run_id)))
        self._bump("recalls_refused")
        self._bump("entity_refusals")

    # ------------------------------------------------------------------
    # THE CYCLE
    # ------------------------------------------------------------------
    def begin_step(self, state: StepState,
                   last_was_error: bool = False,
                   catalog: Catalog | None = None,
                   policy: DeveloperPolicy | None = None) -> StepResult:
        """catalog / policy: optional per-call overrides (thread-safe;
        used by the multi-agent coordinator — one engine, many agents)."""
        cat = catalog if catalog is not None else self.catalog
        pol = policy if policy is not None else self.policy
        t0 = time.perf_counter_ns()
        with self._lock:
            run = self.runs.setdefault(state.run_id,
                                       RunState(run_id=state.run_id))
        if state.step_number is None:
            state.step_number = run.max_step + 1
        run.max_step = max(run.max_step, state.step_number)

        # [0] ENTITY SCOPE — personal isolation applied BEFORE the wipe
        # builds the selector's candidate view: cross-entity items are not
        # "removed after selection", they never exist for this run.
        cat, pol, entity_hidden = self._scoped_for_entity(
            cat, pol, run.entity_id)

        # [1] WIPE — pure rebuild. PERF (static-path p99, 2026-11-18):
        # the wipe stages 1-4 (blocks, visible set, prefilter) are computed
        # ONCE here and shared by the selector prompt (cold path only) and
        # the compile — the old flow paid the full prefilter twice per
        # step, which alone blew the 10 ms p99 budget on a 3k-item catalog
        # (measured 31 ms p99; see validation/context_accuracy.py).
        win = candidate_window(state, cat, pol)
        working, vis_catalog, candidates, _blocks = win
        items = self._items_map(cat, pol)
        candidate_ids = {it.id for it in candidates}
        cand_ranked = [it.id for it in candidates]
        visible_ids = vis_catalog.ids()

        # full-context arm: every visible item (what a no-JIT agent carries)
        full_context_tokens = sum(
            items[i].tokens for i in visible_ids if i in items)

        # [2] SWAP-IN — deterministic guards decide fast vs cold
        digest = _digest(state.user_message)
        take = self.window.take(state.run_id, state.step_number, digest,
                                last_was_error)

        # [3] SELECT — the model. The selector prompt (the frozen-contract
        # JSON the model reads) is built ONLY on the cold path: a preload
        # hit swaps the include set in directly and never pays the prompt
        # build — the fast path stays lean on huge catalogs too.
        sel: Selection
        if take.outcome == "hit" and take.entry is not None:
            include = [i for i in take.entry.include if i in candidate_ids]
            sel = Selection(include=include, preload_next=[],
                            rationale=f"preloaded: {take.entry.rationale}")
            model_latency_ms = 0.0
            source = "preload"
        else:
            source = "auto"
            model_latency_ms = 0.0
            sel = Selection(parse_ok=False, error="no model configured")
            if self.model is not None:
                sel_ctx, _ = selector_prompt(state, cat, pol, window=win)
                t_call = time.perf_counter_ns()
                try:
                    sel = self.model.select(sel_ctx.user_prompt,
                                            candidate_ids)
                    source = "model"
                except ModelUnavailable:
                    sel = Selection(parse_ok=False,
                                    error="model unavailable")
                model_latency_ms = (time.perf_counter_ns() - t_call) / 1e6

        # [4] ENFORCE — static, hard (never_include wins, budget, phases);
        # the precomputed window is passed down (no second prefilter pass)
        if sel.parse_ok:
            compiled = compile_step_context(state, cat, pol,
                                            model_selection=sel.include,
                                            window=win)
        else:
            # unparseable or unreachable: deterministic default selection
            compiled = compile_step_context(state, cat, pol,
                                            model_selection=None,
                                            window=win)
            if source == "model":
                source = "auto"

        # [4.5] VERIFY — deterministic zero-evidence gate (gold-blind;
        # engine/verifier.py). REFERENCE items (doc/file, >= 64 tokens)
        # the selector included but justified NOWHERE — not in the turn
        # text, not in its own rationale — are demoted to ADDRESS-ONLY
        # presence: payload out of the window, one ledger line in, full
        # verbatim payload one fetch_hidden_context call away. A demotion
        # error costs one recall — never a lost detail. Measured against
        # 393 real past model decisions: zero gold mistakes. Never touches
        # tools (action affordances), critical kinds, developer-forced ids,
        # phase pins or oversized (already ledgered) items; disabled by
        # policy.verifier_demote = False.
        demoted: list[str] = []
        vlines = ""
        v_ledger_tokens = 0
        if getattr(pol, "verifier_demote", True):
            kept_ids, demoted = verifier_prune(compiled.final_ids, state,
                                               items, pol,
                                               rationale=sel.rationale)
            if demoted:
                vstats = dict(compiled.stats)
                vstats["verifier_demoted"] = list(demoted)
                compiled = replace(compiled, final_ids=kept_ids,
                                   stats=vstats)
                vlines = verifier_ledger_lines(demoted, items)
                v_ledger_tokens = est_tokens(vlines)
                with self._lock:
                    self.stats["verifier_demotions"] += len(demoted)

        # [5]+[6] FETCH + ASSEMBLE — real payload content into the context.
        # Oversized items (> policy.page_tokens) are delivered through the
        # ZERO-LOSS PAGED LEDGER (compiler/paging.py): manifest + first
        # page in-window (edge-anchored), every remaining byte addressable
        # verbatim via fetch_pages(). Small items: unchanged raw payload.
        page_tokens = pol.page_tokens
        small_blocks: list[ContextBlock] = []
        manifests: list[PageManifest] = []
        manifest_of: dict[str, PageManifest] = {}
        page_blocks: list[ContextBlock] = []
        for iid in compiled.final_ids:
            if iid not in items:
                continue
            it = items[iid]
            if it.tokens > page_tokens:
                paged = self._paged_for(pol, state, iid, it)
                manifests.append(paged.manifest)
                manifest_of[iid] = paged.manifest
                page_blocks.append(ContextBlock(
                    item_id=f"{iid}#p1", kind=f"{it.kind}/page",
                    name=it.name,
                    content=render_page(paged.manifest, 1, paged.pages[0]),
                    tokens=est_tokens(paged.pages[0])))
                with self._lock:
                    self.stats["paged_items"] += 1
                    self.stats["pages_served"] += 1
            else:
                small_blocks.append(ContextBlock(item_id=iid, kind=it.kind,
                                                 name=it.name,
                                                 content=it.content,
                                                 tokens=max(1, it.tokens)))
        # Hard attention guard: the ASSEMBLED prompt (ledger + trim
        # notice + pages + small items + turn) must stay under
        # pol.attention_budget_tokens (default 24576 < the ~30k
        # attention-degradation onset). Degradation order, never bytes:
        #   1. non-forced PAGE BLOCKS — least relevant first, then
        #      largest (still exactly fetchable via fetch_pages)
        #   2. non-forced SMALL ITEMS — least relevant first, then
        #      largest (exactly recallable via fetch_hidden_context)
        #   3. forced (always_keep) page blocks — only under existential
        #      budget pressure, never silently: own counters + notice
        #   4. forced small items — same
        # Relevance uses the SAME query family as the candidate menu
        # (request anchors, last outcome steers), so the ranking that
        # built the menu and the ordering that trims it can never
        # disagree about what matters this step. The PAGED-LEDGER is
        # never a drop candidate: it is the map to what is addressable.
        # If the turn text alone exceeds the budget the residual is
        # honest — nothing left to drop.
        #
        # RECALL-VISIBILITY CONTRACT (REVERSED ON PURPOSE 2026-11-18;
        # the three pinning tests were rewritten in the same change):
        # every id removed from this step's window — by the compiler
        # budget, by stages 1-2, or from forced items in stages 3-4 — is
        # NAMED to the agent in the capped TRIM-NOTICE block below, and
        # the full uncapped list is demand-pull via
        # fetch_trimmed_manifest(). Rationale: an agent cannot ask for
        # something it does not know exists; "saved but unfindable" is
        # lost in practice. What stays demand-pull is the CONTENT: the
        # engine never re-injects dropped bytes, and the cross-step
        # repair channel is unchanged — the agent's own span output
        # becomes last_action_outcome (capped at OUTCOME_MAX=240 chars)
        # and re-ranks the NEXT candidate menu (_candidate_window).
        turn_tokens = (est_tokens(state.user_message)
                       + est_tokens(state.last_action_outcome))
        # RECENT-OUTCOMES block (defect #7 "no recent chat"): bounded
        # FIFO of PRIOR outcome strings — the exact captured bytes (each
        # already <= OUTCOME_MAX at capture), never re-edited, oldest
        # dropped first when RECENT_BLOCK_TOKENS_MAX binds. The current
        # step's outcome still renders at the tail, so no duplication.
        # Never a guard drop candidate (not in the pools) but counted in
        # `over`, so the hard budget guarantee holds.
        recent_show = list(run.recent_outcomes[-RECENT_OUTCOMES_SHOWN:])
        recency_block: ContextBlock | None = None
        if recent_show:
            def _recency_text(entries: list[str]) -> str:
                return ("RECENT STEP OUTCOMES (oldest first, exact "
                        "text):\n"
                        + "\n".join(f"  {i}. {t}" for i, t in
                                     enumerate(entries, 1)))
            rtext = _recency_text(recent_show)
            while (est_tokens(rtext) > RECENT_BLOCK_TOKENS_MAX
                   and len(recent_show) > 1):
                recent_show = recent_show[1:]
                rtext = _recency_text(recent_show)
            recency_block = ContextBlock(
                item_id=RECENT_BLOCK_ID, kind="recency",
                name="recent_outcomes", content=rtext,
                tokens=est_tokens(rtext))
            with self._lock:
                self.stats["recency_blocks"] += 1
        recency_tokens = recency_block.tokens if recency_block else 0
        budget = pol.attention_budget_tokens
        ledger_est = est_tokens(render_ledger(manifests)) if manifests \
            else 0
        over = (PREAMBLE_TOKENS + turn_tokens + recency_tokens
                + ledger_est + v_ledger_tokens
                + sum(b.tokens for b in page_blocks + small_blocks)) \
            - budget
        dropped_pages: list[str] = []
        dropped_small: list[str] = []
        dropped_f_pages: list[str] = []
        dropped_f_small: list[str] = []
        if over > 0:
            query_text = (f"{state.user_message} "
                          f"{state.last_action_outcome}").strip()
            forced_ids = {i for i in pol.always_keep if i in items}

            def _rel(iid: str) -> float:
                it = items.get(iid)
                if it is None:
                    return 0.0
                return relevance(query_text, state.query_embedding, it)

            def _drop(pool: list[ContextBlock], key, record: list[str],
                      stat_key: str, forced_ok: bool) -> None:
                nonlocal over
                for b in sorted(pool, key=key):
                    if over <= 0:
                        break
                    if (b.item_id.split("#", 1)[0] in forced_ids) \
                            != forced_ok:
                        continue      # stages 1-2: non-forced only;
                                      # stages 3-4: forced only
                    pool.remove(b)
                    over -= b.tokens
                    record.append(b.item_id.split("#", 1)[0])
                    with self._lock:
                        self.stats[stat_key] += 1

            _drop(page_blocks,
                  key=lambda b: (_rel(b.item_id.split("#", 1)[0]),
                                 -b.tokens, b.item_id),
                  record=dropped_pages, stat_key="attention_page_trims",
                  forced_ok=False)
            if over > 0:
                _drop(small_blocks,
                      key=lambda b: (_rel(b.item_id), -b.tokens,
                                     b.item_id),
                      record=dropped_small,
                      stat_key="attention_small_trims", forced_ok=False)
            if over > 0:
                # stages 1-2 exhausted the non-forced blocks; only
                # forced ones can remain in the pools
                _drop(page_blocks,
                      key=lambda b: (_rel(b.item_id.split("#", 1)[0]),
                                     -b.tokens, b.item_id),
                      record=dropped_f_pages,
                      stat_key="attention_forced_page_trims",
                      forced_ok=True)
                if over > 0:
                    _drop(small_blocks,
                          key=lambda b: (_rel(b.item_id), -b.tokens,
                                         b.item_id),
                          record=dropped_f_small,
                          stat_key="attention_forced_small_trims",
                          forced_ok=True)

        # EDGE ANCHORING (lost-in-the-middle guard): ledger first, then
        # the trim notice, then the menu-overflow digest, then the
        # recency window, then pages, then small payloads; the current
        # turn renders last in render_agent_prompt. Nothing critical
        # parks in the middle. The ledger is re-rendered AFTER the guard
        # with the honest in-window status of every paged item — a line
        # never claims "in-window: p1" once that page was trimmed (the
        # trimmed tail is shorter, so the pre-guard estimate above stays
        # an upper bound and the guarantee holds). The same re-render
        # runs after EVERY mid-step mutation (evictions, page appends —
        # _rerender_ledger), so the TOC cannot go stale mid-step either.
        blocks: list[ContextBlock] = []
        # VERIFIER-LEDGER — demoted-to-address items, edge-anchored first:
        # the agent always sees WHAT exists and HOW to recall it (same
        # philosophy as the paged ledger; counted in the budget above).
        if demoted:
            blocks.append(ContextBlock(
                item_id="VERIFIER-LEDGER", kind="verifier_ledger",
                name="zero_evidence_demoted", content=vlines,
                tokens=v_ledger_tokens))
        if manifests:
            in_window = {b.item_id.split("#", 1)[0] for b in page_blocks}
            ledger = render_ledger(manifests, in_window=in_window)
            blocks.append(ContextBlock(
                item_id="PAGED-LEDGER", kind="ledger",
                name="paged_memory_ledger", content=ledger,
                tokens=est_tokens(ledger)))

        # TRIM NOTICE — the agent-facing half of the contract above:
        # pointers only, capped by pol.trim_notice_tokens AND by live
        # headroom; the uncapped tail is demand-pull via
        # fetch_trimmed_manifest(). Zero-loss is untouched: no byte is
        # ever summarized, edited or re-injected.
        compiler_drops = list(compiled.stats.get("budget_dropped_ids", []))
        if (dropped_pages or dropped_small or dropped_f_pages
                or dropped_f_small or compiler_drops):
            body_tokens = (sum(b.tokens for b in blocks)
                           + sum(b.tokens for b in page_blocks + small_blocks)
                           + recency_tokens)
            headroom = budget - (PREAMBLE_TOKENS + turn_tokens
                                 + body_tokens)
            cap = max(min(pol.trim_notice_tokens, max(headroom, 0)), 16)
            groups: list[tuple[str, list[str]]] = []
            if compiler_drops:
                groups.append(("cut by the selection budget",
                               compiler_drops))
            if dropped_pages:
                groups.append(("page blocks trimmed (rest stays paged)",
                               dropped_pages))
            if dropped_small:
                groups.append(("items trimmed", dropped_small))
            if dropped_f_pages or dropped_f_small:
                groups.append(("forced items trimmed (budget pressure)",
                               dropped_f_pages + dropped_f_small))
            notice, notice_tokens = _render_trim_notice(
                groups, items, manifest_of, cap)
            if notice_tokens > max(headroom, 0):
                with self._lock:
                    self.stats["notice_residual_tokens"] += (
                        notice_tokens - max(headroom, 0))
            blocks.append(ContextBlock(
                item_id=TRIM_NOTICE_ID, kind="notice",
                name="trim_notice", content=notice,
                tokens=notice_tokens))
        # MENU OVERFLOW (defect #10 "menu can miss things"): when a menu
        # cap applied (visible > MAX_DIRECT), the ids that did not make
        # the window become NAMEABLE — ranked candidates first (the
        # near-misses), then the beyond-menu tail, minus everything the
        # trim notice already names (one map, no double naming). The
        # capped block below shows the head of this ranked list;
        # fetch_overflow_manifest() serves the whole list in bounded
        # pages; search_visible(query) re-ranks the full visible set
        # when the menu was built with the wrong query.
        overflow_ids: list[str] = []
        if len(visible_ids) > MAX_DIRECT:
            in_window_bases = (
                {b.item_id.split("#", 1)[0] for b in page_blocks}
                | {b.item_id for b in small_blocks})
            already_named = (set(compiler_drops) | set(dropped_pages)
                             | set(dropped_small) | set(dropped_f_pages)
                             | set(dropped_f_small))
            for iid in cand_ranked:
                if (iid not in in_window_bases
                        and iid not in already_named):
                    overflow_ids.append(iid)
            overflow_ids.extend(sorted(
                visible_ids - set(cand_ranked) - in_window_bases
                - already_named))
        if overflow_ids:
            body_tokens = (sum(b.tokens for b in blocks)
                           + sum(b.tokens
                                 for b in page_blocks + small_blocks)
                           + recency_tokens)
            headroom = budget - (PREAMBLE_TOKENS + turn_tokens
                                 + body_tokens)
            cap = max(min(pol.overflow_notice_tokens,
                          max(headroom, 0)), 16)
            otext, otokens = _render_overflow_notice(
                overflow_ids, items, cap)
            if otokens > max(headroom, 0):
                with self._lock:
                    self.stats["overflow_residual_tokens"] += (
                        otokens - max(headroom, 0))
            blocks.append(ContextBlock(
                item_id=OVERFLOW_BLOCK_ID, kind="notice",
                name="menu_overflow", content=otext,
                tokens=otokens))
            with self._lock:
                self.stats["overflow_blocks"] += 1
                self.stats["overflow_ids_total"] += len(overflow_ids)

        if recency_block is not None:
            blocks.append(recency_block)
        blocks.extend(page_blocks)
        blocks.extend(small_blocks)
        agent_context = AgentContext(
            run_id=state.run_id, step_number=state.step_number,
            blocks=blocks, user_message=state.user_message,
            last_action_outcome=state.last_action_outcome)
        agent_context.stats["entity_hidden_count"] = entity_hidden
        static_latency_ms = (time.perf_counter_ns() - t0) / 1e6 - model_latency_ms

        # [7] PRELOAD — the same model response already carried needs_next
        preload_stored: list[str] = []
        if sel.parse_ok and sel.preload_next:
            valid_next = [i for i in sel.preload_next if i in items]
            if valid_next:
                self.window.put(state.run_id, state.step_number + 1,
                                valid_next, sel.rationale, digest)
                preload_stored = valid_next

        result = StepResult(
            state=state, compiled=compiled, agent_context=agent_context,
            selection_source=source, model_latency_ms=model_latency_ms,
            static_latency_ms=max(0.0, static_latency_ms),
            preload_stored=preload_stored,
            full_context_tokens=full_context_tokens,
            parse_ok=sel.parse_ok, rejected_ids=sel.rejected_ids,
            rationale=sel.rationale,
            trimmed_pages=dropped_pages, trimmed_small=dropped_small,
            trimmed_forced_pages=dropped_f_pages,
            trimmed_forced_small=dropped_f_small,
            overflow_ids=overflow_ids,
            verifier_demoted=demoted)
        with self._lock:
            run.current = result
            self.stats["steps"] += 1
            self.stats[source] += 1
        return result

    # ------------------------------------------------------------------
    # [8] RECALL — two-phase clear safety net
    # ------------------------------------------------------------------
    def _recall_headroom(self, run_id: str,
                         pol: DeveloperPolicy) -> tuple[int, int] | None:
        """(headroom, used) for the run's LIVE window under pol's
        attention budget, or None when no live step exists (nothing to
        guard). MID-STEP RECALL BUDGET (audit fix 2026-11-18): recall
        appends count against the same ceiling as assembly — the hard
        attention guarantee now holds for the WHOLE step, not just
        begin_step. One step can no longer pull pages without limit;
        refusals are honest and counted, the bytes stay stored for the
        next step."""
        run = self.runs.get(run_id)
        if run is None or run.current is None:
            return None
        ctx = run.current.agent_context
        used = (PREAMBLE_TOKENS + est_tokens(ctx.user_message)
                + est_tokens(ctx.last_action_outcome) + ctx.tokens)
        return pol.attention_budget_tokens - used, used

    def _refuse_recall_budget(self, run_id: str, item_id: str,
                              detail: str) -> RecallResult:
        self._log_recall(run_id, item_id, ok=False,
                         reason=f"recall budget: {detail}")
        self._bump("recalls_refused")
        self._bump("recall_budget_refusals")
        return RecallResult(ok=False, item_id=item_id,
                            reason=f"recall budget: {detail}")

    def _rerender_trim_notice(self, run_id: str, pol: DeveloperPolicy,
                              items: dict[str, Any]) -> None:
        """Re-render the TRIM-NOTICE block after mid-step evictions so it
        keeps naming EVERY id missing from the window — the notice is
        the agent's map of what was cut; it must never go stale."""
        run = self.runs.get(run_id)
        if run is None or run.current is None:
            return
        cur = run.current
        ctx = cur.agent_context
        compiler_drops = list(dict.fromkeys(
            cur.compiled.stats.get("budget_dropped_ids", [])))
        t_pages = list(dict.fromkeys(cur.trimmed_pages))
        t_small = list(dict.fromkeys(cur.trimmed_small))
        t_f = list(dict.fromkeys(cur.trimmed_forced_pages
                                 + cur.trimmed_forced_small))
        if not (t_pages or t_small or t_f or compiler_drops):
            return
        groups: list[tuple[str, list[str]]] = []
        if compiler_drops:
            groups.append(("cut by the selection budget", compiler_drops))
        if t_pages:
            groups.append(("page blocks trimmed (rest stays paged)",
                           t_pages))
        if t_small:
            groups.append(("items trimmed", t_small))
        if t_f:
            groups.append(("forced items trimmed (budget pressure)", t_f))
        manifests: dict[str, PageManifest] = {}
        for iid in set(t_pages):
            p = self.paged.get(run_id, iid)
            if p is not None:
                manifests[iid] = p.manifest
        hh = self._recall_headroom(run_id, pol)
        headroom = hh[0] if hh is not None else pol.trim_notice_tokens
        cap = max(min(pol.trim_notice_tokens, max(headroom, 0)), 16)
        text, ntok = _render_trim_notice(groups, items, manifests, cap)
        notice_b = next((b for b in ctx.blocks
                         if b.item_id == TRIM_NOTICE_ID), None)
        if notice_b is None:
            pos = 1 if (ctx.blocks
                        and ctx.blocks[0].item_id == "PAGED-LEDGER") else 0
            ctx.blocks.insert(pos, ContextBlock(
                item_id=TRIM_NOTICE_ID, kind="notice",
                name="trim_notice", content=text, tokens=ntok))
        else:
            notice_b.content = text
            notice_b.tokens = ntok

    def _rerender_ledger(self, run_id: str) -> None:
        """Materialized-view maintenance for the PAGED-LEDGER (defect #9
        residual, 2026-11-18): the ledger is a VIEW of which pages are
        in-window, so EVERY mutation of the page blocks — a mid-step
        eviction in _make_headroom, a fetch_pages append, a
        fetch_hidden_context page-1 swap-in — re-renders it. A ledger
        line may never claim \"in-window: p1\" for a page that was
        evicted, and an appended page must be claimed. in_window here is
        the set of bases whose p1 BLOCK is present (the manifest line
        speaks about p1 specifically; an item fetched at p3 only renders
        the honest \"p1 trimmed\" tail)."""
        run = self.runs.get(run_id)
        if run is None or run.current is None:
            return
        ctx = run.current.agent_context
        bases = {b.item_id.split("#", 1)[0] for b in ctx.blocks
                 if "#" in b.item_id}
        ledger_b = next((b for b in ctx.blocks
                         if b.item_id == "PAGED-LEDGER"), None)
        if not bases:
            if ledger_b is not None:
                ctx.blocks.remove(ledger_b)
            return
        manifests: list[PageManifest] = []
        for iid in sorted(bases):
            p = self.paged.get(run_id, iid)
            if p is not None:
                manifests.append(p.manifest)
        p1_present = {b.item_id.split("#", 1)[0] for b in ctx.blocks
                      if b.item_id.endswith("#p1")}
        ledger = render_ledger(manifests, in_window=p1_present)
        ntok = est_tokens(ledger)
        if ledger_b is None:
            ctx.blocks.insert(0, ContextBlock(
                item_id="PAGED-LEDGER", kind="ledger",
                name="paged_memory_ledger", content=ledger,
                tokens=ntok))
        else:
            ledger_b.content = ledger
            ledger_b.tokens = ntok

    def _make_headroom(self, run_id: str, pol: DeveloperPolicy,
                       cat: Catalog | None, need_tokens: int) -> int:
        """EVICT-ON-RECALL: when the agent NAMES an id mid-step and the
        window is full, the engine trades away the least relevant
        in-window block to make room — the ask is the strongest relevance
        signal there is, so demand-pull recall SUCCEEDS instead of
        refusing on a full window. Evicted ids join the step's trim
        records and the TRIM-NOTICE is re-rendered, so the map of what
        is missing stays honest; bytes are never lost (everything stays
        fetchable). The ledger and the notice itself are never evicted;
        forced (always_keep) blocks evict last — mirroring the guard.
        Returns the headroom after eviction (may still be < need when
        nothing is evictable; the caller then refuses honestly)."""
        run = self.runs.get(run_id)
        if run is None or run.current is None:
            return 0
        cur = run.current
        ctx = cur.agent_context
        hh = self._recall_headroom(run_id, pol)
        headroom = hh[0] if hh is not None else 0
        if headroom >= need_tokens:
            return headroom
        items = self._items_map(cat, pol)
        query_text = (f"{cur.state.user_message} "
                      f"{cur.state.last_action_outcome}").strip()
        q_emb = cur.state.query_embedding
        forced = set(pol.always_keep)
        protected = {"PAGED-LEDGER", TRIM_NOTICE_ID, OVERFLOW_BLOCK_ID,
                     RECENT_BLOCK_ID}

        def _score(b: ContextBlock) -> tuple[int, float, int, str]:
            iid = b.item_id.split("#", 1)[0]
            it = items.get(iid)
            rel = (relevance(query_text, q_emb, it)
                   if it is not None else 0.0)
            return (1 if iid in forced else 0, rel, -b.tokens, b.item_id)

        while headroom < need_tokens:
            cands = [b for b in ctx.blocks if b.item_id not in protected]
            if not cands:
                break
            victim = min(cands, key=_score)
            ctx.blocks.remove(victim)
            headroom += victim.tokens
            base = victim.item_id.split("#", 1)[0]
            if "#" in victim.item_id:
                cur.trimmed_pages.append(base)
            else:
                cur.trimmed_small.append(base)
            with self._lock:
                self.stats["recall_evictions"] += 1
            self._rerender_trim_notice(run_id, pol, items)
        # the ledger is a materialized view of the page blocks — after
        # evictions it must stop claiming evicted pages (defect #9)
        self._rerender_ledger(run_id)
        return headroom

    def _paged_for(self, pol: DeveloperPolicy, state: StepState,
                   iid: str, it) -> PagedItem:
        """Get or build the paged form of an oversized item for THIS run.
        Re-pages when the content digest changed so a stale page can
        never be served for updated content (exact sha256 compare — not
        a token-estimate heuristic)."""
        import hashlib as _hl
        content_sha = _hl.sha256(
            it.content.encode("utf-8", "surrogatepass")).hexdigest()
        paged = self.paged.get(state.run_id, iid)
        if paged is not None and paged.manifest.sha256 != content_sha:
            paged = None
        if paged is None:
            paged = page_content(it.content, item_id=iid, name=it.name,
                                 kind=it.kind, page_tokens=pol.page_tokens)
            if not verify_paged(paged):
                raise RuntimeError(
                    f"paged integrity failure at registration: {iid}")
            self.paged.register(state.run_id, paged)
        return paged

    def fetch_pages(self, run_id: str, item_id: str,
                    page_numbers: list[int],
                    policy: DeveloperPolicy | None = None,
                    catalog: Catalog | None = None) -> list[RecallResult]:
        """Page-granular zero-loss recall: fetch EXACT pages of an
        oversized item, VERBATIM, digest-verified on every serve.

        Contract (mirror of fetch_hidden_context):
          - never_include ids are refused (privacy lever first)
          - out-of-range pages are refused with the page count in the
            reason (nothing silently clamped)
          - a digest mismatch is an INTEGRITY FAILURE: the page is NOT
            served, the failure is counted and logged — corrupted memory
            must never reach the agent quietly
          - served content is the RAW page slice; concatenating every
            page 1..n reproduces the item byte-for-byte
        """
        pol = policy if policy is not None else self.policy
        cat = catalog if catalog is not None else self.catalog
        items = self._items_map(cat, pol)
        if item_id in pol.never_include:
            self._log_recall(run_id, item_id, ok=False,
                             reason="never_include (privacy lever)")
            self._bump("recalls_refused")
            return [RecallResult(ok=False, item_id=item_id,
                                 reason="refused: id is in never_include")]
        it = items.get(item_id)
        if it is None:
            self._log_recall(run_id, item_id, ok=False, reason="unknown id")
            self._bump("recalls_refused")
            return [RecallResult(ok=False, item_id=item_id,
                                 reason=f"unknown id {item_id!r}")]
        item_entity = it.attrs.get("entity_id", "")
        if not entity_guard(item_entity, self._run_entity(run_id)):
            # personal isolation: a page recall for another entity's item
            # is refused exactly like a never_include id — loud, counted,
            # never served.
            self._isolation_refusal(run_id, item_id, item_entity)
            return [RecallResult(ok=False, item_id=item_id,
                                 reason=refusal_reason(
                                     item_entity, self._run_entity(run_id)))]
        if it.tokens <= pol.page_tokens:
            return [RecallResult(
                ok=False, item_id=item_id,
                reason=(f"item fits one window ({it.tokens} tokens <= "
                        f"{pol.page_tokens}); use fetch_hidden_context"))]
        state_like = StepState(run_id=run_id, step_number=0)
        paged = self._paged_for(pol, state_like, item_id, it)
        m = paged.manifest
        out: list[RecallResult] = []
        run = self.runs.get(run_id)
        for no in page_numbers:
            if not (1 <= no <= m.n_pages):
                self._log_recall(run_id, item_id, ok=False,
                                 reason=f"page {no} out of range 1..{m.n_pages}")
                self._bump("recalls_refused")
                out.append(RecallResult(
                    ok=False, item_id=item_id,
                    reason=f"page {no} out of range (1..{m.n_pages})"))
                continue
            if not verify_page(paged, no):
                self._log_recall(run_id, item_id, ok=False,
                                 reason=f"integrity failure: page {no} digest "
                                        f"mismatch — NOT served")
                with self._lock:
                    self.stats["page_integrity_failures"] += 1
                out.append(RecallResult(
                    ok=False, item_id=item_id,
                    reason=f"integrity failure on page {no}: digest mismatch, "
                           f"byte NOT served"))
                continue
            text = paged.pages[no - 1]
            if run is not None and run.current is not None:
                if f"{item_id}#p{no}" in run.current.agent_context.item_ids:
                    # IDEMPOTENT SERVE (audit fix 2026-11-18): the bytes
                    # are already in-window. Serve verbatim — the content
                    # contract holds — but append NOTHING (refetches used
                    # to stack duplicate blocks) and charge no budget.
                    self._log_recall(run_id, item_id, ok=True,
                                     reason=f"page {no}/{m.n_pages} already "
                                            f"in window — served verbatim, "
                                            f"no duplicate block")
                    self._bump("recalls")
                    self._bump("pages_served")
                    out.append(RecallResult(
                        ok=True, item_id=item_id, content=text,
                        tokens=est_tokens(text),
                        reason=f"page {no}/{m.n_pages} already in window "
                               f"(served verbatim, no duplicate block)"))
                    continue
                b_tokens = est_tokens(text)
                hh = self._recall_headroom(run_id, pol)
                if hh is not None and b_tokens > hh[0]:
                    hh2 = self._make_headroom(run_id, pol, cat, b_tokens)
                    if b_tokens > hh2:
                        out.append(self._refuse_recall_budget(
                            run_id, item_id,
                            f"live window at {hh[1]}/"
                            f"{pol.attention_budget_tokens} tokens and "
                            f"nothing evictable; page {no} ({b_tokens} "
                            f"tok) would exceed it — retry next step"))
                        continue
                run.current.agent_context.blocks.append(ContextBlock(
                    item_id=f"{item_id}#p{no}", kind=f"{it.kind}/page",
                    name=it.name,
                    content=render_page(m, no, text),
                    tokens=b_tokens))
                run.current.recalls.append(f"{item_id}#p{no}")
                # the ledger is a live view of the page blocks — the
                # appended page must be claimed (defect #9 residual)
                self._rerender_ledger(run_id)
            self._log_recall(run_id, item_id, ok=True,
                             reason=f"page {no}/{m.n_pages} served verbatim")
            self._bump("recalls")
            self._bump("pages_served")
            out.append(RecallResult(ok=True, item_id=item_id, content=text,
                                    tokens=est_tokens(text),
                                    reason=f"page {no}/{m.n_pages} verbatim"))
        return out

    def fetch_hidden_context(self, run_id: str, item_id: str,
                             policy: DeveloperPolicy | None = None,
                             catalog: Catalog | None = None
                             ) -> RecallResult:
        """policy / catalog: optional per-call overrides — the multi-agent
        coordinator passes the agent's effective view so per-agent
        never_include, shared blocks AND the agent catalog apply on recall."""
        pol = policy if policy is not None else self.policy
        items = self._items_map(catalog, pol)
        if item_id in pol.never_include:
            self._log_recall(run_id, item_id, ok=False,
                             reason="never_include (privacy lever)")
            self._bump("recalls_refused")
            return RecallResult(ok=False, item_id=item_id,
                                reason="refused: id is in never_include")
        it = items.get(item_id)
        if it is None:
            self._log_recall(run_id, item_id, ok=False,
                             reason="unknown id")
            self._bump("recalls_refused")
            return RecallResult(ok=False, item_id=item_id,
                                reason=f"unknown id {item_id!r}")
        item_entity = it.attrs.get("entity_id", "")
        if not entity_guard(item_entity, self._run_entity(run_id)):
            # personal isolation: recall refuses cross-entity ids exactly
            # like never_include ids — the two-phase clear safety net
            # recovers misses, it never overrides the isolation boundary.
            self._isolation_refusal(run_id, item_id, item_entity)
            return RecallResult(ok=False, item_id=item_id,
                                reason=refusal_reason(
                                    item_entity, self._run_entity(run_id)))
        if it.tokens > pol.page_tokens:
            # Oversized item: NEVER dump the blob into the live prompt —
            # that is exactly the lost-in-the-middle failure mode. Serve
            # manifest + page 1 and point at fetch_pages; every remaining
            # byte stays addressable verbatim. Zero loss, bounded window.
            state_like = StepState(run_id=run_id, step_number=0)
            paged = self._paged_for(pol, state_like, item_id, it)
            m = paged.manifest
            run = self.runs.get(run_id)
            if run is not None and run.current is not None:
                if f"{item_id}#p1" not in run.current.agent_context.item_ids:
                    b_tokens = est_tokens(paged.pages[0])
                    hh = self._recall_headroom(run_id, pol)
                    if hh is not None and b_tokens > hh[0]:
                        hh2 = self._make_headroom(run_id, pol, catalog,
                                                  b_tokens)
                        if b_tokens > hh2:
                            return self._refuse_recall_budget(
                                run_id, item_id,
                                f"live window at {hh[1]}/"
                                f"{pol.attention_budget_tokens} tokens "
                                f"and nothing evictable; page 1 "
                                f"({b_tokens} tok) would exceed it — "
                                f"retry next step")
                    run.current.agent_context.blocks.append(ContextBlock(
                        item_id=f"{item_id}#p1", kind=f"{it.kind}/page",
                        name=it.name,
                        content=render_page(m, 1, paged.pages[0]),
                        tokens=b_tokens))
                    run.current.recalls.append(f"{item_id}#p1")
                    # ledger view maintenance: the swapped-in page 1 must
                    # be claimed as in-window (defect #9 residual)
                    self._rerender_ledger(run_id)
            text = render_ledger([m]) + "\n" + render_page(m, 1,
                                                            paged.pages[0])
            self._log_recall(run_id, item_id, ok=True,
                             reason=f"oversized: manifest + page 1/"
                                    f"{m.n_pages}; rest via fetch_pages")
            self._bump("recalls")
            return RecallResult(
                ok=True, item_id=item_id, content=text,
                tokens=est_tokens(paged.pages[0]) + 64,
                reason=(f"oversized ({m.n_pages} pages): manifest + page 1 "
                        f"served; every remaining byte is available "
                        f"verbatim via fetch_pages({item_id!r}, [page, ...])"))
        run = self.runs.get(run_id)
        if run is not None and run.current is not None:
            if item_id not in run.current.agent_context.item_ids:
                b_tokens = max(1, it.tokens)
                hh = self._recall_headroom(run_id, pol)
                if hh is not None and b_tokens > hh[0]:
                    hh2 = self._make_headroom(run_id, pol, catalog,
                                              b_tokens)
                    if b_tokens > hh2:
                        return self._refuse_recall_budget(
                            run_id, item_id,
                            f"live window at {hh[1]}/"
                            f"{pol.attention_budget_tokens} tokens and "
                            f"nothing evictable; {item_id} ({b_tokens} "
                            f"tok) would exceed it — retry next step")
                run.current.agent_context.blocks.append(
                    ContextBlock(item_id=it.id, kind=it.kind, name=it.name,
                                 content=it.content,
                                 tokens=b_tokens))
                run.current.recalls.append(item_id)
        self._log_recall(run_id, item_id, ok=True, reason="recalled")
        self._bump("recalls")
        return RecallResult(ok=True, item_id=item_id, content=it.content,
                            tokens=max(1, it.tokens))

    def fetch_trimmed_manifest(self, run_id: str) -> RecallResult:
        """The FULL, uncapped list of ids removed from the CURRENT
        step's window — compiler budget drops, attention page/small
        trims, forced trims — one per line with its recall verb. The
        demand-pull tail of the capped in-window TRIM-NOTICE block:
        pointers only, bytes never summarized, nothing re-injected."""
        run = self.runs.get(run_id)
        if run is None or run.current is None:
            self._log_recall(run_id, TRIM_NOTICE_ID, ok=False,
                             reason="no live step for this run")
            self._bump("recalls_refused")
            return RecallResult(ok=False, item_id=TRIM_NOTICE_ID,
                                reason="no live step for this run")
        cur = run.current
        lines: list[str] = []
        for iid in dict.fromkeys(
                cur.compiled.stats.get("budget_dropped_ids", [])):
            lines.append(f'{iid} — fetch_hidden_context("{iid}") '
                         f"(cut by the selection budget)")
        for iid in dict.fromkeys(cur.trimmed_pages):
            lines.append(f'{iid} — fetch_pages("{iid}", [1]) (page form)')
        for iid in dict.fromkeys(cur.trimmed_small):
            lines.append(f'{iid} — fetch_hidden_context("{iid}")')
        for iid in dict.fromkeys(cur.trimmed_forced_pages):
            lines.append(f'{iid} — fetch_pages("{iid}", [1]) '
                         f"(forced, budget pressure)")
        for iid in dict.fromkeys(cur.trimmed_forced_small):
            lines.append(f'{iid} — fetch_hidden_context("{iid}") '
                         f"(forced, budget pressure)")
        text = ("TRIMMED THIS STEP (zero loss — every id below is held "
                "byte-exact):\n" + "\n".join(lines) if lines
                else "nothing was trimmed this step")
        self._log_recall(run_id, TRIM_NOTICE_ID, ok=True,
                         reason=f"manifest: {len(lines)} ids")
        self._bump("recalls")
        return RecallResult(ok=True, item_id=TRIM_NOTICE_ID, content=text,
                            tokens=est_tokens(text),
                            reason=f"{len(lines)} trimmed ids, each "
                                   f"verbatim-recallable")

    def fetch_overflow_manifest(self, run_id: str, offset: int = 0,
                                limit: int = OVERFLOW_MANIFEST_PAGE,
                                policy: DeveloperPolicy | None = None,
                                catalog: Catalog | None = None
                                ) -> RecallResult:
        """The ranked MENU-OVERFLOW list for the CURRENT step, in bounded
        pages: every visible id that did not make the window (candidates
        not selected first — the near-misses — then the beyond-menu
        tail), EXCLUDING ids the TRIM-NOTICE already names. The
        demand-pull tail of the capped MENU-OVERFLOW block: pointers
        only, bytes never summarized, nothing re-injected. Walk with
        offset/limit; the reason always carries the total so the agent
        knows when to stop paging."""
        limit = max(1, min(int(limit), OVERFLOW_MANIFEST_MAX))
        offset = max(0, int(offset))
        run = self.runs.get(run_id)
        if run is None or run.current is None:
            self._log_recall(run_id, OVERFLOW_BLOCK_ID, ok=False,
                             reason="no live step for this run")
            self._bump("recalls_refused")
            return RecallResult(ok=False, item_id=OVERFLOW_BLOCK_ID,
                                reason="no live step for this run")
        cur = run.current
        ids = cur.overflow_ids
        if not ids:
            self._log_recall(run_id, OVERFLOW_BLOCK_ID, ok=True,
                             reason="no overflow this step")
            self._bump("recalls")
            return RecallResult(
                ok=True, item_id=OVERFLOW_BLOCK_ID,
                content="nothing was left out of your window this step",
                tokens=8, reason="no overflow this step")
        if offset >= len(ids):
            self._log_recall(run_id, OVERFLOW_BLOCK_ID, ok=False,
                             reason=f"offset {offset} beyond end")
            self._bump("recalls_refused")
            return RecallResult(
                ok=False, item_id=OVERFLOW_BLOCK_ID,
                reason=(f"offset {offset} beyond end of the ranked list "
                        f"({len(ids)} ids; max offset {len(ids) - 1})"))
        page = ids[offset:offset + limit]
        items = self._items_map(catalog, policy)
        lines = []
        for iid in page:
            it = items.get(iid)
            if it is None:
                lines.append(f'  {iid} — fetch_hidden_context("{iid}")')
            else:
                lines.append(f'  {iid} ({it.kind}) {it.name} — '
                             f'fetch_hidden_context("{iid}")')
        lo, hi = offset + 1, min(offset + limit, len(ids))
        text = (f"MENU OVERFLOW (ranked by this step's query; window "
                f"{lo}..{hi} of {len(ids)}):\n" + "\n".join(lines)
                + (f"\n  (next: fetch_overflow_manifest(offset={hi})"
                   if hi < len(ids) else ""))
        self._log_recall(run_id, OVERFLOW_BLOCK_ID, ok=True,
                         reason=f"overflow page {lo}..{hi}/{len(ids)}")
        self._bump("recalls")
        return RecallResult(ok=True, item_id=OVERFLOW_BLOCK_ID,
                            content=text, tokens=est_tokens(text),
                            reason=f"{len(page)} of {len(ids)} overflow ids")

    def search_visible(self, run_id: str, query: str, k: int = 10,
                       policy: DeveloperPolicy | None = None,
                       catalog: Catalog | None = None) -> dict[str, Any]:
        """Demand-pull menu REBUILD: re-rank the run's ENTIRE
        entity-scoped visible set against the CALLER's query (not the
        step's frozen query). The search-engine answer to "the menu was
        built with the wrong query": reformulate and rank again —
        an item that can never match the step query (synonym drift,
        cross-domain naming) is still findable the moment the agent
        phrases the need. Read-only: nothing is injected into the
        window; the agent fetches what it wants by id. Deterministic:
        same (query, catalog, policy) -> same ranking. Lexical family
        (the same scoring the prefilter uses); embeddings rank
        per-item when the item carries a vector (query embeddings are
        not available for arbitrary caller queries)."""
        pol = policy if policy is not None else self.policy
        cat = catalog if catalog is not None else self.catalog
        cat, pol, _hidden = self._scoped_for_entity(
            cat, pol, self._run_entity(run_id))
        items = self._items_map(cat, pol)
        run = self.runs.get(run_id)
        phase = run.phase if run is not None else None
        visible = {i for i in pol.visible_ids(set(items), phase)
                   if i in items}
        q = (query or "").strip()
        kk = max(1, min(int(k), SEARCH_VISIBLE_MAX_K))
        ranked = sorted(
            visible,
            key=lambda iid: (-relevance(q, None, items[iid]), iid))
        results = [{"id": iid, "kind": items[iid].kind,
                    "name": items[iid].name} for iid in ranked[:kk]]
        with self._lock:
            self.stats["searches"] += 1
        self._log_recall(run_id, "search_visible", ok=True,
                         reason=f"q={q[:60]!r} -> {len(results)}/{len(visible)}")
        return {"results": results, "total": len(visible), "query": q}

    # ------------------------------------------------------------------
    def _items_map(self, catalog: Catalog | None = None,
                   policy: DeveloperPolicy | None = None) -> dict[str, Any]:
        """catalog items (override or engine-level) + memory blocks of the
        GIVEN policy, keyed by catalog id. Built fresh per call — the wipe
        principle applies to engine state too."""
        cat = catalog if catalog is not None else self.catalog
        pol = policy if policy is not None else self.policy
        m: dict[str, Any] = {it.id: it for it in cat.all()}
        from compiler.policy import blocks_to_items
        for b in pol.memory_blocks:
            for it in blocks_to_items([b]):
                m[it.id] = it
        return m

    def _log_recall(self, run_id: str, item_id: str, ok: bool,
                    reason: str) -> None:
        with self._lock:
            self.recall_log.append({"run_id": run_id, "item_id": item_id,
                                    "ok": ok, "reason": reason,
                                    "ts": time.time()})
            # BOUNDED OPS LOG (audit sweep 2026-11-18): long-running
            # deployments used to grow this list without limit. Oldest
            # entries are dropped and COUNTED. This is a diagnostics log,
            # never agent memory — the zero-loss guarantee concerns
            # context bytes, which are untouched.
            if len(self.recall_log) > RECALL_LOG_MAX:
                drop_n = len(self.recall_log) - RECALL_LOG_MAX
                del self.recall_log[:drop_n]
                self.stats["recall_log_overflow"] += drop_n

    def _bump(self, key: str) -> None:
        with self._lock:
            self.stats[key] += 1

    def render(self, run_id: str) -> str:
        """Convenience: render the current agent prompt for a run."""
        from .context import render_agent_prompt
        ctx = self.context_for(run_id)
        if ctx is None:
            raise KeyError(f"no context for run {run_id!r} yet")
        return render_agent_prompt(ctx)
