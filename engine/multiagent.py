"""Multi-agent coordination — Agents AND multi-agent workflows on one engine.

One JitEngine instance serves the whole workflow. The unit of engine state
is the per-agent run: run_id = "<workflow_id>::<agent_id>". Everything the
single-agent cycle already guarantees (wipe, per-run preload window with
guards, policy enforcement, recall) applies PER AGENT unchanged:

  - isolation: agent A's context / preload window / outcomes never leak
    into agent B (separate run_ids -> separate RunState, separate preload
    entries) — enforced by construction, verified by the conformance suite
  - handoffs: record_handoff() ingests an AGENT_HANDOFF canonical event
    into the RECEIVING agent's run; the engine stores the payload as that
    run's last_action_outcome, so the receiving agent's next compiled step
    carries it. The FROZEN 8B selector prompt contract is untouched — it
    already consumes last_action_outcome. The engine truncates outcome
    text at 240 chars (runtime OUTCOME_MAX); the FULL payload stays in the
    HandoffRecord for storage/audit.
  - error handoffs: record_handoff(is_error=True) arms the receiving
    agent's error guard — its next step takes the COLD path (prediction
    invalidated), exactly like a single-agent error pivot.
  - shared memory blocks (Letta-style): blocks attached to the workflow
    are injected BY REFERENCE into every agent's effective policy at each
    step. Because the compiler WIPES and re-reads block content every
    step, an update via update_shared_block() is visible to every agent's
    NEXT compile — "when one agent updates the block, all others see the
    change" (Letta shared-block semantics, no new moving parts). frozen
    blocks refuse updates.
  - peer awareness: an auto-maintained "workflow_peers" memory block (one
    line per peer: role + last outcome digest) rides in every agent's
    context unless a spec opts out (include_peers=False). Growth is
    bounded like any catalog item, never unbounded: each line's outcome
    digest is capped at 80 chars, and once the whole block exceeds one
    page (page_tokens) the standard lost-in-the-middle guard delivers it
    as ledger + first page — the remaining peer lines stay exactly
    fetchable via coordinator.fetch_pages (the per-agent effective view,
    where the synthesized block actually lives).
  - fan-out: run_parallel() steps multiple agents concurrently. JitEngine
    is thread-safe (per-run state under a lock) and run scoping prevents
    preload cross-contamination between concurrent agents by construction.

Step flow (identical to a framework-driven single-agent run):
    begin_agent_step -> set_run_intent -> synthetic STEP_BOUNDARY canonical
    event -> engine.ingest_event -> the full 8-stage cycle. Nothing
    bypasses the engine; the coordinator is a stateless-ish composer.
"""
from __future__ import annotations

import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from compiler import (Catalog, CatalogItem, DeveloperPolicy, MemoryBlock)
from engine.runtime import (HANDOFF_ITEM_KEEP, OUTCOME_MAX, JitEngine,
                            StepResult)
from otel.canonical import (CanonicalEvent, EventKind, Framework, Operation,
                            Status, content_ref)

PEER_BLOCK_NAME = "workflow_peers"
PEER_OUTCOME_MAX = 80

# DURABLE HANDOFF NOTES (defect #8, 2026-11-18): the engine's outcome
# contract caps last_action_outcome at 240 chars, so a long handoff note
# reached the receiving agent as ~215 usable chars and the FULL payload
# was audit-only (unfetchable). Now every handoff payload is ALSO
# registered as a catalog item — id handoff:<seq>, byte-exact content —
# in the RECEIVING agent's effective catalog, and the truncated outcome
# ends with an explicit pointer ('full note: fetch_hidden_context(...)')
# when truncation happened. Anthropic memory-tool pattern: write the
# full note to the store, carry a pointer, re-read on demand. Bounded:
# the newest HANDOFF_ITEM_KEEP notes per agent stay menu-visible and
# fetchable; older ones remain in wf.handoffs for audit.
HANDOFF_ITEM_KIND = "handoff"


@dataclass
class AgentSpec:
    """One agent inside a workflow.

    catalog:        None -> use the workflow's base catalog
    always_keep / never_include: PER-AGENT additions on top of the base
                    policy (merged; never_include still wins over everything)
    include_peers:  inject the auto workflow_peers block (default True)
    """

    agent_id: str
    name: str
    role: str = ""
    catalog: Catalog | None = None
    always_keep: list[str] = field(default_factory=list)
    never_include: list[str] = field(default_factory=list)
    include_peers: bool = True


@dataclass
class HandoffRecord:
    """Full-fidelity handoff (the engine only forwards a truncated outcome)."""
    workflow_id: str
    from_agent: str
    to_agent: str
    payload: str
    is_error: bool
    ts: float
    trace_id: str = ""
    span_id: str = ""


@dataclass
class WorkflowState:
    workflow_id: str
    task: str
    specs: dict[str, AgentSpec]
    shared_blocks: list[MemoryBlock]
    handoffs: list[HandoffRecord]
    created_ts: float
    # receiving agent -> newest-first list of durable handoff-note
    # catalog items (bounded at HANDOFF_ITEM_KEEP per agent)
    handoff_items: dict[str, list[CatalogItem]] = field(
        default_factory=dict)

    @property
    def agent_ids(self) -> list[str]:
        return sorted(self.specs)


class MultiAgentCoordinator:
    """Compose multi-agent workflows on top of one JitEngine.

    record_sink (optional): callable(HandoffRecord) — the host wires this to
    storage; the coordinator itself stays storage-agnostic.
    """

    def __init__(self, engine: JitEngine, base_catalog: Catalog,
                 base_policy: DeveloperPolicy,
                 record_sink: Callable[[HandoffRecord], None] | None = None):
        self.engine = engine
        self.base_catalog = base_catalog
        self.base_policy = base_policy
        self.record_sink = record_sink
        self.workflows: dict[str, WorkflowState] = {}
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {"workflows": 0, "steps": 0,
                                      "handoffs": 0, "handoff_errors": 0,
                                      "shared_block_updates": 0}

    # ------------------------------------------------------------------
    @staticmethod
    def agent_run_id(workflow_id: str, agent_id: str) -> str:
        """Engine run id for one agent — the isolation boundary."""
        return f"{workflow_id}::{agent_id}"

    def create_workflow(self, workflow_id: str, task: str,
                        specs: list[AgentSpec],
                        shared_blocks: list[MemoryBlock] | None = None,
                        ) -> WorkflowState:
        if not workflow_id:
            raise ValueError("workflow_id is required")
        ids = [s.agent_id for s in specs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate agent_ids in workflow: {ids}")
        base_names = {b.name for b in self.base_policy.memory_blocks}
        shared_names = {b.name for b in (shared_blocks or [])}
        clash = base_names & shared_names
        if clash:
            raise ValueError(
                f"shared block names collide with base policy blocks: "
                f"{sorted(clash)} (blocks share one id namespace 'M:<name>')")
        wf = WorkflowState(
            workflow_id=workflow_id, task=task,
            specs={s.agent_id: s for s in specs},
            shared_blocks=list(shared_blocks or []),
            handoffs=[], created_ts=time.time())
        with self._lock:   # check + insert under ONE lock (no TOCTOU)
            if workflow_id in self.workflows:
                raise ValueError(f"workflow {workflow_id!r} already exists")
            self.workflows[workflow_id] = wf
            self.stats["workflows"] += 1
        return wf

    def workflow(self, workflow_id: str) -> WorkflowState:
        wf = self.workflows.get(workflow_id)
        if wf is None:
            raise KeyError(f"unknown workflow {workflow_id!r}")
        return wf

    # ------------------------------------------------------------------
    # effective per-agent policy (fresh object every step; the base policy
    # is NEVER mutated — no cross-workflow or cross-agent leakage)
    # ------------------------------------------------------------------
    def _peer_block(self, wf: WorkflowState, spec: AgentSpec) -> MemoryBlock:
        """Live one-line-per-peer status note. Bounded per line at
        PEER_OUTCOME_MAX (80 chars); the BLOCK itself rides as one catalog
        item, so a workflow with enough agents crosses page_tokens and the
        engine delivers it paged (ledger + first page; rest fetchable via
        coordinator.fetch_pages) — window cost stays ~one page no matter
        how many agents the workflow has."""
        lines = []
        for aid in wf.agent_ids:
            if aid == spec.agent_id:
                continue
            other = wf.specs[aid]
            run = self.engine.runs.get(self.agent_run_id(wf.workflow_id, aid))
            cur = run.current if run is not None else None
            if cur is not None:
                last = (cur.state.last_action_outcome
                        or f"step {cur.state.step_number} ok")
            else:
                last = "not started"
            lines.append(f"- {aid} ({other.role or other.name}): "
                         f"{last[:PEER_OUTCOME_MAX]}")
        content = (f"Workflow '{wf.workflow_id}' task: {wf.task}\n"
                   "Peer agents:\n"
                   + ("\n".join(lines) if lines else "(no peer agents)"))
        return MemoryBlock(name=PEER_BLOCK_NAME,
                           description="live summary of peer agents in this "
                                       "workflow (auto-updated each step)",
                           content=content, scope="global",
                           update_policy="auto")

    def _effective_catalog(self, wf: WorkflowState,
                           spec: AgentSpec) -> Catalog:
        """The agent's base catalog (its own if set, else the workflow's)
        MERGED with the durable handoff notes addressed to THIS agent —
        the receiving agent's selector can rank the note, and
        fetch_hidden_context can pull its full bytes under the agent's
        effective view. Rebuilt fresh per call; handoff ids are unique
        per workflow (handoff:<seq>) so the merge can never collide."""
        base = spec.catalog or self.base_catalog
        extra = wf.handoff_items.get(spec.agent_id)
        if not extra:
            return base
        return Catalog(base.all() + list(extra))

    def effective_policy(self, wf: WorkflowState, spec: AgentSpec
                         ) -> DeveloperPolicy:
        blocks: list[MemoryBlock] = list(wf.shared_blocks)
        if spec.include_peers:
            blocks.append(self._peer_block(wf, spec))
        return DeveloperPolicy(
            always_keep=list(dict.fromkeys(self.base_policy.always_keep
                                           + spec.always_keep)),
            never_include=list(dict.fromkeys(self.base_policy.never_include
                                             + spec.never_include)),
            phase_policy=dict(self.base_policy.phase_policy),
            memory_blocks=list(self.base_policy.memory_blocks) + blocks,
            prefilter_top_k=self.base_policy.prefilter_top_k,
            max_context_tokens=self.base_policy.max_context_tokens)

    # ------------------------------------------------------------------
    # handoffs
    # ------------------------------------------------------------------
    def record_handoff(self, workflow_id: str, from_agent: str,
                       to_agent: str, payload: str,
                       is_error: bool = False) -> HandoffRecord:
        """Pass control agent -> agent. The receiving agent's run ingests an
        AGENT_HANDOFF event whose payload becomes its next step's
        last_action_outcome; is_error arms its error guard (cold path).

        DURABLE NOTE (2026-11-18): the FULL payload is also registered as
        a handoff:<seq> catalog item in the receiving agent's effective
        catalog (byte-exact, fetchable via fetch_hidden_context), and
        when the 240-char outcome cap truncates the payload, the outcome
        text ends with an explicit pointer to that id — the receiving
        agent can always pull the full note in the same step."""
        wf = self.workflow(workflow_id)
        if to_agent not in wf.specs:
            raise KeyError(f"unknown to_agent {to_agent!r}")
        if from_agent not in wf.specs:
            raise KeyError(f"unknown from_agent {from_agent!r}")
        seq = len(wf.handoffs) + 1
        item_id = f"handoff:{seq}"
        note = CatalogItem(
            id=item_id, kind=HANDOFF_ITEM_KIND,
            name=f"handoff note {seq}: {from_agent} -> {to_agent}",
            description=(f"full handoff payload from {from_agent} "
                         f"(byte-exact, never summarized)"),
            tokens=max(1, len(payload) // 4), content=payload)
        with self._lock:
            notes = wf.handoff_items.setdefault(to_agent, [])
            notes.append(note)
            if len(notes) > HANDOFF_ITEM_KEEP:
                del notes[:len(notes) - HANDOFF_ITEM_KEEP]
        rec = HandoffRecord(
            workflow_id=workflow_id, from_agent=from_agent, to_agent=to_agent,
            payload=payload, is_error=is_error, ts=time.time(),
            trace_id=secrets.token_hex(16), span_id=secrets.token_hex(8))
        with self._lock:
            wf.handoffs.append(rec)
            self.stats["handoffs"] += 1
            if is_error:
                self.stats["handoff_errors"] += 1
        ev = CanonicalEvent(
            trace_id=rec.trace_id, span_id=rec.span_id,
            run_id=self.agent_run_id(workflow_id, to_agent),
            workflow_id=workflow_id, agent_id=to_agent,
            agent_name=wf.specs[to_agent].name,
            framework=Framework.CUSTOM, operation=Operation.INVOKE_AGENT,
            kind=EventKind.AGENT_HANDOFF,
            name=f"handoff:{from_agent}->{to_agent}",
            status=Status.ERROR if is_error else Status.OK,
            output_ref=content_ref(payload), ts=rec.ts,
            attributes={"jit.from_agent": from_agent,
                        "jit.to_agent": to_agent,
                        "jit.handoff_item": item_id})
        # the engine stores the (truncated) payload as the receiving run's
        # last_action_outcome; when truncation bites, an explicit pointer
        # names the durable note so the agent can pull the full bytes.
        # Error status arms the error guard.
        prefix = f"[handoff from {from_agent}] "
        pointer = f'full note: fetch_hidden_context("{item_id}")'
        avail = OUTCOME_MAX - len(prefix) - len(pointer) - 3
        if len(payload) <= avail:
            outcome_text = prefix + payload
        else:
            outcome_text = prefix + payload[:avail].rstrip() + " … " + pointer
        self.engine.ingest_event(ev, {"output": outcome_text})
        if self.record_sink is not None:
            self.record_sink(rec)
        return rec

    # ------------------------------------------------------------------
    # shared blocks (Letta semantics)
    # ------------------------------------------------------------------
    def update_shared_block(self, workflow_id: str, name: str,
                            content: str | None = None,
                            description: str | None = None) -> MemoryBlock:
        """Update a workflow-shared block in place. Every agent's NEXT
        compile reads the new content (the per-step wipe re-reads blocks),
        so the update is immediately visible across the workflow. frozen
        blocks refuse updates."""
        wf = self.workflow(workflow_id)
        for b in wf.shared_blocks:
            if b.name == name:
                if b.update_policy == "frozen":
                    raise PermissionError(
                        f"shared block {name!r} is frozen")
                if content is not None:
                    b.content = content
                if description is not None:
                    b.description = description
                with self._lock:
                    self.stats["shared_block_updates"] += 1
                return b
        raise KeyError(f"no shared block named {name!r} in workflow "
                       f"{workflow_id!r}")

    def shared_block(self, workflow_id: str, name: str) -> MemoryBlock:
        wf = self.workflow(workflow_id)
        for b in wf.shared_blocks:
            if b.name == name:
                return b
        raise KeyError(f"no shared block named {name!r}")

    # ------------------------------------------------------------------
    # the per-step entry (per agent, full engine cycle)
    # ------------------------------------------------------------------
    def begin_agent_step(self, workflow_id: str, agent_id: str,
                         step_number: int, user_message: str | None = None,
                         phase: str | None = None) -> StepResult:
        """Run agent_id's step through the FULL engine cycle. The step rides
        a synthetic STEP_BOUNDARY canonical event (first-party custom SDK
        path — identical mechanics to a framework-driven run).

        user_message resolution: explicit argument > the run's existing
        intent (set by a previous step or handoff flow) > the workflow task.
        """
        wf = self.workflow(workflow_id)
        if agent_id not in wf.specs:
            raise KeyError(f"unknown agent {agent_id!r}")
        spec = wf.specs[agent_id]
        run_id = self.agent_run_id(workflow_id, agent_id)

        run = self.engine.runs.get(run_id)
        if user_message is not None:
            self.engine.set_run_intent(run_id, user_message, phase)
        elif run is None or not run.user_message:
            self.engine.set_run_intent(run_id, wf.task, phase)
        elif phase is not None:
            self.engine.set_run_intent(run_id, run.user_message, phase)

        # the agent's effective view rides the call as thread-safe LOCAL
        # overrides (never engine attribute swaps — concurrent agents can
        # never compile against each other's catalog/policy); the catalog
        # includes this agent's durable handoff notes
        catalog = self._effective_catalog(wf, spec)
        policy = self.effective_policy(wf, spec)
        ev = CanonicalEvent(
            trace_id=secrets.token_hex(16), span_id=secrets.token_hex(8),
            run_id=run_id, workflow_id=workflow_id, agent_id=agent_id,
            agent_name=spec.name, framework=Framework.CUSTOM,
            operation=Operation.INVOKE_AGENT,
            kind=EventKind.STEP_BOUNDARY,
            name=f"{agent_id}:{step_number}", step_number=step_number)
        result = self.engine.ingest_event(ev, {}, catalog=catalog,
                                          policy=policy)
        with self._lock:
            self.stats["steps"] += 1
        return result

    def run_parallel(self, workflow_id: str,
                     steps: dict[str, int],
                     user_messages: dict[str, str] | None = None,
                     phase: str | None = None,
                     result_timeout_s: float | None = None,
                     ) -> dict[str, StepResult]:
        """Fan-out: step several agents concurrently. Engine per-run state
        is lock-protected; run scoping isolates preload windows per agent.

        result_timeout_s: optional cap on WAITING for each agent's result
        (raises TimeoutError for the fan-out collection). Model backends
        own their own per-call timeouts; this is a belt-and-suspenders
        ceiling on the fan-out, not the primary timeout mechanism — a
        worker thread that ignores it may still be draining when the
        executor shuts down."""
        wf = self.workflow(workflow_id)
        msgs = user_messages or {}
        unknown = [a for a in steps if a not in wf.specs]
        if unknown:
            raise KeyError(f"unknown agents: {unknown}")
        results: dict[str, StepResult] = {}
        with ThreadPoolExecutor(max_workers=min(len(steps), 8)) as pool:
            futs = {aid: pool.submit(self.begin_agent_step, workflow_id,
                                     aid, n, msgs.get(aid), phase)
                    for aid, n in steps.items()}
            for aid, fut in futs.items():
                results[aid] = fut.result(timeout=result_timeout_s)
        return results

    # ------------------------------------------------------------------
    def handoffs_to(self, workflow_id: str,
                    agent_id: str) -> list[HandoffRecord]:
        wf = self.workflow(workflow_id)
        return [h for h in wf.handoffs if h.to_agent == agent_id]

    def fetch_hidden_context(self, workflow_id: str, agent_id: str,
                             item_id: str):
        """Recall a hidden item for ONE agent, under that agent's effective
        view (per-agent never_include + shared blocks + agent catalog)."""
        wf = self.workflow(workflow_id)
        if agent_id not in wf.specs:
            raise KeyError(f"unknown agent {agent_id!r}")
        spec = wf.specs[agent_id]
        return self.engine.fetch_hidden_context(
            self.agent_run_id(workflow_id, agent_id), item_id,
            policy=self.effective_policy(wf, spec),
            catalog=self._effective_catalog(wf, spec))

    def fetch_pages(self, workflow_id: str, agent_id: str, item_id: str,
                    page_numbers: list[int]):
        """Page-granular recall for ONE agent, under that agent's effective
        view. Required for SYNTHESIZED blocks (workflow_peers, workflow
        shared blocks): they exist only in the effective policy, so a bare
        engine.fetch_pages(run_id, ...) resolves them against the BASE
        policy and refuses with 'unknown id'. Same contract as the
        engine's fetch_pages: verbatim pages, digest-verified."""
        wf = self.workflow(workflow_id)
        if agent_id not in wf.specs:
            raise KeyError(f"unknown agent {agent_id!r}")
        spec = wf.specs[agent_id]
        return self.engine.fetch_pages(
            self.agent_run_id(workflow_id, agent_id), item_id,
            page_numbers,
            policy=self.effective_policy(wf, spec),
            catalog=self._effective_catalog(wf, spec))

    def fetch_trimmed_manifest(self, workflow_id: str, agent_id: str):
        """The FULL uncapped trimmed-id manifest for ONE agent's current
        step (the demand-pull tail of that agent's TRIM-NOTICE block).
        Trimmed ids are per-run state, so this resolves under the
        agent's own run id."""
        wf = self.workflow(workflow_id)
        if agent_id not in wf.specs:
            raise KeyError(f"unknown agent {agent_id!r}")
        return self.engine.fetch_trimmed_manifest(
            self.agent_run_id(workflow_id, agent_id))

    def fetch_overflow_manifest(self, workflow_id: str, agent_id: str,
                                offset: int = 0, limit: int = 50):
        """The ranked overflow list for ONE agent's current step, under
        that agent's effective catalog (so synthesized items resolve
        with names). See JitEngine.fetch_overflow_manifest."""
        wf = self.workflow(workflow_id)
        if agent_id not in wf.specs:
            raise KeyError(f"unknown agent {agent_id!r}")
        spec = wf.specs[agent_id]
        return self.engine.fetch_overflow_manifest(
            self.agent_run_id(workflow_id, agent_id), offset=offset,
            limit=limit,
            policy=self.effective_policy(wf, spec),
            catalog=self._effective_catalog(wf, spec))

    def search_visible(self, workflow_id: str, agent_id: str, query: str,
                       k: int = 10):
        """Demand-pull re-ranking of ONE agent's entity-scoped visible set
        (its effective catalog + shared blocks). See
        JitEngine.search_visible."""
        wf = self.workflow(workflow_id)
        if agent_id not in wf.specs:
            raise KeyError(f"unknown agent {agent_id!r}")
        spec = wf.specs[agent_id]
        return self.engine.search_visible(
            self.agent_run_id(workflow_id, agent_id), query, k=k,
            policy=self.effective_policy(wf, spec),
            catalog=self._effective_catalog(wf, spec))

    def audit_summary(self, workflow_id: str) -> dict[str, Any]:
        """Deterministic workflow summary for storage / audit surfaces."""
        wf = self.workflow(workflow_id)
        per_agent = {}
        for aid in wf.agent_ids:
            run = self.engine.runs.get(self.agent_run_id(workflow_id, aid))
            cur = run.current if run is not None else None
            per_agent[aid] = {
                "name": wf.specs[aid].name,
                "role": wf.specs[aid].role,
                "steps": (cur.state.step_number if cur is not None else 0),
                "last_outcome": (cur.state.last_action_outcome[:120]
                                 if cur is not None else ""),
            }
        return {
            "workflow_id": workflow_id,
            "task": wf.task,
            "agents": per_agent,
            "handoffs": [{"from": h.from_agent, "to": h.to_agent,
                          "error": h.is_error,
                          "payload_chars": len(h.payload), "ts": h.ts}
                         for h in wf.handoffs],
            "shared_blocks": [{"name": b.name, "chars": len(b.content),
                               "update_policy": b.update_policy}
                              for b in wf.shared_blocks],
        }
