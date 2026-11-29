"""OpenAI Agents SDK -> canonical mapping (the SDK's own trace format).

The OpenAI Agents SDK is multi-agent first (handoffs, agents-as-tools,
parallel agent runs) and ships its OWN tracing model — NOT W3C OTel spans
(verified against the SDK's tracing documentation):

  - Trace:  trace_id with format trace_<32_alphanumeric>; an optional
            group_id links the traces of one conversation
  - Spans:  parent_id chains spans inside a trace; span types include
            agent, generation, function (tool), guardrail, handoff
            (from_agent -> to_agent), turn, task, custom
  - Exports flow through the SDK's TracingProcessor interface

This module provides:
  - map_openai_agents_span(): PURE dict-level mapping to CanonicalEvent
  - agents_sdk_trace_id_to_w3c(): deterministic fold of the SDK's
    trace_<32_alphanumeric> id into a W3C 32-hex shape (the raw id is
    preserved in attributes — nothing is lost)
  - JITAgentsSdkProcessor(): a duck-typed TracingProcessor that adapts the
    SDK's span objects to the pure mapping and forwards to the JIT sink.
    It NEVER imports the `agents` package (architecture purity, enforced
    by tests/unit.py) — the host side installs it:

        from agents import add_trace_processor
        # tracking + handoffs only (host drives steps):
        add_trace_processor(JITAgentsSdkProcessor(sink))
        # OR: let the span stream drive the engine's per-step cycle:
        add_trace_processor(JITAgentsSdkProcessor(
            sink, emit_step_boundaries=True))   # sink -> engine.ingest_event

Multi-agent semantics:
  - workflow_id = group_id when present (links traces of one conversation),
    else the SDK trace id — every agent of one workflow shares it
  - run_id resolution (documented order):
      1. explicit run_id argument (the processor passes the enclosing
         agent-run span id, so each agent invocation = one engine run)
      2. handoff spans -> to_agent (the handoff drives the RECEIVING
         agent's next step)
      3. the agent's own name (stable single-agent identity)
      4. the workflow trace id (last resort)
  - operation = invoke_agent: the SDK's handoffs are LLM-driven tool calls,
    so the LLM drives control flow (GenAI semconv distinction)

SPAN-DRIVEN STEPS (2026-11-16): SDK spans carry no step numbers and an
"agent" span wraps the agent's whole invocation — but the trace stream
still has a natural step cadence: every generation/response span is one
LLM turn of the agent loop, and that turn is exactly where a JIT step
must compile. With emit_step_boundaries=True the processor derives the
boundaries from that cadence:

  - on each generation/response span START (the enclosing agent run
    resolved via the parent chain) it emits a STEP_BOUNDARY canonical
    event BEFORE the LLM call runs — step_number stays None (canonical
    invariant 2: numbers are never invented here; the engine assigns
    the authoritative logical counter) and provenance rides attributes
    (agents_sdk.step_source="derived_llm_turn", agents_sdk.derived_step,
    agents_sdk.boundary_span_id). The derived event gets its own span id
    ("<gen span id>-sb") because storage keys events by (run_id,
    span_id) with ON CONFLICT DO NOTHING.
  - handoff payloads are BRIDGED into the receiving agent's span-run:
    pending until that agent's span starts (real SDK order: the handoff
    child span ends before the receiving agent's span begins), or
    immediate when a live run for that agent name already exists. The
    bridge is a synthetic AGENT_HANDOFF event targeting the span-run,
    so the payload lands as the receiving run's next-step
    last_action_outcome (engine outcome contract) and error handoffs
    arm the cold path — identical semantics to the coordinator's
    record_handoff, driven by the span stream.
  - a span that carries an error marker (data.error / span.error, the
    SDK's SpanError shape) maps to status=error, so a failed LLM turn
    forces the NEXT derived boundary onto the cold path (error pivot
    from telemetry, not host wiring).

Wire the sink to engine.ingest_event and the SPAN STREAM drives the
per-step cycle — no coordinator begin_agent_step wiring. Default
remains OFF: hosts that drive steps themselves (the
MultiAgentCoordinator path, validation/multiagent_scenarios.py) keep
the exact old behavior (tracking + handoffs, zero boundaries).

REQUEST ANCHOR on the span-driven path: SDK spans carry no user-message
attribute the mapping can lift (jit.user_message is the canonical-SDK
key), so run.user_message stays "" unless the host wires it — either
one engine.set_run_intent(run_id, request) before the run, or a custom
span carrying jit.user_message. Without it the prefilter query (see
compiler/catalog.py QUERY CONTRACT) degrades to last_action_outcome
alone: the menu still shifts turn to turn, but it loses the request
anchor. The outcome half needs no wiring — every span's output payload
feeds run.last_outcome automatically.
"""
from __future__ import annotations

import hashlib
import threading
import time
from typing import Any, Callable

from ..canonical import (CanonicalEvent, EventKind, Framework, Operation,
                         Status, content_ref)

_SDK_TRACE_PREFIX = "trace_"
_W3C_HEX = set("0123456789abcdef")

# SDK span types (tracing docs) -> canonical event kind
_SDK_SPAN_KINDS: dict[str, EventKind] = {
    "agent": EventKind.REASONING,
    "generation": EventKind.LLM_CALL,
    "response": EventKind.LLM_CALL,
    "function": EventKind.TOOL_CALL,
    "tool": EventKind.TOOL_CALL,
    "handoff": EventKind.AGENT_HANDOFF,
    "guardrail": EventKind.REASONING,
    "transcription": EventKind.REASONING,
    "speech": EventKind.REASONING,
    "speech_group": EventKind.REASONING,
    "task": EventKind.REASONING,
    "turn": EventKind.REASONING,
    "custom": EventKind.REASONING,
}

Sink = Callable[[CanonicalEvent, dict[str, str]], None]


def agents_sdk_trace_id_to_w3c(trace_id: str) -> str:
    """Deterministic trace_<32_alphanumeric> -> W3C 32-hex fold.

    The SDK's ids are alphanumeric with a trace_ prefix — not the 32-hex
    W3C shape backends expect. sha256-folded (stable, collision-safe at
    this scale); the RAW id always travels in attributes so the mapping is
    lossless in information, deterministic in shape.
    """
    raw = (trace_id or "").strip()
    if len(raw) == 32 and set(raw.lower()) <= _W3C_HEX:
        return raw.lower()
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:32]


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def map_openai_agents_span(*, span_type: str, trace_id: str, span_id: str,
                           parent_span_id: str = "", name: str = "",
                           agent_name: str = "", from_agent: str = "",
                           to_agent: str = "", group_id: str = "",
                           run_id: str = "",
                           attrs: dict[str, Any] | None = None,
                           ) -> tuple[CanonicalEvent, dict[str, str]] | None:
    """Pure mapping of one OpenAI Agents SDK span to a CanonicalEvent.

    Unknown span types map to REASONING (the SDK allows custom span types);
    a completely empty span_type with no name maps to None (not ours).
    """
    if not span_type and not name:
        return None
    a = attrs or {}
    kind = _SDK_SPAN_KINDS.get(span_type, EventKind.REASONING)
    w3c_trace = agents_sdk_trace_id_to_w3c(trace_id)
    workflow_id = str(group_id or trace_id)

    if kind is EventKind.AGENT_HANDOFF:
        # the handoff drives the RECEIVING agent's run: identity and
        # default run resolution point at to_agent
        agent_id = str(to_agent or from_agent or agent_name)
    else:
        agent_id = str(agent_name or from_agent or to_agent)

    if not run_id:
        if kind is EventKind.AGENT_HANDOFF:
            run_id = str(to_agent or from_agent or trace_id)
        elif agent_name:
            run_id = str(agent_name)
        else:
            run_id = str(name or trace_id)

    resolved_name = str(name or a.get("name") or span_type)
    payloads: dict[str, str] = {}
    for src, key in (("input", "input"), ("output", "output"),
                     ("prompt", "input"), ("completion", "output")):
        v = a.get(src)
        if isinstance(v, str) and v and key not in payloads:
            payloads[key] = v

    ev = CanonicalEvent(
        trace_id=w3c_trace, span_id=span_id, parent_span_id=parent_span_id,
        run_id=run_id, workflow_id=workflow_id,
        agent_id=agent_id,
        agent_name=agent_name or agent_id,
        framework=Framework.OPENAI_AGENTS,
        operation=Operation.INVOKE_AGENT, kind=kind, name=resolved_name,
        status=Status.ERROR if str(a.get("status", "")).lower() == "error"
        else Status.OK,
        input_ref=content_ref(payloads["input"]) if "input" in payloads else "",
        output_ref=content_ref(payloads["output"]) if "output" in payloads
        else "",
        tokens_in=_int_or_none(a.get("gen_ai.usage.input_tokens")),
        tokens_out=_int_or_none(a.get("gen_ai.usage.output_tokens")),
        latency_ms=None if a.get("latency_ms") is None
        else float(a["latency_ms"]),
        ts=time.time(),
        attributes={
            "agents_sdk.span_type": span_type,
            "agents_sdk.trace_id": trace_id,
            **({"agents_sdk.group_id": group_id} if group_id else {}),
            **({"agents_sdk.from_agent": from_agent} if from_agent else {}),
            **({"agents_sdk.to_agent": to_agent} if to_agent else {}),
            **{k: v for k, v in a.items()
               if isinstance(v, (str, int, float, bool))
               and k not in ("input", "output")},
        },
    )
    return ev, payloads


class JITAgentsSdkProcessor:
    """Duck-typed agents.tracing.TracingProcessor (no SDK import).

    Resolves the owning agent per span: an "agent" span records its span_id;
    child spans (generation / function / handoff) inherit the agent of their
    parent chain, so a multi-agent trace never merges agents into one run.
    Each agent-run span becomes its own engine run (run_id = that span's id)
    so a re-invoked agent (writer -> editor -> writer) gets fresh per-run
    state, matching the SDK's per-invocation agent runs.

    emit_step_boundaries=False (default): tracking + handoffs only — the
    host drives steps (MultiAgentCoordinator or its own loop), the exact
    historical contract. emit_step_boundaries=True: the span stream ALSO
    drives the engine's per-step cycle — derived STEP_BOUNDARY at every
    LLM-turn start, handoffs bridged into the receiving agent's span-run
    (see the module docstring for the full semantics). Per-run ordering is
    safe: the SDK calls processors synchronously on the thread that owns
    the span, so one agent run's spans arrive in lifecycle order, and all
    shared state here is mutated under the lock.
    """

    _LLM_TURN_SPANS = ("generation", "response")   # one LLM turn each

    def __init__(self, sink: Sink, emit_step_boundaries: bool = False):
        self.sink = sink
        self.emit_step_boundaries = bool(emit_step_boundaries)
        self._lock = threading.Lock()
        self._agent_run_of_span: dict[str, str] = {}   # span_id -> run_id
        self._agent_name_of_run: dict[str, str] = {}   # run_id -> agent name
        # span-driven state (all under the lock)
        self._llm_turn_of_run: dict[str, int] = {}     # run_id -> turn count
        self._pending_handoffs: dict[str, tuple] = {}  # agent name -> bridge
        self.stats = {"spans_seen": 0, "spans_mapped": 0, "spans_skipped": 0,
                      "step_boundaries": 0, "handoff_bridges": 0}

    # ---- TracingProcessor duck type ------------------------------------
    def on_trace_start(self, trace) -> None:  # pragma: no cover
        return None

    def on_trace_end(self, trace) -> None:
        return None

    def on_span_start(self, span) -> None:
        try:
            data = span.data
        except AttributeError:
            return
        span_type = str(getattr(data, "type", "") or "")
        parent_id = str(getattr(span, "parent_id", "") or "")
        span_id = str(getattr(span, "span_id", "") or "")
        bridge = None      # (target_run, from_agent, to_agent, payload,
                           #  is_error, trace_w3c, workflow_id)
        boundary = None    # (run, agent_name, gen_span_id, trace_id,
                           #  group_id, turn)
        with self._lock:
            if span_type == "agent":
                agent_name = str(getattr(data, "name", "")
                                 or getattr(data, "agent_name", "")
                                 or "agent")
                self._agent_run_of_span[span_id] = span_id
                self._agent_name_of_run[span_id] = agent_name
                if self.emit_step_boundaries:
                    # real SDK order: the handoff child span already ended
                    # while no receiving run was live -> pending; deliver it
                    # into this fresh run BEFORE its first LLM turn
                    pend = self._pending_handoffs.pop(agent_name, None)
                    if pend is not None:
                        bridge = (span_id,) + pend
            elif parent_id and parent_id in self._agent_run_of_span:
                self._agent_run_of_span[span_id] = \
                    self._agent_run_of_span[parent_id]
            if (self.emit_step_boundaries
                    and span_type in self._LLM_TURN_SPANS):
                # LLM turn starting = derived step boundary: the JIT moment
                # (compile the step BEFORE the model call, not after)
                run = self._agent_run_of_span.get(span_id, "")
                if run:
                    self._llm_turn_of_run[run] = \
                        self._llm_turn_of_run.get(run, 0) + 1
                    boundary = (run,
                                self._agent_name_of_run.get(run, ""),
                                span_id,
                                str(getattr(span, "trace_id", "") or ""),
                                str(getattr(span, "group_id", "") or ""),
                                self._llm_turn_of_run[run])
        if bridge is not None:
            self._emit_handoff_bridge(*bridge)
        if boundary is not None:
            self._emit_step_boundary(*boundary)

    def on_span_end(self, span) -> None:
        self.stats["spans_seen"] += 1
        try:
            data = span.data
        except AttributeError:
            self.stats["spans_skipped"] += 1
            return
        span_type = str(getattr(data, "type", "") or "")
        if not span_type:
            self.stats["spans_skipped"] += 1
            return
        span_id = str(getattr(span, "span_id", "") or "")
        with self._lock:
            run = self._agent_run_of_span.pop(span_id, "")
            agent_name = self._agent_name_of_run.get(run, "")
            if span_type == "agent" and run:
                self._agent_name_of_run.pop(run, None)
        attrs: dict[str, Any] = {}
        for key in ("name", "handoff_target_name", "tool_name", "model",
                    "from_agent", "to_agent"):
            v = getattr(data, key, None)
            if isinstance(v, (str, int, float, bool)):
                attrs[f"agents_sdk.{key}"] = v
        payload_in = getattr(data, "input", None)
        payload_out = getattr(data, "output", None)
        if isinstance(payload_in, str):
            attrs["input"] = payload_in
        if isinstance(payload_out, str):
            attrs["output"] = payload_out
        # SDK error marker (SpanError rides .error on the span data or the
        # span itself) -> canonical status=error: a failed LLM turn or a
        # failed handoff must drive the engine's cold path from telemetry
        if (getattr(data, "error", None) is not None
                or getattr(span, "error", None) is not None):
            attrs["status"] = "error"
        if span_type == "handoff":
            # the handoff's input IS the context handed to the receiving
            # agent — carry it through the engine's outcome contract so the
            # receiving run's next step sees it (same contract the
            # coordinator's record_handoff uses)
            fa = str(getattr(data, "from_agent", "") or "")
            if "input" in attrs and "output" not in attrs:
                attrs["output"] = (f"[handoff from {fa}] {attrs['input']}"
                                    if fa else attrs["input"])
        ti = getattr(data, "input_tokens", None)
        to = getattr(data, "output_tokens", None)
        if ti is not None:
            attrs["gen_ai.usage.input_tokens"] = ti
        if to is not None:
            attrs["gen_ai.usage.output_tokens"] = to

        mapped = map_openai_agents_span(
            span_type=span_type,
            trace_id=str(getattr(span, "trace_id", "") or ""),
            span_id=span_id,
            parent_span_id=str(getattr(span, "parent_id", "") or ""),
            name=str(getattr(data, "name", "") or ""),
            agent_name=agent_name or "",
            from_agent=str(getattr(data, "from_agent", "") or ""),
            to_agent=str(getattr(data, "to_agent", "") or "")
            or str(getattr(data, "handoff_target_name", "") or ""),
            group_id=str(getattr(span, "group_id", "") or ""),
            # handoff spans resolve their OWN run (the receiving agent) —
            # never the parent chain's run
            run_id="" if span_type == "handoff" else run,
            attrs=attrs,
        )
        if mapped is None:
            self.stats["spans_skipped"] += 1
            return
        self.stats["spans_mapped"] += 1
        self.sink(*mapped)
        if span_type == "handoff" and self.emit_step_boundaries:
            self._bridge_or_defer_handoff(mapped[0], attrs)

    # ---- span-driven step emission (emit_step_boundaries=True) --------
    def _emit_step_boundary(self, run: str, agent_name: str,
                            gen_span_id: str, trace_id: str,
                            group_id: str, turn: int) -> None:
        """Derived STEP_BOUNDARY for one LLM turn. step_number stays None
        (canonical invariant 2 — the engine assigns the logical number);
        provenance rides attributes. Own span id ("-sb" suffix) because
        storage keys events by (run_id, span_id) with ON CONFLICT DO
        NOTHING — sharing the generation span's id would drop its
        LLM_CALL event on insert."""
        ev = CanonicalEvent(
            trace_id=agents_sdk_trace_id_to_w3c(trace_id),
            span_id=f"{gen_span_id}-sb", parent_span_id=gen_span_id,
            run_id=run, workflow_id=str(group_id or trace_id),
            agent_id=agent_name or run, agent_name=agent_name or run,
            framework=Framework.OPENAI_AGENTS,
            operation=Operation.INVOKE_AGENT,
            kind=EventKind.STEP_BOUNDARY, name=f"llm_turn:{gen_span_id}",
            attributes={
                "agents_sdk.span_type": "generation",
                "agents_sdk.step_source": "derived_llm_turn",
                "agents_sdk.derived_step": turn,
                "agents_sdk.boundary_span_id": gen_span_id,
                "agents_sdk.trace_id": trace_id,
                **({"agents_sdk.group_id": group_id} if group_id else {}),
            },
        )
        self.stats["step_boundaries"] += 1
        self.sink(ev, {})

    def _bridge_or_defer_handoff(self, handoff_ev: CanonicalEvent,
                                 attrs: dict[str, Any]) -> None:
        """Route one ended handoff span's payload into the receiving
        agent's SPAN-run: immediately when a live run for that agent name
        exists, else pending until that agent's span starts."""
        to_agent = handoff_ev.agent_id
        payload = str(attrs.get("output") or attrs.get("input") or "")
        from_agent = str(attrs.get("agents_sdk.from_agent", "")
                         or handoff_ev.attributes.get("agents_sdk.from_agent",
                                                      ""))
        is_error = handoff_ev.status is Status.ERROR
        with self._lock:
            live = next((r for r, n in self._agent_name_of_run.items()
                         if n == to_agent), "")
            if not live:
                self._pending_handoffs[to_agent] = (
                    from_agent, to_agent, payload, is_error,
                    handoff_ev.trace_id, handoff_ev.workflow_id)
        if live:
            self._emit_handoff_bridge(
                live, from_agent, to_agent, payload, is_error,
                handoff_ev.trace_id, handoff_ev.workflow_id)

    def _emit_handoff_bridge(self, target_run: str, from_agent: str,
                             to_agent: str, payload: str, is_error: bool,
                             trace_w3c: str, workflow_id: str) -> None:
        """Synthetic AGENT_HANDOFF into the receiving agent's span-run:
        the payload becomes that run's next-step last_action_outcome and an
        error status arms the cold path — the coordinator's record_handoff
        contract, driven by the span stream."""
        ev = CanonicalEvent(
            trace_id=trace_w3c,
            span_id=f"bridge-{target_run[:12]}-{self.stats['handoff_bridges']}",
            run_id=target_run, workflow_id=workflow_id,
            agent_id=to_agent, agent_name=to_agent,
            framework=Framework.OPENAI_AGENTS,
            operation=Operation.INVOKE_AGENT,
            kind=EventKind.AGENT_HANDOFF,
            name=f"handoff:{from_agent}->{to_agent}",
            status=Status.ERROR if is_error else Status.OK,
            output_ref=content_ref(payload) if payload else "",
            attributes={"agents_sdk.span_type": "handoff",
                        "agents_sdk.bridge": True,
                        "agents_sdk.from_agent": from_agent,
                        "agents_sdk.to_agent": to_agent},
        )
        self.stats["handoff_bridges"] += 1
        self.sink(ev, {"output": payload})

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> bool:
        return True
