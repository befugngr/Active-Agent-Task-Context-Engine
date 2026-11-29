"""Custom (first-party) agent tracking SDK.

For agents built on bare Python or any framework without native
instrumentation: emit CanonicalEvents directly through this thin tracker.
If the OpenTelemetry SDK is importable, events are ALSO emitted as real OTel
spans carrying the canonical attribute namespace (agent.*), so custom agents
flow through the exact same collector pipeline as instrumented frameworks.

Usage:
    tracker = TrackedAgent(run_id="run-42", agent_name="billing-bot",
                           sink=my_sink)
    tracker.track_step(step_number=3, name="charge_card",
                       kind=EventKind.TOOL_CALL, status=Status.OK,
                       input_text=..., output_text=...,
                       tokens_in=210, tokens_out=64, latency_ms=88.0)
"""
from __future__ import annotations

import time
from typing import Any, Callable

from ..canonical import (ATTR_AGENT_ID, ATTR_AGENT_NAME, ATTR_EVENT_KIND,
                         ATTR_FRAMEWORK, ATTR_INPUT_REF, ATTR_OUTPUT_REF,
                         ATTR_RUN_ID, ATTR_SEQ, ATTR_STEP_NUMBER,
                         ATTR_WORKFLOW_ID, CanonicalEvent, EventKind,
                         Framework, Operation, Status, content_ref)

Sink = Callable[[CanonicalEvent, dict[str, str]], None]


def canonical_otel_attributes(ev: CanonicalEvent) -> dict[str, Any]:
    """Canonical event -> flat OTel span attribute dict (agent.* namespace).
    Round-trips through the collector's "canonical" convention detector."""
    attrs: dict[str, Any] = {
        ATTR_RUN_ID: ev.run_id,
        ATTR_AGENT_NAME: ev.agent_name,
        ATTR_FRAMEWORK: ev.framework.value,
        ATTR_EVENT_KIND: ev.kind.value,
        "gen_ai.agent.name": ev.agent_name,
        "gen_ai.operation.name": ev.operation.value,
        "gen_ai.conversation.id": ev.run_id,
    }
    if ev.workflow_id:
        attrs[ATTR_WORKFLOW_ID] = ev.workflow_id
    if ev.agent_id:
        attrs[ATTR_AGENT_ID] = ev.agent_id
    if ev.step_number is not None:
        attrs[ATTR_STEP_NUMBER] = ev.step_number
    if ev.seq is not None:
        attrs[ATTR_SEQ] = ev.seq
    if ev.input_ref:
        attrs[ATTR_INPUT_REF] = ev.input_ref
    if ev.output_ref:
        attrs[ATTR_OUTPUT_REF] = ev.output_ref
    if ev.tokens_in is not None:
        attrs["gen_ai.usage.input_tokens"] = ev.tokens_in
    if ev.tokens_out is not None:
        attrs["gen_ai.usage.output_tokens"] = ev.tokens_out
    return attrs


def map_canonical_attrs(*, span_name: str, attrs: dict[str, Any],
                        trace_id: str, span_id: str,
                        parent_span_id: str = ""):
    """Map an OTel span carrying our canonical agent.* attributes back into a
    CanonicalEvent (used by the collector when it sees the canonical
    convention on the wire)."""
    if ATTR_RUN_ID not in attrs or ATTR_EVENT_KIND not in attrs:
        return None
    kind = EventKind(str(attrs[ATTR_EVENT_KIND]))
    payload_input = attrs.get("agent.payload.input")
    payload_output = attrs.get("agent.payload.output")
    payloads: dict[str, str] = {}
    if isinstance(payload_input, str) and payload_input:
        payloads["input"] = payload_input
    if isinstance(payload_output, str) and payload_output:
        payloads["output"] = payload_output

    def _int(k: str) -> int | None:
        try:
            return int(attrs[k]) if k in attrs else None
        except (TypeError, ValueError):
            return None

    ev = CanonicalEvent(
        trace_id=trace_id, span_id=span_id, parent_span_id=parent_span_id,
        run_id=str(attrs[ATTR_RUN_ID]),
        workflow_id=str(attrs.get(ATTR_WORKFLOW_ID, "") or ""),
        agent_id=str(attrs.get(ATTR_AGENT_ID, "") or ""),
        agent_name=str(attrs.get(ATTR_AGENT_NAME, "")),
        framework=Framework(str(attrs.get(ATTR_FRAMEWORK, "custom"))),
        operation=Operation(str(attrs.get("gen_ai.operation.name",
                                          "invoke_agent"))),
        kind=kind, name=span_name,
        status=Status(str(attrs.get("agent.status", "ok"))),
        step_number=_int(ATTR_STEP_NUMBER), seq=_int(ATTR_SEQ),
        input_ref=str(attrs.get(ATTR_INPUT_REF, "")),
        output_ref=str(attrs.get(ATTR_OUTPUT_REF, "")),
        tokens_in=_int("gen_ai.usage.input_tokens"),
        tokens_out=_int("gen_ai.usage.output_tokens"),
        ts=time.time(),
        attributes={k: v for k, v in attrs.items()
                    if isinstance(v, (str, int, float, bool))},
    )
    return ev, payloads


class TrackedAgent:
    """Emit canonical events (and optionally real OTel spans) for a custom
    agent run. Thread-hostile by design: one tracker per agent run.

    workflow_id / agent_id make the tracker usable for ONE agent inside a
    multi-agent workflow (the coordinator's namespaced run_id still applies
    upstream); single-agent runs leave them empty.
    """

    def __init__(self, run_id: str, agent_name: str, sink: Sink | None = None,
                 emit_otel: bool = True, workflow_id: str = "",
                 agent_id: str = ""):
        self.run_id = run_id
        self.agent_name = agent_name
        self.workflow_id = workflow_id
        self.agent_id = agent_id or agent_name
        self.sink = sink
        self._seq = 0
        self._otel_span = None
        self.emit_otel = emit_otel

    def track_step(self, *, step_number: int | None = None, name: str,
                   kind: EventKind = EventKind.STEP_BOUNDARY,
                   status: Status = Status.OK, error_type: str = "",
                   input_text: str = "", output_text: str = "",
                   tokens_in: int | None = None,
                   tokens_out: int | None = None,
                   latency_ms: float | None = None,
                   extra_attrs: dict[str, Any] | None = None) -> CanonicalEvent:
        payloads: dict[str, str] = {}
        if input_text:
            payloads["input"] = input_text
        if output_text:
            payloads["output"] = output_text
        self._seq += 1
        ev = CanonicalEvent(
            run_id=self.run_id, workflow_id=self.workflow_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            framework=Framework.CUSTOM, operation=Operation.INVOKE_AGENT,
            kind=kind, name=name, status=status, error_type=error_type,
            step_number=step_number, seq=self._seq,
            input_ref=content_ref(input_text) if input_text else "",
            output_ref=content_ref(output_text) if output_text else "",
            tokens_in=tokens_in, tokens_out=tokens_out,
            latency_ms=latency_ms, ts=time.time(),
            attributes=dict(extra_attrs or {}),
        )
        if self.emit_otel:
            self._emit_otel_span(ev, payloads)
        if self.sink is not None:
            self.sink(ev, payloads)
        return ev

    # ---- optional real OTel emission ---------------------------------
    def _emit_otel_span(self, ev: CanonicalEvent, payloads: dict[str, str]):
        try:
            from opentelemetry import trace as _trace
        except ImportError:
            return  # OTel SDK not installed -> canonical events still flow
        tracer = _trace.get_tracer("jit.otel.custom")
        attrs = canonical_otel_attributes(ev)
        attrs["agent.status"] = ev.status.value
        if "input" in payloads:
            attrs["agent.payload.input"] = payloads["input"]
        if "output" in payloads:
            attrs["agent.payload.output"] = payloads["output"]
        for k, v in (ev.attributes or {}).items():
            if isinstance(v, (str, int, float, bool)):
                attrs[k] = v
        span_name = f"{ev.operation.value} {ev.name}".strip()
        with tracer.start_as_current_span(span_name) as span:
            for k, v in attrs.items():
                span.set_attribute(k, v)
            if ev.status is Status.ERROR:
                span.set_status(_trace.Status(_trace.StatusCode.ERROR,
                                              ev.error_type or "error"))
