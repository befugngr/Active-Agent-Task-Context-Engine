"""Shared helpers for framework span -> CanonicalEvent mappings.

Mappings are PURE functions over (span_name, attrs, ids): they import no
framework SDKs and no storage clients (enforced by tests/unit.py purity test).
They return (CanonicalEvent, payloads) where payloads maps field names to raw
string content; the collector sink is responsible for persisting payloads and
stripping them — events themselves only ever carry refs.
"""
from __future__ import annotations

import time
from typing import Any

from ..canonical import (ATTR_RUN_ID, CanonicalEvent, EventKind, Framework,
                         Operation, Status, content_ref)

# OpenInference span.kind -> (EventKind, is_step_anchor)
_OI_KIND_MAP: dict[str, tuple[EventKind, bool]] = {
    "LLM": (EventKind.LLM_CALL, False),
    "CHAIN": (EventKind.REASONING, False),
    "TOOL": (EventKind.TOOL_CALL, False),
    "RETRIEVER": (EventKind.RETRIEVAL, False),
    "AGENT": (EventKind.REASONING, False),
    "EMBEDDING": (EventKind.REASONING, False),
    "RERANKER": (EventKind.RETRIEVAL, False),
    "GUARDRAIL": (EventKind.REASONING, False),
    "EVALUATOR": (EventKind.REASONING, False),
    "PROMPT": (EventKind.REASONING, False),
    "DECISION": (EventKind.REASONING, False),
}


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _float_or_none(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _status_from_attrs(attrs: dict[str, Any]) -> Status:
    # OpenInference encodes errors in the output value or status attributes;
    # OpenLLMetry sets an error tag. We never guess — only explicit signals.
    for key in ("openinference.status", "error.type"):
        v = attrs.get(key)
        if isinstance(v, str) and v.lower() == "error":
            return Status.ERROR
    v = attrs.get("otel.status_code")
    if isinstance(v, str) and v.upper() in ("ERROR", "STATUS_ERROR"):
        return Status.ERROR
    return Status.OK


def openinference_span_kind(attrs: dict[str, Any]) -> str:
    return str(attrs.get("openinference.span.kind", ""))


def map_openinference_span(
    *, framework: Framework, span_name: str, attrs: dict[str, Any],
    trace_id: str, span_id: str, parent_span_id: str = "",
    default_operation: Operation = Operation.INVOKE_WORKFLOW,
) -> tuple[CanonicalEvent, dict[str, str]] | None:
    """Map an OpenInference-convention span (LangChain/LangGraph/LlamaIndex
    instrumentations) to a CanonicalEvent.

    LangGraph enriches spans with metadata.langgraph_node / metadata.langgraph_step
    (verified: Arize Phoenix + LangGraph emit these on OpenInference spans).
    """
    if not any(k.startswith("openinference.") for k in attrs):
        return None

    oi_kind = openinference_span_kind(attrs)
    kind, _ = _OI_KIND_MAP.get(oi_kind, (EventKind.REASONING, False))

    # LangGraph: node boundary spans carry langgraph metadata.
    node = attrs.get("metadata.langgraph_node")
    step = _int_or_none(attrs.get("metadata.langgraph_step"))
    if node is not None:
        kind = EventKind.STEP_BOUNDARY

    tokens_in = _int_or_none(attrs.get("llm.token_count.prompt"))
    tokens_out = _int_or_none(attrs.get("llm.token_count.completion"))
    if tokens_in is None and tokens_out is None:
        tokens_in = _int_or_none(attrs.get("gen_ai.usage.input_tokens"))
        tokens_out = _int_or_none(attrs.get("gen_ai.usage.output_tokens"))

    input_val = attrs.get("input.value")
    output_val = attrs.get("output.value")
    payloads: dict[str, str] = {}
    if isinstance(input_val, str) and input_val:
        payloads["input"] = input_val
    if isinstance(output_val, str) and output_val:
        payloads["output"] = output_val

    run_id = str(attrs.get(ATTR_RUN_ID)
                 or attrs.get("metadata.run_id") or trace_id or span_id)
    agent_name = str(node or attrs.get("llm.model_name")
                     or attrs.get("openinference.span.kind") or span_name)

    ev = CanonicalEvent(
        trace_id=trace_id, span_id=span_id, parent_span_id=parent_span_id,
        run_id=run_id, agent_name=agent_name, framework=framework,
        operation=default_operation, kind=kind, name=str(node or span_name),
        status=_status_from_attrs(attrs),
        step_number=step,
        input_ref=content_ref(payloads["input"]) if "input" in payloads else "",
        output_ref=content_ref(payloads["output"]) if "output" in payloads else "",
        tokens_in=tokens_in, tokens_out=tokens_out,
        latency_ms=_float_or_none(attrs.get("metadata.latency_ms")),
        ts=time.time(),
        attributes={"openinference.span.kind": oi_kind},
    )
    return ev, payloads
