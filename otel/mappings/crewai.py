"""CrewAI -> canonical mapping (OpenLLMetry / Traceloop convention).

CrewAI is instrumented by traceloop-sdk (OpenLLMetry), which emits spans with
names like "crewai.workflow.Crew.kickoff", "crewai.task.Task.execute" and
"llm.completion", carrying traceloop.entity.name / traceloop.entity.type /
workflow.name / task.name attributes and gen_ai.prompt.N.content /
gen_ai.completion.N.role message attributes (OpenLLMetry semantic
conventions, upstreamed into OTel GenAI). Crews are application-driven
control flow -> invoke_workflow per the OTel GenAI agent semconv.
"""
from __future__ import annotations

import time
from typing import Any

from ..canonical import (ATTR_RUN_ID, CanonicalEvent, EventKind, Framework,
                         Operation, Status, content_ref)


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _looks_error(attrs: dict[str, Any]) -> Status:
    et = attrs.get("error.type") or attrs.get("otel.status_code")
    if isinstance(et, str) and et.lower().endswith("error"):
        return Status.ERROR
    return Status.OK


def map_crewai_span(*, span_name: str, attrs: dict[str, Any],
                    trace_id: str, span_id: str,
                    parent_span_id: str = ""):
    """Map an OpenLLMetry/Traceloop CrewAI span to a CanonicalEvent."""
    name_l = span_name.lower()
    is_oi = any(k.startswith("openinference.") for k in attrs)
    is_tl = (any(k.startswith("traceloop.") for k in attrs)
             or any(k.startswith(("workflow.", "task.", "crewai."))
                    for k in attrs)
             or span_name.startswith(("crewai.", "llm.", "openai."))
             or "completion" in name_l)
    if is_oi or not is_tl:
        return None  # not a CrewAI/OpenLLMetry span
    if "task" in name_l:
        kind = EventKind.STEP_BOUNDARY      # a CrewAI task = one agent step
    elif "tool" in name_l or attrs.get("traceloop.entity.type") == "tool":
        kind = EventKind.TOOL_CALL
    elif name_l.startswith("llm.") or "completion" in name_l:
        kind = EventKind.LLM_CALL
    elif "workflow" in name_l or "crew" in name_l:
        kind = EventKind.STEP_BOUNDARY
    else:
        kind = EventKind.REASONING

    tokens_in = _int_or_none(attrs.get("llm.token_count.prompt"))
    tokens_out = _int_or_none(attrs.get("llm.token_count.completion"))
    if tokens_in is None and tokens_out is None:
        tokens_in = _int_or_none(attrs.get("gen_ai.usage.input_tokens"))
        tokens_out = _int_or_none(attrs.get("gen_ai.usage.output_tokens"))

    payloads: dict[str, str] = {}
    prompt = attrs.get("gen_ai.prompt.0.content")
    if isinstance(prompt, str) and prompt:
        payloads["input"] = prompt
    completion = attrs.get("gen_ai.completion.0.content")
    if isinstance(completion, str) and completion:
        payloads["output"] = completion

    run_id = str(attrs.get(ATTR_RUN_ID)
                 or attrs.get("workflow.name") or trace_id or span_id)
    agent_name = str(attrs.get("traceloop.entity.name")
                     or attrs.get("workflow.name") or span_name)

    ev = CanonicalEvent(
        trace_id=trace_id, span_id=span_id, parent_span_id=parent_span_id,
        run_id=run_id, agent_name=agent_name, framework=Framework.CREWAI,
        operation=Operation.INVOKE_WORKFLOW, kind=kind, name=span_name,
        status=_looks_error(attrs),
        input_ref=content_ref(payloads["input"]) if "input" in payloads else "",
        output_ref=content_ref(payloads["output"]) if "output" in payloads else "",
        tokens_in=tokens_in, tokens_out=tokens_out,
        ts=time.time(),
        attributes={"traceloop.entity.name": agent_name},
    )
    return ev, payloads
