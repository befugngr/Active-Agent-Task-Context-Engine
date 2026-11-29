"""AutoGen 0.4+ / OTel GenAI-convention spans -> canonical mapping.

AutoGen has NATIVE OpenTelemetry support (verified: AutoGen framework
telemetry docs). Instrumented components emit real OTel spans in the OTel
GenAI semantic conventions:

  - AgentChat agents (BaseChatAgent): create_agent and invoke_agent spans
    (GenAI semantic convention for agents)
  - Tools (BaseTool): execute_tool spans (GenAI semantic convention for
    tools)
  - Runtime (SingleThreadedAgentRuntime / GrpcWorkerAgentRuntime)

Because AutoGen speaks GenAI semconv directly, this mapping is generic over
ANY GenAI-convention span — the collector routes the "genai" convention
here (detected via gen_ai.operation.name, or gen_ai.agent.name +
gen_ai.conversation.id).

Multi-agent semantics:
  - workflow_id = gen_ai.conversation.id — the AutoGen team conversation
    groups every agent of one workflow
  - run_id is PER AGENT inside the conversation, using the SAME convention
    as MultiAgentCoordinator.agent_run_id: "<conversation>::<agent_name>"
    when both are present. This is what keeps agents of one conversation
    in SEPARATE engine runs (isolated preload windows, step counters and
    outcomes) on the standard collector -> engine.ingest_event path.
  - invoke_agent -> STEP_BOUNDARY: each AgentChat agent invocation is a
    step boundary for that agent's run (same philosophy as the LangGraph
    node / CrewAI task mappings)
  - create_agent -> REASONING: agent lifecycle event, not a step
"""
from __future__ import annotations

import time
from typing import Any

from ..canonical import (CanonicalEvent, EventKind, Framework, Operation,
                         Status, content_ref)


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _safe_operation(v: Any) -> Operation:
    """GenAI semconv has more operations (create_agent, ...) than our two
    control-flow values; unknown ones collapse to invoke_agent (the agent
    side of the distinction) rather than raising."""
    try:
        return Operation(str(v))
    except ValueError:
        return Operation.INVOKE_AGENT


def _status(attrs: dict[str, Any]) -> Status:
    for key in ("otel.status_code", "error.type", "status"):
        v = attrs.get(key)
        if isinstance(v, str) and v.lower().endswith("error"):
            return Status.ERROR
    return Status.OK


def map_genai_span(*, span_name: str, attrs: dict[str, Any],
                   trace_id: str, span_id: str,
                   parent_span_id: str = ""
                   ) -> tuple[CanonicalEvent, dict[str, str]] | None:
    """Map a native OTel GenAI-convention span (AutoGen 0.4+) to a
    CanonicalEvent. Returns None when the span carries no GenAI operation
    or agent identity (not ours to map)."""
    op = attrs.get("gen_ai.operation.name")
    agent_name = attrs.get("gen_ai.agent.name")
    tool_name = attrs.get("gen_ai.tool.name")
    conversation = attrs.get("gen_ai.conversation.id")
    if op is None and agent_name is None and tool_name is None:
        return None

    op_s = str(op or "") if op is not None else ""
    name_l = span_name.lower()
    if op_s in ("invoke_agent", "invoke_workflow") or \
            name_l.startswith(("invoke_agent", "invoke_workflow")):
        kind = EventKind.STEP_BOUNDARY
    elif tool_name is not None or op_s == "execute_tool" or \
            "execute_tool" in name_l:
        kind = EventKind.TOOL_CALL
    elif op_s == "create_agent" or name_l.startswith("create_agent"):
        kind = EventKind.REASONING
    else:
        kind = EventKind.REASONING

    if conversation and agent_name:
        # PER-AGENT run inside the conversation — same convention as
        # MultiAgentCoordinator.agent_run_id("<workflow>::<agent>") so
        # agents of one conversation NEVER share an engine run
        run_id = f"{conversation}::{agent_name}"
    elif conversation:
        run_id = str(conversation)
    elif agent_name:
        run_id = str(agent_name)
    else:
        run_id = str(trace_id or span_id)
    payloads: dict[str, str] = {}
    for src, key in (("gen_ai.prompt.0.content", "input"),
                     ("gen_ai.completion.0.content", "output"),
                     ("input.value", "input"), ("output.value", "output")):
        v = attrs.get(src)
        if isinstance(v, str) and v and key not in payloads:
            payloads[key] = v

    ev = CanonicalEvent(
        trace_id=trace_id, span_id=span_id, parent_span_id=parent_span_id,
        run_id=run_id,
        workflow_id=str(conversation or ""),
        agent_id=str(agent_name or ""),
        agent_name=str(agent_name or span_name),
        framework=Framework.AUTOGEN,
        operation=_safe_operation(op) if op_s else
        (Operation.INVOKE_AGENT if kind is EventKind.STEP_BOUNDARY
         else Operation.INVOKE_WORKFLOW),
        kind=kind, name=str(span_name),
        status=_status(attrs),
        input_ref=content_ref(payloads["input"]) if "input" in payloads else "",
        output_ref=content_ref(payloads["output"]) if "output" in payloads
        else "",
        tokens_in=_int_or_none(attrs.get("gen_ai.usage.input_tokens")),
        tokens_out=_int_or_none(attrs.get("gen_ai.usage.output_tokens")),
        ts=time.time(),
        attributes={k: v for k, v in attrs.items()
                    if isinstance(v, (str, int, float, bool))},
    )
    return ev, payloads
