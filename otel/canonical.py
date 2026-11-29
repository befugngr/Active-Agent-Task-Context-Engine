"""Canonical agent-state event model.

The single normalized shape every framework mapping reduces a raw OTel span
into, and the ONLY shape storage / compiler / model prompts consume.

Alignment (sources cited in ARCHITECTURE doc, accessed 2026-11-11):
- OTel GenAI agent semantic conventions (status: Development; separate
  semconv-genai repo since June 2026): gen_ai.agent.name / gen_ai.agent.id,
  gen_ai.operation.name (invoke_agent when the LLM drives control flow,
  invoke_workflow when the application does, create_agent for agent
  lifecycle), gen_ai.conversation.id, gen_ai.usage.input_tokens /
  gen_ai.usage.output_tokens, and the content-by-reference pattern
  gen_ai.*.messages_ref.
- OpenAI Agents SDK (multi-agent: handoffs, agents-as-tools): its OWN trace
  format trace_<32_alphanumeric> (NOT W3C) with span types agent /
  generation / function / handoff / guardrail — mapped in
  otel/mappings/openai_agents.py.
- AutoGen 0.4+ emits native OTel spans in GenAI semconv (create_agent /
  invoke_agent for BaseChatAgent, execute_tool for BaseTool) — mapped in
  otel/mappings/autogen.py.
- OpenInference (Arize) span kinds: LLM, CHAIN, TOOL, RETRIEVER, AGENT, ...
- OpenLLMetry (Traceloop) entity attributes: traceloop.entity.name,
  traceloop.workflow.name, gen_ai.prompt.0.content / gen_ai.completion.0.role.

Multi-agent model (single source of truth):
  workflow_id  groups every run of one multi-agent workflow ("" = the
               classic single-agent case, where run_id remains the scope)
  agent_id     stable identity of the agent inside the workflow
  run_id       the engine's per-agent run unit; the coordinator namespaces
               it "<workflow_id>::<agent_id>" so per-run state (context,
               preload window, guards) is isolated per agent by construction
  AGENT_HANDOFF  control passed from one agent to another; the receiving
               agent's run ingests it and carries the payload forward as
               last_action_outcome

Design invariants:
1. Payload CONTENTS never travel on events — content-addressed refs only
   (sha256, 20 hex chars), mirroring gen_ai.*.messages_ref. The collector
   forwards raw payloads to the sink alongside the event; storage writes them
   to the blob tier and persists only the refs.
2. step_number is set ONLY when the framework itself provides it (LangGraph:
   metadata.langgraph_step). It is never invented here. Events without a
   framework step number carry seq=None; the collector assigns a per-run
   monotonic arrival sequence separately.
3. This module imports nothing beyond pydantic + stdlib (architecture purity
   is enforced by tests/unit.py).
"""
from __future__ import annotations

import hashlib
import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Framework(str, Enum):
    LANGGRAPH = "langgraph"
    CREWAI = "crewai"
    LLAMAINDEX = "llamaindex"
    OPENAI_AGENTS = "openai_agents"   # OpenAI Agents SDK (own trace format)
    AUTOGEN = "autogen"               # AutoGen 0.4+ (native OTel, GenAI semconv)
    CUSTOM = "custom"


class Operation(str, Enum):
    """Who drives control flow — straight from the OTel GenAI agent spec."""
    INVOKE_AGENT = "invoke_agent"        # LLM drives control flow
    INVOKE_WORKFLOW = "invoke_workflow"  # application drives control flow


class EventKind(str, Enum):
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    RETRIEVAL = "retrieval"
    REASONING = "reasoning"              # agent/node-level processing span
    STEP_BOUNDARY = "step_boundary"      # workflow/node/task boundary
    STATE_WRITE = "state_write"          # explicit state/memory write
    AGENT_HANDOFF = "agent_handoff"      # control passed agent -> agent


class Status(str, Enum):
    OK = "ok"
    ERROR = "error"


# v1: original shape. v2 (2026-11-12): ADDITIVE multi-agent fields —
# workflow_id, agent_id, EventKind.AGENT_HANDOFF, Framework.OPENAI_AGENTS /
# AUTOGEN — all with defaults, so v1 payloads still validate against v2
# consumers. Bump ONLY for shape changes that break older payloads.
SCHEMA_VERSION = 2


def content_ref(content: str) -> str:
    """Content-addressed reference for a payload (sha256, 20 hex chars)."""
    return "ref:" + hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()[:20]


class CanonicalEvent(BaseModel):
    schema_version: int = SCHEMA_VERSION
    trace_id: str = ""                    # W3C 32-hex trace id
    span_id: str = ""                     # W3C 16-hex span id
    parent_span_id: str = ""
    run_id: str                           # logical agent run
    workflow_id: str = ""                # multi-agent workflow ("" = single)
    agent_id: str = ""                   # agent identity inside the workflow
    agent_name: str = ""
    framework: Framework
    operation: Operation = Operation.INVOKE_WORKFLOW
    kind: EventKind
    name: str = ""                        # node / task / tool / model name
    status: Status = Status.OK
    error_type: str = ""
    step_number: int | None = None        # only when the framework provides it
    seq: int | None = None                # per-run arrival order (collector)
    input_ref: str = ""
    output_ref: str = ""
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_ms: float | None = None
    ts: float = Field(default_factory=time.time)
    attributes: dict[str, Any] = Field(default_factory=dict)


# ---- canonical OTel attribute keys (our first-party namespace) ----------
# Used by otel/mappings/custom.py to emit real OTel spans carrying canonical
# state, so custom agents get first-class tracking without any mapping.
ATTR_RUN_ID = "agent.run_id"
ATTR_STEP_NUMBER = "agent.step.number"
ATTR_AGENT_NAME = "agent.name"
ATTR_WORKFLOW_ID = "agent.workflow_id"
ATTR_AGENT_ID = "agent.agent_id"
ATTR_FRAMEWORK = "agent.framework"
ATTR_EVENT_KIND = "agent.event.kind"
ATTR_SEQ = "agent.seq"
ATTR_INPUT_REF = "agent.input_ref"
ATTR_OUTPUT_REF = "agent.output_ref"


def detect_convention(attrs: dict[str, Any]) -> str | None:
    """Identify which instrumentation convention a span's attributes follow.

    Returns one of: "openinference" (LangChain/LangGraph/LlamaIndex via
    OpenInference), "openllmetry" (Traceloop/OpenLLMetry: CrewAI etc.),
    "canonical" (our first-party custom SDK), "genai" (native OTel GenAI
    semantic conventions — AutoGen 0.4+ and GenAI-native instrumentation),
    or None when unrecognized.

    Order matters: the canonical check precedes "genai" because our own
    first-party attributes ALSO carry gen_ai.agent.name / operation.name;
    "genai" requires operation.name (spec-required) or the
    agent.name+conversation.id pair, which OpenLLMetry message attributes
    (gen_ai.prompt.N.content) never satisfy.
    """
    if any(k.startswith("openinference.") for k in attrs):
        return "openinference"
    if any(k.startswith("traceloop.") or k.startswith("workflow.")
           or k.startswith("task.") for k in attrs):
        return "openllmetry"
    if ATTR_RUN_ID in attrs and ATTR_EVENT_KIND in attrs:
        return "canonical"
    if "gen_ai.operation.name" in attrs or (
            "gen_ai.agent.name" in attrs and "gen_ai.conversation.id" in attrs):
        return "genai"
    return None
