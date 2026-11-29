"""LangGraph -> canonical mapping.

LangGraph runs on LangChain runnables; the OpenInference LangChain
instrumentation (openinference-instrumentation-langchain) emits
openinference.* spans for it, enriched with native metadata.langgraph_node /
metadata.langgraph_step on node boundaries (verified against Arize Phoenix
LangGraph traces, 2026-11). Operation is invoke_workflow: the application
(StateGraph) drives control flow, per the OTel GenAI agent semconv mapping
table (LangGraph StateGraph -> invoke_workflow).
"""
from __future__ import annotations

from typing import Any

from ..canonical import Framework, Operation
from .common import map_openinference_span


def map_langgraph_span(*, span_name: str, attrs: dict[str, Any],
                       trace_id: str, span_id: str,
                       parent_span_id: str = ""):
    return map_openinference_span(
        framework=Framework.LANGGRAPH, span_name=span_name, attrs=attrs,
        trace_id=trace_id, span_id=span_id, parent_span_id=parent_span_id,
        default_operation=Operation.INVOKE_WORKFLOW)
