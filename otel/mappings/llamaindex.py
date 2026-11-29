"""LlamaIndex -> canonical mapping.

The OpenInference LlamaIndex instrumentation
(openinference-instrumentation-llama-index) emits CHAIN, LLM and TOOL spans
(LlamaIndex emits CHAIN, LLM, TOOL spans — verified against AWS Bedrock
AgentCore framework docs, 2026-11). LlamaIndex query pipelines are
application-driven control flow -> invoke_workflow.
"""
from __future__ import annotations

from typing import Any

from ..canonical import Framework, Operation
from .common import map_openinference_span


def map_llamaindex_span(*, span_name: str, attrs: dict[str, Any],
                        trace_id: str, span_id: str,
                        parent_span_id: str = ""):
    return map_openinference_span(
        framework=Framework.LLAMAINDEX, span_name=span_name, attrs=attrs,
        trace_id=trace_id, span_id=span_id, parent_span_id=parent_span_id,
        default_operation=Operation.INVOKE_WORKFLOW)
