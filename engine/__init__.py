"""The JIT engine — the physical per-step loop built around the model.

engine.runtime.JitEngine is the composition root: OTel ingestion (any
framework) -> wipe -> model selection (or preload swap-in) -> enforcement ->
fetch -> assembly -> preload for the next step -> recall safety net.

engine.multiagent.MultiAgentCoordinator composes MULTI-AGENT workflows on
top of one engine: per-agent runs (workflow_id::agent_id), handoffs, shared
Letta-style memory blocks, peer summaries, and parallel fan-out.
"""
from .context import AgentContext, ContextBlock, STATIC_PREAMBLE, render_agent_prompt
from .multiagent import (AgentSpec, HandoffRecord, MultiAgentCoordinator,
                         WorkflowState)
from .preload import PreloadEntry, PreloadWindow, TakeResult
from .recall import RecallResult, fetch_hidden_context
from .runtime import JitEngine, RunState, SelectorBackend, StepResult

__all__ = [
    "JitEngine", "RunState", "StepResult", "SelectorBackend",
    "AgentContext", "ContextBlock", "STATIC_PREAMBLE", "render_agent_prompt",
    "PreloadWindow", "PreloadEntry", "TakeResult",
    "RecallResult", "fetch_hidden_context",
    "MultiAgentCoordinator", "AgentSpec", "HandoffRecord", "WorkflowState",
]
