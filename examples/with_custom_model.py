"""Run the engine with the model of your choice, chosen by environment.

    export JIT_MODEL_URL=http://localhost:11434/v1   # or vLLM, LM Studio, ...
    export JIT_MODEL_NAME=qwen3:8b
    python3 examples/with_custom_model.py

With no variables set, this still runs: the engine resolves to its
deterministic path and tells you so. With a model configured, a real call
happens each step, the engine also gets a free guess for the next step, and
a hit on that guess costs zero model calls.

This example also shows the OpenTelemetry wiring, which is how a real agent
framework drives the engine. See docs/connect-a-model.md for the full list
of supported endpoints.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider

from compiler import Catalog, CatalogItem, DeveloperPolicy, MemoryBlock
from engine import JitEngine, render_agent_prompt
from model import make_model_backend
from otel import JITSpanProcessor
from otel.canonical import EventKind, Status
from otel.mappings.custom import TrackedAgent


def build_catalog() -> Catalog:
    return Catalog([
        CatalogItem(id="T1", kind="tool", name="lookup_order",
                    description="Look up an order by number and get status.",
                    tokens=90,
                    content='{"name": "lookup_order", "args": '
                            '{"order_id": "int"}}'),
        CatalogItem(id="T2", kind="tool", name="file_claim",
                    description="File a lost package claim with the carrier.",
                    tokens=110,
                    content='{"name": "file_claim", "args": '
                            '{"tracking_id": "str"}}'),
        CatalogItem(id="D1", kind="doc", name="refund_policy",
                    description="Refund windows, fees, and customer tiers.",
                    tokens=210,
                    content="Standard refunds within 30 days of receipt. "
                            "Silver tier: no restocking fee."),
        CatalogItem(id="D2", kind="doc", name="lost_package_playbook",
                    description="What to do when a package is lost in transit.",
                    tokens=180,
                    content="If no scan for 7 days, treat as lost. File a "
                            "claim, then refund or reship per the "
                            "customer's choice."),
    ])


def main() -> int:
    catalog = build_catalog()
    policy = DeveloperPolicy(memory_blocks=[MemoryBlock(
        name="persona", description="who the agent is",
        content="You are the post-purchase support agent. Be brief.")])

    # make_model_backend() reads JIT_MODEL_URL / JIT_MODEL_NAME /
    # JIT_MODEL_KEY. None means no model is configured, and the engine
    # runs on its deterministic path.
    model = make_model_backend()
    mode = type(model).__name__ if model is not None else "deterministic"
    print(f"model backend resolved: {mode}")
    if model is None:
        print("set JIT_MODEL_URL and JIT_MODEL_NAME to attach any "
              "OpenAI compatible endpoint; running without one now")

    engine = JitEngine(catalog, policy, model)

    # The OpenTelemetry wiring. Point any framework that exports spans
    # (LangGraph, CrewAI, LlamaIndex, AutoGen, OpenAI Agents SDK) at this
    # processor and the engine follows the agent by itself.
    provider = TracerProvider()
    provider.add_span_processor(JITSpanProcessor(engine.ingest_event))
    otel_trace.set_tracer_provider(provider)

    run_id = "model-run"
    agent = TrackedAgent(run_id=run_id, agent_name="post-purchase-bot",
                         emit_otel=True)

    steps = [
        ("Where is my refund for order 8841? The mug arrived back a week ago.",
         "order 8841: mug returned and received, refund window open, "
         "silver tier"),
        ("Actually the refund worked, but my OTHER package looks lost.",
         "shipment no scan for 9 days, treated as lost, claim started"),
        ("Great. File the claim paperwork with the carrier then.",
         "claim filed with carrier, tracking id submitted"),
    ]
    for n, (message, outcome) in enumerate(steps, 1):
        engine.set_run_intent(run_id, message)
        agent.track_step(step_number=n, name=f"step_{n}",
                         kind=EventKind.STEP_BOUNDARY,
                         extra_attrs={"jit.user_message": message})
        agent.track_step(step_number=n, name=f"work_{n}",
                         kind=EventKind.TOOL_CALL, status=Status.OK,
                         input_text=f"work for step {n}",
                         output_text=outcome)

        ctx = engine.context_for(run_id)
        result = engine.last_result(run_id)
        print(f"\nstep {n}: source={result.selection_source} "
              f"model={result.model_latency_ms:.0f}ms "
              f"static={result.static_latency_ms:.2f}ms")
        print(f"  ids={ctx.item_ids} tokens={ctx.tokens} "
              f"(full context would be {result.full_context_tokens})")
        print(f"  rationale: {result.rationale[:120]}")
        if n == 1:
            print("  first 300 chars of the assembled prompt:")
            print("  " + render_agent_prompt(ctx)[:300].replace("\n", "\n  "))

    print(f"\nsteps by source: {engine.stats}")
    if model is not None:
        print(f"model calls: {model.stats['calls']} "
              f"(failures {model.stats['failures']})")
    print("preload window:", engine.window.stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
