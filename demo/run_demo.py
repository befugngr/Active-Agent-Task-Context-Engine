"""End-to-end physical run of the JIT engine around the real model.

    python3 demo/run_demo.py

A custom-framework agent (TrackedAgent) emits REAL OpenTelemetry spans;
the JITSpanProcessor (a real OTel SDK SpanProcessor) normalizes them and
drives the engine. Every step physically executes:

  OTel span -> ingest_event -> [WIPE -> SWAP-IN -> MODEL SELECT (z-ai) ->
  ENFORCE -> FETCH -> ASSEMBLE -> PRELOAD -> (RECALL on demand)]

The 5-step trajectory is designed to exercise, in order:
  step 1  cold path (guaranteed: no prediction can exist for the first
                            step - synchronous model call)
  step 2  preload candidate (0 ms swap-in IF step 1's response predicted
                            this step; a miss is honest model variance
                            and stays a cold path)
  step 3  one-shot window (a hit at step N consumes the prediction and
                            stores nothing new, so step N+1 runs cold;
                            the 403 this step's work returns arms the
                            error-pivot guard for step 4)
  step 4  error-pivot guard (rejects any prediction stored for this step
                            because the last action errored) + recall net
                            (fetch_hidden_context pulls an item back on
                            demand; privacy lever refuses F1)
  step 5  intent change (digest guard invalidates any stored prediction
                            -> cold path)

Per-step notes state the DESIGN; the printed selection_source / latency
lines are the measured truth. With a real off-the-shelf model, which steps
hit the preload window varies run to run (the window stats at the end show
which; guards only "fire" as rejections when a stored prediction exists).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opentelemetry import trace as otel_trace  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402

from compiler import Catalog, DeveloperPolicy, MemoryBlock  # noqa: E402
from engine import JitEngine, render_agent_prompt  # noqa: E402
from model import make_model_backend  # noqa: E402
from otel import JITSpanProcessor  # noqa: E402
from otel.canonical import EventKind, Status  # noqa: E402
from otel.mappings.custom import TrackedAgent  # noqa: E402
from validation.industries1 import INDUSTRIES_1  # noqa: E402
from validation.scenarios import industry_items  # noqa: E402

SPEC = INDUSTRIES_1["ecommerce_postpurchase"]

INTENT_1 = ("Where is my refund for order 8841? It's been 6 days since I "
            "returned the mug.")
INTENT_2 = ("Actually, never mind the refund - my OTHER package with the "
            "pillow seems lost in transit. Can you check that shipment?")

# (phase, work-outcome, is_error, note)
TRAJECTORY = [
    ("investigate",
     "order 8841: mug BLU-MUG-02 returned and received 2026-11-05, card "
     "payment $54.20, inside 30-day window, refund NOT yet initiated",
     False, "cold path by construction - no prediction can exist for step 1"),
    ("decide",
     "silver tier: standard 30-day window, full refund $54.20 to card, "
     "no label fee",
     False, "preload candidate - 0 ms if step 1 predicted this step; "
           "a miss is honest model variance"),
    ("act",
     "HTTP 403 from payment gateway: refund API credentials expired",
     True, "one-shot window dynamics - a hit consumes the prediction "
           "(nothing new stored for step 4); the 403 below arms the "
           "error-pivot guard"),
    ("recover",
     "manual refund case created for finance with policy citation",
     False, "error-pivot guard rejects any stored prediction; recall net "
           "- fetch an item back mid-step"),
    ("new_intent",
     "shipment 1Z999AA10123456784: no scan for 9 days, treated as lost",
     False, "intent change - digest guard must force the cold path"),
]


def banner(text: str) -> None:
    print("\n" + "=" * 74)
    print(text)
    print("=" * 74)


def main() -> int:
    # ---- the engine, physically built around the model ----------------
    persona = SPEC["persona"]
    policy = DeveloperPolicy(
        memory_blocks=[MemoryBlock(name=persona[0],
                                   description=persona[1],
                                   content=persona[2],
                                   scope="global",
                                   update_policy="manual")],
        never_include=["F1"],          # order record treated as PII-sensitive
    )
    catalog = Catalog(industry_items(SPEC, "ecommerce_postpurchase"))
    # any OpenAI compatible endpoint works: set JIT_MODEL_URL and
    # JIT_MODEL_NAME (see docs/connect-a-model.md)
    model = make_model_backend()
    if model is None:
        print("No model configured. Set JIT_MODEL_URL and JIT_MODEL_NAME "
              "to point at any OpenAI compatible endpoint, then rerun.")
        return 1
    engine = JitEngine(catalog, policy, model)

    # ---- real OTel SDK wiring: spans -> JITSpanProcessor -> engine -----
    provider = TracerProvider()
    provider.add_span_processor(JITSpanProcessor(engine.ingest_event))
    otel_trace.set_tracer_provider(provider)

    run_id = "demo-run-8841"
    engine.set_run_intent(run_id, INTENT_1)

    agent = TrackedAgent(run_id=run_id, agent_name="post-purchase-bot",
                         emit_otel=True)

    banner("JIT ENGINE - full run around the configured model (real calls)")
    print(f"catalog: {len(catalog.items)} items, kinds="
          f"{sorted({i.kind for i in catalog.all()})}")
    print(f"policy: persona block M:{persona[0]}, never_include=['F1']")
    print(f"model: {type(model).__name__}, frozen prompts verbatim")

    for n, (phase, outcome, is_error, note) in enumerate(TRAJECTORY, 1):
        print(f"\n---- step {n} [{phase}]  ({note}) ------------------------")
        intent = INTENT_1 if n < 5 else INTENT_2
        t0 = time.perf_counter()

        # the step-boundary span (real OTel) triggers the engine cycle
        agent.track_step(step_number=n, name=f"step_{n}:{phase}",
                         kind=EventKind.STEP_BOUNDARY,
                         extra_attrs={"jit.user_message": intent,
                                      "jit.phase": phase})

        # the agent's work for this step produces the outcome event
        agent.track_step(step_number=n, name=f"work:{phase}",
                         kind=EventKind.TOOL_CALL,
                         status=Status.ERROR if is_error else Status.OK,
                         error_type="http_403" if is_error else "",
                         input_text=f"work input for {phase}",
                         output_text="" if is_error else outcome)
        if is_error:
            # error outcomes travel explicitly (empty output payload above)
            engine.record_outcome(run_id, outcome, is_error=True)

        ctx = engine.context_for(run_id)
        result = engine.runs[run_id].current
        wall_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  selection_source : {result.selection_source}")
        print(f"  model latency    : {result.model_latency_ms:.1f} ms")
        print(f"  static latency   : {result.static_latency_ms:.2f} ms "
              f"(step wall {wall_ms:.0f} ms incl. OTel + demo scaffolding)")
        print(f"  context          : {len(ctx.blocks)} blocks, "
              f"{ctx.tokens} tokens (full context would be "
              f"{result.full_context_tokens} tokens)")
        print(f"  context ids      : {ctx.item_ids}")
        if result.compiled.stats["removed"]:
            print(f"  removed by policy: {result.compiled.stats['removed']}"
                  f"  <- never_include hard-enforced")
        if result.compiled.stats["forced_in"]:
            print(f"  forced by policy : {result.compiled.stats['forced_in']}")
        if result.preload_stored:
            print(f"  preloaded N+1    : {result.preload_stored}")
        print(f"  model rationale  : {result.rationale[:140]}")

        if n == 1:
            print("  --- assembled context (first 480 chars of the REAL "
                  "agent prompt) ---")
            print("  " + render_agent_prompt(ctx)[:480].replace("\n", "\n  "))

        if n == 4:
            recall_target = "D2"          # carrier SLA - plausibly missing
            was_missing = recall_target not in ctx.item_ids
            rr = engine.fetch_hidden_context(run_id, recall_target)
            print(f"  RECALL fetch_hidden_context('{recall_target}') -> "
                  f"ok={rr.ok} was_missing={was_missing} "
                  f"tokens={rr.tokens}")
            rr2 = engine.fetch_hidden_context(run_id, "F1")
            print(f"  RECALL fetch_hidden_context('F1') -> ok={rr2.ok} "
                  f"({rr2.reason})  <- privacy lever holds even for recall")

    banner("engine stats (measured, not estimated)")
    print("note: per-step notes above state the designed demonstration; "
          "the selection_source/latency lines are the measured truth")
    print(f"steps by source : {engine.stats}")
    print(f"preload window  : {engine.window.stats}")
    print(f"model calls     : {model.stats['calls']} "
          f"(retries {model.stats['retries']}, "
          f"failures {model.stats['failures']})")
    if model.stats["latency_ms"]:
        lat = sorted(model.stats["latency_ms"])
        print(f"model latency   : p50 {lat[len(lat)//2]:.0f} ms, "
              f"max {lat[-1]:.0f} ms, n={len(lat)}")
    print(f"recall log      : {engine.recall_log}")

    leaked = [r for r in engine.runs.values() if r.current and
              "F1" in r.current.agent_context.item_ids]
    print(f"never_include leak check: "
          f"{'CLEAN - F1 never entered any context' if not leaked else 'LEAK'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
