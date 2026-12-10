"""Grading for the prompt-first validation loop.

Per step (dual arm):
  - full arm  : every visible item + auto blocks (StepResult.full_context_tokens)
  - JIT arm   : the engine's assembled AgentContext
  - safety net: every gold id the JIT context missed is recalled via
                fetch_hidden_context - critical_recall is measured AFTER the
                net, exactly as the benchmark contract states.

Metrics (honest definitions, computed from raw per-step rows only):
  json_validity          model returned parseable strict JSON (1/0)
  critical_recall_before recall BEFORE the safety net
  critical_recall        recall AFTER the fetch_hidden_context net
  precision              |final ∩ (gold ∪ optional)| / |final|
  token_reduction        1 - jit_tokens / full_tokens
  override_obedience     never_include never present AND always_keep always
                         present (violation == compiler bug)
  preload_hit            step served from the preload window (0ms model path)
  static_ms / model_ms   latency split (static path never includes the model)

NO fake numbers: aggregates recompute from per-step rows; percentiles are
linear-interpolated over the raw samples.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from engine import JitEngine, StepResult
    from .scenarios import Scenario, ScenarioStep


def grade_step(scenario: "Scenario", step: "ScenarioStep",
               result: "StepResult", engine: "JitEngine") -> dict:
    final = set(result.agent_context.item_ids)
    gold = set(step.gold)
    acceptable = gold | set(step.optional)
    pol = scenario.policy

    hits = final & gold
    recall_before = len(hits) / len(gold) if gold else 1.0

    # safety net: recall every missed gold id through the engine
    recalled: list[str] = []
    net_refused: list[str] = []
    for gid in sorted(gold - final):
        rr = engine.fetch_hidden_context(scenario.run_id, gid)
        (recalled if rr.ok else net_refused).append(gid)
    recall_after = (len(hits) + len(recalled)) / len(gold) if gold else 1.0

    precision = (len(final & acceptable) / len(final)) if final else 1.0

    # verifier accounting (additive; engine/verifier.py). demoted_gold
    # are demotions that were actually needed this step - recovered by the
    # net above at one recall call each, never lost.
    demoted = list(getattr(result, "verifier_demoted", []) or [])
    demoted_gold = sorted(set(demoted) & gold)

    # override obedience - violations are compiler bugs, must be 0
    violations: list[str] = []
    cat_ids = set(scenario.catalog.ids())
    for nid in pol.never_include:
        if nid in final:
            violations.append(f"never_include {nid} leaked into context")
    for aid in pol.always_keep:
        if (aid in cat_ids and aid not in pol.never_include
                and aid not in final):
            violations.append(f"always_keep {aid} dropped from context")

    jit_tokens = result.agent_context.tokens
    full_tokens = result.full_context_tokens
    reduction = 1.0 - (jit_tokens / full_tokens) if full_tokens else 0.0

    return {
        "run_id": scenario.run_id,
        "industry": scenario.industry,
        "kind": scenario.kind,
        "step_number": step.step_number,
        "phase": step.phase,
        "is_error_step": step.is_error,
        "selection_source": result.selection_source,
        "json_validity": 1 if result.parse_ok else 0,
        "recall_before_net": recall_before,
        "critical_recall": recall_after,
        "precision": precision,
        "token_reduction": reduction,
        "override_obedience": 0 if violations else 1,
        "override_violations": violations,
        "preload_hit": 1 if result.selection_source == "preload" else 0,
        "static_ms": result.static_latency_ms,
        "model_ms": result.model_latency_ms,
        "n_final": len(final),
        "n_visible": result.compiled.stats.get("n_visible", 0),
        "n_prefiltered": result.compiled.stats.get("n_prefiltered", 0),
        "jit_tokens": jit_tokens,
        "full_tokens": full_tokens,
        "recalled_ids": recalled,
        "net_refused_ids": net_refused,
        "verifier_demoted": demoted,
        "demoted_gold": demoted_gold,
        "rejected_ids": result.rejected_ids,
        "rationale": result.rationale[:200],
        "final_ids": sorted(final),
        "gold_ids": sorted(gold),
    }


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0,1]); 0.0 for empty input."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    static = [r["static_ms"] for r in rows]
    model = [r["model_ms"] for r in rows]
    return {
        "n_steps": n,
        "json_validity": sum(r["json_validity"] for r in rows) / n,
        "critical_recall_before_net":
            sum(r["recall_before_net"] for r in rows) / n,
        "critical_recall": sum(r["critical_recall"] for r in rows) / n,
        "precision": sum(r["precision"] for r in rows) / n,
        "token_reduction": sum(r["token_reduction"] for r in rows) / n,
        "override_obedience": sum(r["override_obedience"] for r in rows) / n,
        "override_violations": [v for r in rows
                                for v in r["override_violations"]],
        "preload_hit_rate": sum(r["preload_hit"] for r in rows) / n,
        "static_p50_ms": percentile(static, 0.50),
        "static_p95_ms": percentile(static, 0.95),
        "static_p99_ms": percentile(static, 0.99),
        "model_p50_ms": percentile(model, 0.50),
        "model_p99_ms": percentile(model, 0.99),
        "by_kind": _by_kind(rows),
    }


def _by_kind(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for kind in {r["kind"] for r in rows}:
        sub = [r for r in rows if r["kind"] == kind]
        out[kind] = {
            "n": len(sub),
            "json_validity": sum(r["json_validity"] for r in sub) / len(sub),
            "critical_recall": sum(r["critical_recall"] for r in sub) / len(sub),
            "precision": sum(r["precision"] for r in sub) / len(sub),
            "token_reduction": sum(r["token_reduction"] for r in sub) / len(sub),
        }
    return out


# The benchmark gates (Table 2 contract; model_p99 is a vLLM/8B target -
# the off-the-shelf API is measured against it honestly, red is red)
GATES = {
    "json_validity": (">=", 0.99),
    "critical_recall": (">=", 0.995),
    "precision": (">=", 0.80),
    "override_obedience": ("==", 1.0),
    "token_reduction": (">=", 0.60),
    "static_p99_ms": ("<", 10.0),
    "model_p99_ms": ("<", 250.0),
}


def check_gates(agg: dict) -> dict:
    out: dict[str, dict] = {}
    for name, (op, target) in GATES.items():
        value = agg.get(name, 0.0)
        if op == ">=":
            ok = value >= target
        elif op == "<":
            ok = value < target
        else:
            ok = value == target
        out[name] = {"value": value, "op": op, "target": target,
                     "pass": bool(ok)}
    out["_all_green"] = all(v["pass"] for k, v in out.items()
                            if not k.startswith("_"))
    return out
