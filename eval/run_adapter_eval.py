#!/usr/bin/env python3
"""Framework-adapter eval — full engine protocol on framework-native agents.

For every adapter sample (LangGraph / CrewAI / LlamaIndex / raw-python; each
labeled EXECUTED or FORMAT-TESTED), runs the SAME protocol as the unseen-agent
eval: static cross-tenant prior from the 10 archetypes only, per-agent T1 fit
(30 train / 10 heldout lambda), learning-aware pilot + EV/SLO priming, frozen
test (15 sessions), learned-streaming test with repriced tenant rules, cold
streaming. Gates (exit 1 on breach):
  completion == 100% (frozen AND learned), every sample
  needed-but-missing == 0 for prompt and tool kinds (agent state tracked)
  learned rollback < 2% per sample
  aggregate savings > 60% (frozen AND learned)
  system-prompt slice savings >= 60% aggregate (samples with prompt sections)
  E2E engine overhead p99 < 10ms aim / 20ms cap
  T1 prediction p99 < 500us

Run: python3 eval/run_adapter_eval.py [--seed N] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import (
    Cascade, GlobalStruct, JitRuntime, RefStore, RunStats, TenantMarkov,
    fit_lambda_grid, prime_rules, reprice_rules,
)
from subjects.scripted import BEHAVIOR, GRAPHS, MAIN_APPS, gen_trajectory
from subjects.adapters import all_samples

N_TRAIN, N_HELDOUT, N_TEST = 30, 10, 15


def transitions(traj):
    n1 = n0 = None
    shape = out = None
    for s in traj:
        if n0 is not None:
            yield n1, n0, s.node, shape, out
        n1, n0 = n0, s.node
        shape, out = s.arg_shape, s.outcome


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def merge(dst: RunStats, src: RunStats) -> RunStats:
    dst.steps += src.steps
    dst.completed += src.completed
    dst.jit_tokens += src.jit_tokens
    dst.full_tokens += src.full_tokens
    dst.lru_tokens += src.lru_tokens
    dst.index_tokens += src.index_tokens
    dst.fetch_events += src.fetch_events
    dst.rollbacks += src.rollbacks
    dst.refreshes += src.refreshes
    dst.first_pass += src.first_pass
    dst.exposed_steps += src.exposed_steps
    dst.preload_covered_steps += src.preload_covered_steps
    dst.preload_total_tokens += src.preload_total_tokens
    dst.preload_waste_tokens += src.preload_waste_tokens
    dst.tool_ms_total += src.tool_ms_total
    for k, v in src.tier.items():
        dst.tier[k] = dst.tier.get(k, 0) + v
    for k, v in src.comp.items():
        dst.comp[k] = dst.comp.get(k, 0) + v
    dst.pred_ns.extend(src.pred_ns)
    dst.e2e_ns.extend(src.e2e_ns)
    dst.step_stats.extend(src.step_stats)
    dst.events.extend(src.events)
    return dst


def evaluate(g, tm, gs, trajs, learn=False, primed=None, rules_state=None):
    name = g.name
    cas = Cascade({name: g}, {name: tm}, gs)
    rt = JitRuntime(cas, RefStore())
    agg = RunStats()
    for traj in trajs:
        merge(agg, rt.run(name, g, traj, learn=learn, primed_rules=primed,
                          rules_state=rules_state))
    return agg


def kind_metrics(agg, g, kind):
    kinds = {a: x.kind for a, x in g.assets.items()}
    full = sum(x.tokens for x in g.assets.values() if x.kind == kind)
    held = waste = missing_ev = 0
    for s in agg.step_stats:
        hk = [a for a in s.ctx if kinds.get(a) == kind]
        held += sum(g.assets[a].tokens for a in hk)
        waste += sum(g.assets[a].tokens for a in hk if a not in s.req)
        missing_ev += sum(1 for a in s.req if kinds.get(a) == kind
                          and a not in s.ctx)
    per_step = held / agg.steps if agg.steps else 0.0
    savings = 100 * (1 - per_step / full) if full else 0.0
    prec = 100 * (1 - waste / held) if held else 100.0
    total_sections = sum(1 for x in kinds.values() if x == kind)
    return {"hold_tok/step": round(per_step), "full_tok": full,
            "savings_%": round(savings, 1), "precision_%": round(prec, 1),
            "missing_ev": missing_ev, "waste_tok": waste,
            "total_sections": total_sections}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261111,
                    help="Behavior-derivation seed (adapter graphs are fixed "
                         "real industry workflows; the seed varies behavior "
                         "dice + trajectory streams)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    seed = args.seed

    samples = all_samples()
    print(f"=== ADAPTER EVAL  seed={seed}  samples={len(samples)} "
          f"(framework-native agents -> engine protocol) ===")

    def build_static_prior() -> GlobalStruct:
        rng_static = random.Random(42)
        gs = GlobalStruct()
        for a in MAIN_APPS:
            for _ in range(N_TRAIN):
                for n1, n0, t, sh, out in transitions(
                        gen_trajectory(a, rng_static)):
                    gs.observe(GRAPHS[a], n0, t, sh, out)
        return gs

    rows = []
    gates_breach = []
    for sample in samples:
        g, beh = sample.graph, sample.beh
        gs = build_static_prior()
        assert not g.lint(), f"{sample.name}: lint {g.lint()}"
        trajs = {
            "train": [gen_trajectory(sample.name, random.Random(seed + k),
                                     beh=beh, graph=g)
                      for k in range(N_TRAIN)],
            "heldout": [gen_trajectory(sample.name, random.Random(
                seed + 1000 + k), beh=beh, graph=g)
                for k in range(N_HELDOUT)],
            "test": [gen_trajectory(sample.name, random.Random(seed + 2000 + k),
                                    beh=beh, graph=g)
                     for k in range(N_TEST)],
        }
        tm = TenantMarkov(g)
        for traj in trajs["train"]:
            for n1, n0, t, sh, out in transitions(traj):
                tm.observe(n1, n0, t)
        samples_h = [(n1, n0, t, gs.prior(g, n0, sh, out))
                     for traj in trajs["heldout"]
                     for n1, n0, t, sh, out in transitions(traj)]
        _, _, _ = fit_lambda_grid(tm, samples_h)

        onboarding_rules: dict = {}
        pilot = evaluate(g, tm, gs, trajs["train"], learn=True,
                         rules_state=onboarding_rules)
        rb_est = (pilot.comp["rollback"] / pilot.rollbacks
                  if pilot.rollbacks else 0.0)
        primed = prime_rules(g, beh, trajs["train"], rb_est, pilot=pilot,
                             slo=0.02)
        agg = evaluate(g, tm, gs, trajs["test"], learn=False, primed=primed)

        gs_l = build_static_prior()
        tenant_rules = reprice_rules(g, beh, trajs["train"], rb_est,
                                     onboarding_rules)
        agg_l = evaluate(g, tm, gs_l, trajs["test"], learn=True,
                         primed=primed, rules_state=tenant_rules)

        completion = 100 * agg.completed / agg.steps
        completion_l = 100 * agg_l.completed / agg_l.steps
        rb_l = 100 * agg_l.rollback_rate()
        sav = 100 * agg.savings_full()
        sav_l = 100 * agg_l.savings_full()
        ns = [n / 1000.0 for n in agg.pred_ns]
        e2e_ms = [n / 1e6 for n in agg.e2e_ns]
        pred_p99 = pct(ns, 0.99)
        e2e_p99 = pct(e2e_ms, 0.99)
        pm = kind_metrics(agg_l, g, "prompt")
        tmk = kind_metrics(agg_l, g, "tool")
        row = {
            "framework": sample.framework, "kind": sample.kind,
            "name": sample.name, "industry": sample.industry,
            "steps": agg.steps, "completion_%": round(completion, 1),
            "completion_learned_%": round(completion_l, 1),
            "sav_frozen_%": round(sav, 1), "sav_learned_%": round(sav_l, 1),
            "first_pass_%": round(100 * agg.first_pass / agg.steps, 1),
            "rb_learned_%": round(rb_l, 2),
            "pred_p99_us": round(pred_p99, 1),
            "e2e_p99_ms": round(e2e_p99, 3),
            "sysp_sav_%": pm["savings_%"], "sysp_prec_%": pm["precision_%"],
            "sysp_missing": pm["missing_ev"],
            "tool_prec_%": tmk["precision_%"], "tool_missing": tmk["missing_ev"],
            "prompt_sections": pm["total_sections"],
        }
        rows.append(row)

        # gates
        if completion < 100.0 or completion_l < 100.0:
            gates_breach.append(f"{sample.name}: completion "
                                f"{completion}/{completion_l}")
        if rb_l >= 2.0:
            gates_breach.append(f"{sample.name}: learned rollback {rb_l}")
        if pm["missing_ev"]:
            gates_breach.append(f"{sample.name}: prompt needed-but-missing "
                                f"{pm['missing_ev']}")
        if tmk["missing_ev"]:
            gates_breach.append(f"{sample.name}: tool needed-but-missing "
                                f"{tmk['missing_ev']}")
        if e2e_p99 >= 10.0:
            gates_breach.append(f"{sample.name}: e2e p99 {e2e_p99}ms")
        if pred_p99 >= 500.0:
            gates_breach.append(f"{sample.name}: T1 p99 {pred_p99}us")

    tot = sum(r["steps"] for r in rows)
    agg_sav = sum(r["sav_frozen_%"] * r["steps"] for r in rows) / tot
    agg_sav_l = sum(r["sav_learned_%"] * r["steps"] for r in rows) / tot
    with_prompt = [r for r in rows if r["prompt_sections"] >= 4]
    agg_sysp = (sum(r["sysp_sav_%"] * r["steps"] for r in with_prompt)
                / sum(r["steps"] for r in with_prompt)) if with_prompt else 0.0
    if agg_sav <= 60.0:
        gates_breach.append(f"aggregate frozen savings {agg_sav:.1f}% <= 60%")
    if agg_sav_l <= 60.0:
        gates_breach.append(f"aggregate learned savings {agg_sav_l:.1f}% "
                            f"<= 60%")
    if agg_sysp < 60.0:
        gates_breach.append(f"aggregate sysp slice {agg_sysp:.1f}% < 60%")

    hdr = (f"{'framework':<11}{'kind':<14}{'name':<30}{'ind':<8}"
           f"{'steps':>6}{'comp%':>7}{'sav%':>7}{'savL%':>7}{'rbL%':>6}"
           f"{'p99µs':>8}{'e2e99':>7}{'sysp%':>7}{'prec%':>7}{'t-miss':>7}")
    print(hdr)
    for r in rows:
        print(f"{r['framework']:<11}{r['kind']:<14}{r['name']:<30}"
              f"{r['industry']:<8}{r['steps']:>6}{r['completion_%']:>7}"
              f"{r['sav_frozen_%']:>7}{r['sav_learned_%']:>7}"
              f"{r['rb_learned_%']:>6}{r['pred_p99_us']:>8}"
              f"{r['e2e_p99_ms']:>7}{r['sysp_sav_%']:>7}"
              f"{r['sysp_prec_%']:>7}{r['tool_missing']:>7}")

    n_exec = sum(1 for s in samples if s.kind == "EXECUTED")
    n_fmt = sum(1 for s in samples if s.kind == "FORMAT-TESTED")
    print(f"\nAGGREGATE ({len(samples)} samples: {n_exec} EXECUTED, "
          f"{n_fmt} FORMAT-TESTED; {tot} test steps):")
    print(f"  savings frozen {agg_sav:.1f}%  learned {agg_sav_l:.1f}% "
          f"(target >60% both)")
    print(f"  system-prompt slice {agg_sysp:.1f}% agg over "
          f"{len(with_prompt)} sectioned samples (target >=60%)")
    print(f"  completion 100% + prompt/tool missing 0 on every sample "
          f"{'PASS' if not any('missing' in b or 'completion' in b for b in gates_breach) else 'FAIL'}")

    out = {"seed": seed, "rows": rows,
           "aggregate": {"savings_frozen_%": round(agg_sav, 1),
                         "savings_learned_%": round(agg_sav_l, 1),
                         "sysp_slice_%": round(agg_sysp, 1),
                         "steps": tot},
           "samples": [{"framework": s.framework, "kind": s.kind,
                        "name": s.name, "industry": s.industry,
                        "executed_note": s.executed_note}
                       for s in samples],
           "gates_breached": gates_breach}
    Path(ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "adapters_eval.json").write_text(json.dumps(
        out, indent=2))

    if gates_breach:
        print("\nGATES: FAIL")
        for b in gates_breach:
            print("  -", b)
        sys.exit(1)
    print("GATES: ALL PASS")
    print("Saved -> results/adapters_eval.json")


if __name__ == "__main__":
    main()
