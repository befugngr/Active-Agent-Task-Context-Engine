#!/usr/bin/env python3
"""Backtests — fit T1 per tenant on train, freeze, evaluate on test.
Includes the cold-start A/B (leave-one-app-out structural prior).
Real metrics only. Run: python3 run_backtests.py"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import (
    Cascade,
    GlobalStruct,
    JitRuntime,
    RefStore,
    TenantMarkov,
    fit_lambda_grid,
    prime_rules,
    reprice_rules,
)
from subjects.scripted import (
    GRAPHS,
    MAIN_APPS,
    BEHAVIOR,
    gen_trajectory,
)
from engine import RunStats

N_TRAIN, N_HELDOUT, N_TEST = 30, 10, 15
SEED = 42


def transitions(traj):
    """Yield (n1, n0, next, shape_of_n0, outcome_of_n0)."""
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


def evaluate(app, tm, gs, trajs, learn=False, primed=None, rules_state=None):
    g = GRAPHS[app]
    cas = Cascade({app: g}, {app: tm}, gs)
    rt = JitRuntime(cas, RefStore())
    agg = RunStats()
    for traj in trajs:
        merge(agg, rt.run(app, g, traj, learn=learn, primed_rules=primed,
                          rules_state=rules_state))
    return agg


def row(app, agg, lam=None, lam_acc=None):
    ns = [n / 1000.0 for n in agg.pred_ns]
    n_pred = sum(1 for s in agg.step_stats if s.tier != "-")
    t1 = agg.tier.get("T1", 0)
    t0 = agg.tier.get("T0", 0)
    return {
        "app": app,
        "steps": agg.steps,
        "sav_full_%": round(100 * agg.savings_full(), 1),
        "sav_lru8_%": round(100 * agg.savings_lru(), 1),
        "first_pass_%": round(100 * agg.first_pass / agg.steps, 1),
        "rollback_%": round(100 * agg.rollback_rate(), 2),
        "fetch/step": round(agg.fetch_events / agg.steps, 2),
        "preload_cov_%": round(100 * agg.preload_covered_steps / n_pred, 1)
                         if n_pred else 0.0,
        "exposed_%": round(100 * agg.exposed_steps / n_pred, 1) if n_pred else 0.0,
        "T1%": round(100 * t1 / max(1, t0 + t1), 1),
        "pred_p50_us": round(pct(ns, 0.50), 1),
        "pred_p99_us": round(pct(ns, 0.99), 1),
        "core/step": round(agg.comp["core"] / agg.steps),
        "spec_trail/step": round(agg.comp["spec_trail"] / agg.steps),
        "rollback_tok/step": round(agg.comp["rollback"] / agg.steps),
        "lam": lam, "lam_fit_acc": round(lam_acc, 3) if lam_acc is not None else None,
    }


def main():
    rng = random.Random(SEED)
    data = {}
    for a in MAIN_APPS:
        data[a] = {
            "train": [gen_trajectory(a, rng) for _ in range(N_TRAIN)],
            "heldout": [gen_trajectory(a, rng) for _ in range(N_HELDOUT)],
            "test": [gen_trajectory(a, rng) for _ in range(N_TEST)],
        }

    # pass 1: global structural prior from ALL tenants' train data
    gs = GlobalStruct()
    for a in MAIN_APPS:
        g = GRAPHS[a]
        for traj in data[a]["train"]:
            for n1, n0, t, sh, out in transitions(traj):
                gs.observe(g, n0, t, sh, out)

    # pass 2: per-tenant fit + frozen test evaluation
    rows = []
    for a in MAIN_APPS:
        g = GRAPHS[a]
        tm = TenantMarkov(g)
        for traj in data[a]["train"]:
            for n1, n0, t, sh, out in transitions(traj):
                tm.observe(n1, n0, t)
        samples = [(n1, n0, t, gs.prior(g, n0, sh, out))
                   for traj in data[a]["heldout"]
                   for n1, n0, t, sh, out in transitions(traj)]
        lam, acc, _ = fit_lambda_grid(tm, samples)
        # Pilot under LEARNED-protocol semantics (in-run learning + tenant-
        # persistent rules): the SLO fill's projection must include the
        # learning the serving system will do — a no-learning pilot
        # over-projects rollbacks and over-insures (R10 fix, measured).
        pilot_rules: dict = {}
        pilot = evaluate(a, tm, gs, data[a]["train"], learn=True,
                         rules_state=pilot_rules)
        rb_est = (pilot.comp["rollback"] / pilot.rollbacks
                  if pilot.rollbacks else 0.0)
        primed = prime_rules(g, BEHAVIOR[a], data[a]["train"], rb_est,
                             pilot=pilot, slo=0.02)
        agg = evaluate(a, tm, gs, data[a]["test"], learn=False, primed=primed)
        rows.append(row(a, agg, tuple(round(x, 2) for x in lam), acc))
        rows[-1]["rb_est"] = round(rb_est)
        rows[-1]["primed"] = sum(len(v) for v in primed.values())

        # LEARNED protocol (tenant memory): onboarding-learned rules carry
        # into serving only after the tenant-level corpus EV re-price; the
        # mission's "rollback < 2% AFTER LEARNING" SLO binds on this column.
        tenant_rules = reprice_rules(g, BEHAVIOR[a], data[a]["train"], rb_est,
                                     pilot_rules)
        agg_l = evaluate(a, tm, gs, data[a]["test"], learn=True, primed=primed,
                         rules_state=tenant_rules)
        rows[-1]["sav_learned_%"] = round(100 * agg_l.savings_full(), 1)
        rows[-1]["rb_learned_%"] = round(100 * agg_l.rollback_rate(), 2)
        rows[-1]["completion_learned_%"] = round(
            100 * agg_l.completed / agg_l.steps, 1)

    hdr = (f"{'app':<20}{'steps':>6}{'sav_full%':>10}{'sav_lru8%':>10}"
           f"{'1st_pass%':>10}{'rollb%':>8}{'fetch/st':>9}{'preload%':>9}"
           f"{'expos%':>8}{'T1%':>6}{'p50µs':>8}{'p99µs':>8}")
    print("=== BACKTEST (frozen T1, AIMD runtime, safety net ON) ===")
    print(hdr)
    for r in rows:
        print(f"{r['app']:<20}{r['steps']:>6}{r['sav_full_%']:>10}"
              f"{r['sav_lru8_%']:>10}{r['first_pass_%']:>10}{r['rollback_%']:>8}"
              f"{r['fetch/step']:>9}{r['preload_cov_%']:>9}{r['exposed_%']:>8}"
              f"{r['T1%']:>6}{r['pred_p50_us']:>8}{r['pred_p99_us']:>8}")

    # aggregate (token-weighted)
    tot_jit = sum(r["steps"] for r in rows)
    agg_sav = sum(r["sav_full_%"] * r["steps"] for r in rows) / tot_jit
    agg_fp = sum(r["first_pass_%"] * r["steps"] for r in rows) / tot_jit
    agg_rb = sum(r["rollback_%"] * r["steps"] for r in rows) / tot_jit
    print(f"\nAGGREGATE (step-weighted): savings_vs_full={agg_sav:.1f}%  "
          f"first_pass={agg_fp:.1f}%  rollback={agg_rb:.2f}%")

    # learned protocol (tenant memory) — the SLO-bearing column
    print(f"{'app':<20}{'savL%':>8}{'rbL%':>8}{'complL%':>9}")
    for r in rows:
        print(f"{r['app']:<20}{r['sav_learned_%']:>8}{r['rb_learned_%']:>8}"
              f"{r['completion_learned_%']:>9}")
    agg_sav_l = sum(r["sav_learned_%"] * r["steps"] for r in rows) / tot_jit
    agg_rb_l = sum(r["rb_learned_%"] * r["steps"] for r in rows) / tot_jit
    print(f"LEARNED AGGREGATE: savings={agg_sav_l:.1f}%  rollback={agg_rb_l:.2f}%  "
          f"max_rb={max(r['rb_learned_%'] for r in rows):.2f}%")

    # ---------------- cold-start A/B ----------------
    print("\n=== COLD-START A/B (leave-one-app-out: structural prior vs none) ===")
    print(f"{'app':<20}{'cov_prior%':>11}{'cov_none%':>11}{'sav_prior%':>11}"
          f"{'sav_none%':>11}{'fp_prior%':>11}{'fp_none%':>11}")
    cs_rows = []
    for a in MAIN_APPS:
        g = GRAPHS[a]
        gs_o = GlobalStruct()          # prior from OTHER apps only
        for b in MAIN_APPS:
            if b == a:
                continue
            gb = GRAPHS[b]
            for traj in data[b]["train"][:20]:
                for n1, n0, t, sh, out in transitions(traj):
                    gs_o.observe(gb, n0, t, sh, out)
        test = [gen_trajectory(a, random.Random(SEED + 7), min_len=20, max_len=30)
                for _ in range(8)]

        tmA = TenantMarkov(g)
        tmA.seen = set(g.nodes)
        tmA.lam = [0.0, 0.0, 1.0]      # cold: structural prior only
        aggA = evaluate(a, tmA, gs_o, test, learn=False)

        tmB = TenantMarkov(g)
        tmB.seen = set(g.nodes)
        tmB.lam = [0.0, 0.0, 1.0]
        aggB = evaluate(a, tmB, GlobalStruct(), test, learn=False)  # empty prior

        nA = max(1, sum(1 for s in aggA.step_stats if s.tier != "-"))
        nB = max(1, sum(1 for s in aggB.step_stats if s.tier != "-"))
        cs = {"app": a,
              "cov_prior": round(100 * aggA.preload_covered_steps / nA, 1),
              "cov_none": round(100 * aggB.preload_covered_steps / nB, 1),
              "sav_prior": round(100 * aggA.savings_full(), 1),
              "sav_none": round(100 * aggB.savings_full(), 1),
              "fp_prior": round(100 * aggA.first_pass / aggA.steps, 1),
              "fp_none": round(100 * aggB.first_pass / aggB.steps, 1)}
        cs_rows.append(cs)
        print(f"{cs['app']:<20}{cs['cov_prior']:>11}{cs['cov_none']:>11}"
              f"{cs['sav_prior']:>11}{cs['sav_none']:>11}{cs['fp_prior']:>11}"
              f"{cs['fp_none']:>11}")

    out = {"backtest": rows, "aggregate": {
               "savings_full_%": round(agg_sav, 1),
               "first_pass_%": round(agg_fp, 1),
               "rollback_%": round(agg_rb, 2)},
           "cold_start_ab": cs_rows}
    dst = ROOT / "results"
    dst.mkdir(exist_ok=True)
    (dst / "backtest.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {dst / 'backtest.json'}")


if __name__ == "__main__":
    main()
