#!/usr/bin/env python3
"""A/B isolation: preload policy x priming, per app, on the exact backtest
protocol. Variants:
  A = policy "all",     no priming   (R8 baseline behavior)
  B = policy "atomic",  no priming
  C = policy "atomic",  EV-gated priming
Real runs, seed 42, frozen T1, learn=False. Run: python3 ab_policy.py
"""
from __future__ import annotations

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
)
from subjects.scripted import (
    BEHAVIOR,
    GRAPHS,
    MAIN_APPS,
    gen_trajectory,
)
from engine import RuntimeCfg, RunStats
from run_backtests import N_TRAIN, N_HELDOUT, N_TEST, SEED, transitions, merge


def run_variant(app, tm, gs, trajs, policy, primed):
    g = GRAPHS[app]
    cas = Cascade({app: g}, {app: tm}, gs)
    rt = JitRuntime(cas, RefStore(), RuntimeCfg(preload_policy=policy))
    agg = RunStats()
    for traj in trajs:
        merge(agg, rt.run(app, g, traj, learn=False, primed_rules=primed))
    return agg


def main():
    rng = random.Random(SEED)
    data = {}
    for a in MAIN_APPS:
        data[a] = {
            "train": [gen_trajectory(a, rng) for _ in range(N_TRAIN)],
            "heldout": [gen_trajectory(a, rng) for _ in range(N_HELDOUT)],
            "test": [gen_trajectory(a, rng) for _ in range(N_TEST)],
        }

    hdr = (f"{'app':<20}{'A_sav%':>8}{'B_sav%':>8}{'C_sav%':>8}"
           f"{'A_rb%':>7}{'B_rb%':>7}{'C_rb%':>7}"
           f"{'B_fetch':>8}{'C_fetch':>8}  {'primed':>6}")
    print(hdr)
    tot = {"A": 0.0, "B": 0.0, "C": 0.0}
    steps_tot = 0
    agg_tok = {"A": [0, 0], "B": [0, 0], "C": [0, 0]}
    for a in MAIN_APPS:
        g = GRAPHS[a]
        tm = TenantMarkov(g)
        for traj in data[a]["train"]:
            for n1, n0, t, sh, out in transitions(traj):
                tm.observe(n1, n0, t)
        gs = GlobalStruct()
        samples = [(n1, n0, t, gs.prior(g, n0, sh, out))
                   for traj in data[a]["heldout"]
                   for n1, n0, t, sh, out in transitions(traj)]
        fit_lambda_grid(tm, samples)

        A = run_variant(a, tm, gs, data[a]["test"], "all", None)
        B = run_variant(a, tm, gs, data[a]["test"], "atomic", None)
        pilot_rb = (B.comp["rollback"] / B.rollbacks) if B.rollbacks else 0.0
        primed = prime_rules(g, BEHAVIOR[a], data[a]["train"], pilot_rb)
        C = run_variant(a, tm, gs, data[a]["test"], "atomic", primed)
        np_ = sum(len(v) for v in primed.values())
        print(f"{a:<20}{100*A.savings_full():>8.1f}{100*B.savings_full():>8.1f}"
              f"{100*C.savings_full():>8.1f}"
              f"{100*A.rollback_rate():>7.2f}{100*B.rollback_rate():>7.2f}"
              f"{100*C.rollback_rate():>7.2f}"
              f"{B.fetch_events/B.steps:>8.2f}{C.fetch_events/C.steps:>8.2f}"
              f"  {np_:>6}")
        for tag, st in (("A", A), ("B", B), ("C", C)):
            agg_tok[tag][0] += st.jit_tokens
            agg_tok[tag][1] += st.full_tokens
    print("\nAGGREGATE savings: A=%.1f%%  B=%.1f%%  C=%.1f%%" % tuple(
        100 * (1 - j / f) for j, f in agg_tok.values()))


if __name__ == "__main__":
    main()
