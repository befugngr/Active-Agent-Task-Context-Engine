#!/usr/bin/env python3
"""Forensic diagnostics — measure, don't guess.

1. Omniscient predictor ceiling per app (structural floor of savings):
   a predictor that knows the future can hold exactly `required` each step
   (atomic steps preload during the previous window, same token count).
2. Rollback forensics: every rollback's missing assets classified as
   deterministic-hash pick vs random pick, first occurrence vs repeat-after-
   learned (repeat = mechanism bug).
3. Waste decomposition (spec_pre / spec_sticky / spec_win) per app.
4. Per-rollback token cost + pool asset token sizes (EV inputs for priming).

Real runs on the exact backtest protocol (seed 42, 30/10/15, frozen T1).
Run: python3 diagnose.py
"""
from __future__ import annotations

import hashlib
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
)
from subjects.scripted import (
    GRAPHS,
    MAIN_APPS,
    BEHAVIOR,
    gen_trajectory,
)
from engine import RunStats
from run_backtests import N_TRAIN, N_HELDOUT, N_TEST, SEED, transitions, merge

IDX = 6  # INDEX_TOKENS_PER_ASSET


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def fit_app(app, trajs):
    g = GRAPHS[app]
    tm = TenantMarkov(g)
    for traj in trajs:
        for n1, n0, t, sh, out in transitions(traj):
            tm.observe(n1, n0, t)
    return tm


def det_pick(app, node):
    """The deterministic per-node ad-hoc pick (agents.py hash rule)."""
    g = GRAPHS[app]
    pool = [a for a in BEHAVIOR[app].undeclared_pool if a in g.assets]
    if not pool:
        return None
    return pool[int(hashlib.sha256(node.encode()).hexdigest()[:6], 16) % len(pool)]


def ceiling(app, trajs):
    """Omniscient bound: hold exactly `required` each step."""
    g = GRAPHS[app]
    T = g.assets
    idx = len(T) * IDX
    jit = full = 0
    live = set()
    for traj in trajs:
        for s in traj:
            jit += sum(T[a].tokens for a in s.required if a in T) + idx
            live |= s.required
            full += sum(T[a].tokens for a in live)
    return 1.0 - jit / full if full else 0.0


def main():
    rng = random.Random(SEED)
    data = {}
    for a in MAIN_APPS:
        data[a] = {
            "train": [gen_trajectory(a, rng) for _ in range(N_TRAIN)],
            "heldout": [gen_trajectory(a, rng) for _ in range(N_HELDOUT)],
            "test": [gen_trajectory(a, rng) for _ in range(N_TEST)],
        }

    print(f"{'app':<20}{'ceil%':>7}{'actual%':>9}{'gap':>7}"
          f"{'rb%':>7}{'rb_mean_tok':>12}  waste/step (pre/sticky/win)"
          f"  {'core/st':>8}")
    agg = {}
    for a in MAIN_APPS:
        g = GRAPHS[a]
        tm = fit_app(a, data[a]["train"])
        cas = Cascade({a: g}, {a: tm}, GlobalStruct())
        rt = JitRuntime(cas, RefStore())
        st = RunStats()
        learned = set()          # (traj_idx, node, asset) — bug check scope
        rb_cls = {"det_first": 0, "rnd_first": 0, "repeat_bug": 0}
        rb_costs = []
        for ti, traj in enumerate(data[a]["test"]):
            before = len(st.events)
            merge(st, rt.run(a, g, traj, learn=False))
            for ev in st.events[before:]:
                if ev[1] == "RULE_LEARNED":
                    learned.add((ti, ev[2], ev[3]))
                elif ev[1] == "RB":
                    _, i, node, missing, atomic = ev
                    d = det_pick(a, node)
                    for m in missing:
                        if (ti, node, m) in learned:
                            rb_cls["repeat_bug"] += 1
                        elif m == d:
                            rb_cls["det_first"] += 1
                        else:
                            rb_cls["rnd_first"] += 1
                    if atomic:
                        rb_costs.append(st.comp["rollback"] /
                                        max(1, st.rollbacks))
        n = st.steps
        ceil_pct = 100 * ceiling(a, data[a]["test"])
        act_pct = 100 * st.savings_full()
        c = st.comp
        print(f"{a:<20}{ceil_pct:>7.1f}{act_pct:>9.1f}{ceil_pct-act_pct:>7.1f}"
              f"{100*st.rollback_rate():>7.2f}{(c['rollback']/st.rollbacks if st.rollbacks else 0):>12.0f}"
              f"  {c['spec_pre']/n:>7.0f}/{c['spec_sticky']/n:>6.0f}/{c['spec_win']/n:>6.0f}"
              f"  {c['core']/n:>8.0f}"
              f"   rb[det1st={rb_cls['det_first']} rnd1st={rb_cls['rnd_first']}"
              f" REPEAT={rb_cls['repeat_bug']}]")
        agg[a] = {"ceil": ceil_pct, "act": act_pct, "rb": rb_cls}

    print("\n--- pool asset token sizes (real, from mesh) + per-node det picks ---")
    for a in MAIN_APPS:
        b = BEHAVIOR[a]
        g = GRAPHS[a]
        pool = [x for x in b.undeclared_pool if x in g.assets]
        if not pool:
            continue
        sizes = {x: g.assets[x].tokens for x in pool}
        dets = sorted({det_pick(a, n) for n in g.nodes if det_pick(a, n)})
        print(f"{a:<20} pool={sizes}  det_picks={dets}")

    # per-node ad-hoc empirical rates from TRAIN (priming EV inputs)
    print("\n--- train ad-hoc evidence per (node, asset) [rate among visits] ---")
    for a in MAIN_APPS:
        b = BEHAVIOR[a]
        g = GRAPHS[a]
        pool = [x for x in b.undeclared_pool if x in g.assets]
        if not pool or b.undeclared_p == 0:
            continue
        visits, adhoc = {}, {}
        for traj in data[a]["train"]:
            for s in traj:
                visits[s.node] = visits.get(s.node, 0) + 1
                for x in pool:
                    if s.node in visits and x in s.required \
                            and x not in g.closure_assets(s.node) \
                            and x not in (d for d, _ in b.sticky.get(s.node, ())):
                        adhoc.setdefault(s.node, {}).setdefault(x, 0)
        # count properly: asset needed beyond closure/sticky at node
        adhoc = {}
        for traj in data[a]["train"]:
            for s in traj:
                sticky_a = {d for d, _ in b.sticky.get(s.node, ())}
                extra = s.required - g.closure_assets(s.node) - sticky_a
                for x in extra:
                    adhoc.setdefault(s.node, {}).setdefault(x, 0)
                    adhoc[s.node][x] += 1
        lines = []
        for nd, cnts in sorted(adhoc.items()):
            v = visits.get(nd, 0)
            top = max(cnts.items(), key=lambda kv: kv[1])
            lines.append(f"{nd}:{top[0]}x{top[1]}({100*top[1]/max(1,v):.0f}%)")
        print(f"{a:<20} visits/node avg={sum(visits.values())/max(1,len(visits)):.0f}  "
              f"top_adhoc: {' '.join(lines[:6])}")


if __name__ == "__main__":
    main()
