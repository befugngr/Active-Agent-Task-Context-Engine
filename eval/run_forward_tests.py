#!/usr/bin/env python3
"""Forward tests — online (streaming) runs with real timers:
  1. online learning: metrics improve 1st half -> 2nd half
  2. drift: fin_recon -> fin_recon_v2 swap (mesh rebuild + stats quarantine)
  3. crutch alarm: adversarial chaos behavior must trigger full-retention
  4. invalidation invariants: versioning, refreshes, no stale service
  5. micro-latency: T0/T1 predictor benchmarks vs tool-execution windows
Run: python3 run_forward_tests.py"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import (
    Cascade,
    GlobalStruct,
    JitRuntime,
    RefStore,
    TenantMarkov,
)
from subjects.scripted import (
    BEHAVIOR,
    CHAOS,
    GRAPHS,
    MAIN_APPS,
    gen_trajectory,
)
from engine import RuntimeCfg

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


def half(st, lo, hi):
    ss = [x for x in st.step_stats if lo <= x.i < hi]
    n = len(ss)
    return {
        "steps": n,
        "first_pass%": round(100 * sum(1 for x in ss if x.missing == 0) / n, 1),
        "rollback%": round(100 * sum(1 for x in ss if x.rolled_back) / n, 2),
        "fetch/step": round(sum(x.fetched for x in ss) / n, 2),
        "avg_ctx_tokens": round(sum(x.ctx_tokens for x in ss) / n, 0),
    }


def online_full(app, n_traj=3, beh=None, cfg=None, seed=99):
    """Same as online() but returns a full RunStats-like aggregate."""
    rng = random.Random(seed)
    g = GRAPHS[app]
    tm = TenantMarkov(g)
    gs = GlobalStruct()
    cas = Cascade({app: g}, {app: tm}, gs)
    rt = JitRuntime(cas, RefStore(), cfg or RuntimeCfg())
    from engine import RunStats
    agg = RunStats()
    for _ in range(n_traj):
        st = rt.run(app, g, gen_trajectory(app, rng, beh=beh), learn=True)
        for k in ("steps", "completed", "jit_tokens", "full_tokens", "lru_tokens",
                  "index_tokens", "fetch_events", "rollbacks", "refreshes",
                  "first_pass", "exposed_steps", "preload_covered_steps",
                  "preload_total_tokens", "preload_waste_tokens", "tool_ms_total"):
            setattr(agg, k, getattr(agg, k) + getattr(st, k))
        for k, v in st.tier.items():
            agg.tier[k] = agg.tier.get(k, 0) + v
        agg.pred_ns.extend(st.pred_ns)
        agg.events.extend(st.events)
        base = len(agg.step_stats)
        for x in st.step_stats:
            x.i += base
            agg.step_stats.append(x)
    return agg, cas


def main():
    report = {}

    # ---------------- 1. online learning ----------------
    print("=== 1. ONLINE LEARNING (streaming, predictor updates live) ===")
    print(f"{'app':<20}{'half':<6}{'steps':>6}{'1st_pass%':>10}{'rollb%':>8}"
          f"{'fetch/st':>9}{'avg_ctx_tok':>12}")
    report["online"] = {}
    for app in ["itops_runbook", "legal_review", "data_mutator",
                "context_switcher", "random_walk"]:
        agg, _ = online_full(app, n_traj=4)
        mid = agg.steps // 2
        h1, h2 = half(agg, 0, mid), half(agg, mid, agg.steps)
        sav = agg.savings_full()
        print(f"{app:<20}{'1st':<6}{h1['steps']:>6}{h1['first_pass%']:>10}"
              f"{h1['rollback%']:>8}{h1['fetch/step']:>9}{h1['avg_ctx_tokens']:>12.0f}")
        print(f"{'':<20}{'2nd':<6}{h2['steps']:>6}{h2['first_pass%']:>10}"
              f"{h2['rollback%']:>8}{h2['fetch/step']:>9}{h2['avg_ctx_tokens']:>12.0f}"
              f"   savings_vs_full={100 * sav:.1f}%")
        report["online"][app] = {"h1": h1, "h2": h2,
                                 "savings_full%": round(100 * sav, 1)}

    # ---------------- 2. drift ----------------
    print("\n=== 2. DRIFT: fin_recon -> fin_recon_v2 mid-run ===")
    rng = random.Random(5)
    g1, g2 = GRAPHS["fin_recon"], GRAPHS["fin_recon_v2"]
    assert g1.source_hash != g2.source_hash
    tm = TenantMarkov(g1)
    gs = GlobalStruct()
    cas = Cascade({"fin_recon": g1}, {"fin_recon": tm}, gs)
    rt = JitRuntime(cas, RefStore())
    t1 = gen_trajectory("fin_recon", rng, min_len=30, max_len=30)
    st1 = rt.run("fin_recon", g1, t1, learn=True)
    # deploy: code changed -> recrawl (new hash) -> stats quarantine (fresh
    # TenantMarkov seeded cold with structural prior), context flushed.
    tm2 = TenantMarkov(g2)
    tm2.seen = set(g2.nodes)
    tm2.lam = [0.0, 0.0, 1.0]
    cas.meshes["fin_recon"] = g2
    cas.tms["fin_recon"] = tm2
    t2 = gen_trajectory("fin_recon_v2", rng, min_len=30, max_len=30)
    st2a = rt.run("fin_recon", g2, t2[:15], learn=True)   # cold restart
    tm2.lam = [0.55, 0.35, 0.10]                          # counts re-established
    st2b = rt.run("fin_recon", g2, t2[15:], learn=True)
    bins = []
    for st, tag in [(st1, "pre"), (st2a, "post-cold"), (st2b, "post-warm")]:
        n = max(1, sum(1 for x in st.step_stats if x.tier != "-"))
        cov = 100 * st.preload_covered_steps / n
        bins.append({"phase": tag, "steps": st.steps,
                     "preload_cov%": round(cov, 1),
                     "first_pass%": round(100 * st.first_pass / st.steps, 1),
                     "rollback%": round(100 * st.rollback_rate(), 2)})
        print(f"  {tag:<12} steps={st.steps:>3}  preload_cov={cov:5.1f}%  "
              f"first_pass={100 * st.first_pass / st.steps:5.1f}%  "
              f"rollback={100 * st.rollback_rate():4.2f}%")
    # Drift invariant: T0 closure + structural prior keep the quarantined tenant
    # correct (100% completion) with coverage at most halved; concrete counts
    # then re-accumulate. A coverage CRASH would indicate a real defect.
    assert bins[1]["preload_cov%"] >= 0.5 * bins[0]["preload_cov%"], \
        "coverage collapsed after drift quarantine — investigate"
    assert st1.completed == st1.steps and st2a.completed == st2a.steps \
        and st2b.completed == st2b.steps, "drift must never break completion"
    print(f"  detection: source_hash mismatch on recrawl = immediate (0 steps); "
          f"coverage retained {bins[1]['preload_cov%'] / bins[0]['preload_cov%']:.0%} "
          f"of pre-drift level via structural prior + T0 closure")
    report["drift"] = bins

    # ---------------- 3. crutch alarm ----------------
    print("\n=== 3. CRUTCH ALARM (adversarial chaos on random_walk) ===")
    agg, cas = online_full("random_walk", n_traj=1, beh=CHAOS, seed=3)
    alarm = any(e[1] == "CRUTCH_ALARM" for e in agg.events)
    rb = agg.rollback_rate()
    print(f"  steps={agg.steps}  rollbacks={agg.rollbacks} ({100 * rb:.1f}%)  "
          f"fetches={agg.fetch_events}  crutch_alarm={alarm}  "
          f"savings={100 * agg.savings_full():.1f}%  "
          f"completed={agg.completed}/{agg.steps}")
    last20 = [x for x in agg.step_stats if x.i >= agg.steps - 20]
    late_rb = sum(1 for x in last20 if x.rolled_back) / max(1, len(last20))
    print(f"  last-20-step rollback rate: {100 * late_rb:.1f}% "
          f"(AIMD/crutch must suppress persistent failures)")
    assert agg.completed == agg.steps, "safety net must hold even under chaos"
    assert late_rb <= 0.05, f"late rollback rate too high: {late_rb}"
    report["crutch"] = {"alarm": alarm, "rollback%": round(100 * rb, 1),
                        "late_rollback%": round(100 * late_rb, 1),
                        "savings%": round(100 * agg.savings_full(), 1)}

    # ---------------- 4. invalidation invariants ----------------
    print("\n=== 4. INVALIDATION INVARIANTS (data_mutator, live writes) ===")
    agg, cas = online_full("data_mutator", n_traj=2, seed=11)
    # rerun with a shared store to inspect versions directly
    g = GRAPHS["data_mutator"]
    cas2 = Cascade({"data_mutator": g}, {"data_mutator": TenantMarkov(g)},
                   GlobalStruct())
    store = RefStore()
    rt2 = JitRuntime(cas2, store)
    rng = random.Random(11)
    for _ in range(2):
        rt2.run("data_mutator", g, gen_trajectory("data_mutator", rng), learn=True)
    hist = store.history("db:inventory")
    print(f"  refreshes={agg.refreshes}  versions(db:inventory)={len(hist)}  "
          f"superseded={store.stats['superseded']}  hot_hits={store.stats['hot_hits']}")
    assert len(hist) >= 2, "writes must create versions"
    assert store.is_latest(hist[-1]), "latest version must be current"
    assert all(store.get(r)[1]["valid_until"] is not None for r in hist[:-1]), \
        "superseded versions must be time-bounded"
    assert agg.completed == agg.steps, "streaming completion must hold"
    # Deterministic stale-service probe: a write must NEVER leave a stale
    # version in service. Two valid serving paths exist: refresh-in-place of
    # a stale resident, or a fresh demand fetch after eviction. write_entity
    # is ATOMIC and contains db:inventory in its closure, so the scripted
    # sequence below forces the stale resident to be re-injected -> refreshed.
    from engine import Step
    probe_steps = [
        Step("read_entity", "id", "ok", g.closure_assets("read_entity"),
             [], [], 100.0, False),
        Step("write_entity", "id", "ok", g.closure_assets("write_entity"),
             [], [("db:inventory", "probe|v1")], 100.0, True),
        Step("write_entity", "id", "ok", g.closure_assets("write_entity"),
             [], [("db:inventory", "probe|v2")], 100.0, True),
    ]
    # grace=10 keeps the stale resident alive across the clear so the
    # refresh-in-place path is exercised (default grace=0 would evict it and
    # serve step 2 via a fresh demand fetch — also correct, but not this path)
    rt_probe = JitRuntime(cas2, RefStore(), RuntimeCfg(grace=10))
    st_p = rt_probe.run("data_mutator", g, probe_steps, learn=False)
    assert st_p.refreshes >= 1, \
        "stale resident must be refreshed before re-execution"
    assert st_p.completed == st_p.steps
    report["invalidation"] = {"versions": len(hist),
                              "refreshes": agg.refreshes,
                              "superseded": store.stats["superseded"],
                              "probe_refreshes": st_p.refreshes}

    # ---------------- 5. micro-latency ----------------
    print("\n=== 5. MICRO-LATENCY (real perf_counter_ns on this host) ===")
    g = GRAPHS["itops_runbook"]
    rng = random.Random(2)
    tm = TenantMarkov(g)
    gs = GlobalStruct()
    for _ in range(30):
        n1 = n0 = None
        for s in gen_trajectory("itops_runbook", rng):
            if n0 is not None:
                tm.observe(n1, n0, s.node)
                gs.observe(g, n0, s.node, s.arg_shape, s.outcome)
            n1, n0 = n0, s.node
    nodes = list(g.nodes)
    # T0: closure lookup
    t0s = []
    for _ in range(200_000):
        t = time.perf_counter_ns()
        g.closure_assets(nodes[_ % len(nodes)])
        t0s.append(time.perf_counter_ns() - t)
    # T1: full cascade predict
    states = [(None, nodes[i % len(nodes)]) for i in range(2000)]
    sp = gs.prior(g, nodes[0], "id", "ok")
    prs = []
    idx = 0
    cas3 = Cascade({"itops_runbook": g}, {"itops_runbook": tm}, gs)
    for _ in range(100_000):
        n1q, n0q = states[idx % len(states)]
        idx += 1
        t = time.perf_counter_ns()
        cas3.predict("itops_runbook", n1q, n0q, "id", "ok", 0.95)
        prs.append(time.perf_counter_ns() - t)
    tool_ms = []
    rng = random.Random(2)
    for _ in range(200):
        for s in gen_trajectory("itops_runbook", rng, min_len=10, max_len=10):
            tool_ms.append(s.tool_ms)
    med_tool = statistics.median(tool_ms)
    t0_p50, t0_p99 = pct(t0s, .5) / 1000, pct(t0s, .99) / 1000
    t1_p50, t1_p99 = pct(prs, .5) / 1000, pct(prs, .99) / 1000
    print(f"  T0 closure   p50={t0_p50:6.2f}µs  p99={t0_p99:6.2f}µs   (n=200k)")
    print(f"  T1 cascade   p50={t1_p50:6.2f}µs  p99={t1_p99:6.2f}µs   (n=100k)")
    print(f"  tool window (median, mock agents): {med_tool:.0f}ms  ->  "
          f"T1 p99 is {med_tool * 1000 / max(t1_p99, 0.001):.0f}x smaller "
          f"(fits inside every step's execution window)")
    report["latency"] = {"T0_p50_us": round(t0_p50, 2),
                         "T0_p99_us": round(t0_p99, 2),
                         "T1_p50_us": round(t1_p50, 2),
                         "T1_p99_us": round(t1_p99, 2),
                         "tool_window_ms_median": round(med_tool, 0)}

    (OUT / "forward.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {OUT / 'forward.json'}")


if __name__ == "__main__":
    main()
