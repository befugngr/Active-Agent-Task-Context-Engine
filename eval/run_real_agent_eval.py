#!/usr/bin/env python3
"""REAL-MODEL eval — the anti-circularity track (R11).

A live hosted LLM plays the agent (subjects/llm_agent.py): it CHOOSES every
workflow step, so "what happens next" is decided by a real model, not by a
scripted RNG. Fresh agents (10-industry generator, fresh seed each run).

Protocol per agent (3 agents, distinct industries + branching topologies):
  Phase ONBOARD (full context, restarts to >=24 steps): the agent works real
    tasks; its choices become the tenant corpus. T1 is fit on these
    transitions; a replay pass seeds tenant rules.
  Phase TEST, per scenario (2 per agent), two arms:
    FULL arm — the agent sees ALL assets every step (baseline).
    JIT arm  — CLOSED LOOP: the agent sees only what the runtime injected;
               the real hosted model also serves as the T2 fallback router.
  Metrics: action agreement vs the FULL arm (strict task-accuracy reading),
  task completion by model's own termination, T1/T2 hit@1 on real choices,
  savings, rollback, E2E engine overhead, slice precision, T2
  fired/used/late/stale/hit1/latency, model errors.

This track is SMALL (API-bound, rate-limited): evidence about REAL model
behavior, not a large-sample benchmark. The synthetic tracks
(eval/run_unseen_eval.py) remain the statistical gates; this file answers
the question they cannot: does any of it hold when a real model decides?

Run (sliced for the API rate budget):
  python3 eval/run_real_agent_eval.py --seed S --only 0 --phase onboard
  python3 eval/run_real_agent_eval.py --seed S --only 0 --phase test --scen 0
  python3 eval/run_real_agent_eval.py --seed S --only 0 --phase test --scen 1
  ... (agents 1, 2 likewise)
  python3 eval/run_real_agent_eval.py --seed S --merge
Or unsliced (one agent at a time, no --phase).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import (Cascade, EVGate, GlobalStruct, JitRuntime,  # noqa: E402
                    RefStore, RuntimeCfg, TenantMarkov)
from engine.types import Step  # noqa: E402
from model.backends import AlwaysAbstain, OpenAICompatBackend  # noqa: E402
from subjects.gen_unseen import generate_batch  # noqa: E402
from subjects.llm_agent import LLMAgent  # noqa: E402
from subjects.scripted import GRAPHS, MAIN_APPS, gen_trajectory  # noqa: E402


class HTTPBridge:
    """Generic LLM bridge: any OpenAI-compatible endpoint behind JIT_MODEL_URL
    (vLLM, Ollama, LM Studio, hosted APIs). Exposes the same .call()
    contract LLMAgent expects; failures come back as {"ok": False} so the
    caller records an honest model error instead of crashing."""

    def __init__(self):
        base = os.environ.get("JIT_MODEL_URL", "").rstrip("/")
        if not base:
            raise SystemExit(
                "JIT_MODEL_URL is not set — point it at any OpenAI-compatible "
                "endpoint (see .env.example)")
        self.base_url = base[:-3] if base.endswith("/v1") else base
        self.api_key = os.environ.get("JIT_MODEL_KEY", "")
        self.model = os.environ.get("JIT_MODEL_NAME", "jit-selector-8b")
        self.calls = 0
        self.errors = 0

    def call(self, messages, timeout_s: float = 150.0,
             temperature: float = 0.0, max_tokens: int = 800) -> dict:
        self.calls += 1
        try:
            headers = ({"Authorization": f"Bearer {self.api_key}"}
                       if self.api_key else None)
            r = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json={"model": self.model, "messages": messages,
                      "temperature": temperature, "max_tokens": max_tokens},
                timeout=timeout_s)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            if not content:
                self.errors += 1
                return {"ok": False, "error": "empty completion"}
            return {"ok": True, "content": content}
        except Exception as e:  # network / HTTP / schema -> honest miss
            self.errors += 1
            return {"ok": False, "error": str(e)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

PROBE = False

TASKS = {
    "fin": ["End-of-day reconciliation failed with three mismatches. Work the case to resolution.",
            "A high-value transaction was flagged by the screening tool. Investigate and close the case."],
    "health": ["A new patient intake reports chest pain and a drug allergy. Triage and process the intake.",
               "Lab results came back abnormal for a follow-up patient. Handle the encounter."],
    "custops": ["A customer escalates a delayed refund ticket past SLA. Resolve the case.",
                "A VIP customer complains about a double charge. Work the ticket to closure."],
    "retail": ["Order #8841 was returned damaged. Process the return and restock.",
               "A shipment is stuck in transit with the carrier. Work the order case."],
    "legal": ["Counterparty sent an MSA with modified indemnity clauses. Review and file your position.",
              "A new NDA arrived for signature under a tight deadline. Run the review."],
    "prof": ["Quarterly deliverable is late and the client sent new data. Work the engagement.",
             "A QA review flagged inconsistencies in the draft deliverable. Resolve the findings."],
    "supply": ["An inbound container missed its port window. Re-plan the shipment.",
               "A key supplier confirmed the ASN late. Process the inbound exception."],
    "hr": ["A finalist candidate's background check flagged an issue. Process the hiring case.",
           "A requisition needs an offer drafted before the candidate loses interest. Work it."],
    "mfg": ["Line 3 stopped on a sensor fault at 02:14. Handle the incident.",
            "A quality hold was placed on batch 77. Work the disposition."],
    "realest": ["Tenant reports a leaking roof and withholds rent. Work the case.",
                "An inspection found code violations in unit 12. Process the work order."],
}
ONBOARD_TASK = ("Work through your queue of incoming cases, one step at a "
                "time, handling each to completion.")


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def transitions(traj):
    n1 = n0 = None
    for s in traj:
        if n0 is not None:
            yield n1, n0, s.node
        n1, n0 = n0, s.node


def build_static_prior() -> GlobalStruct:
    rng = random.Random(42)
    gs = GlobalStruct()
    for a in MAIN_APPS:
        for _ in range(30):
            for n1, n0, t in transitions(gen_trajectory(a, rng)):
                gs.observe(GRAPHS[a], n0, t, None, None)
    return gs


def fit_t1(graph, trajs, gs):
    tm = TenantMarkov(graph)
    for traj in trajs:
        for n1, n0, t in transitions(traj):
            tm.observe(n1, n0, t)
    return tm


def agreement(full_nodes, jit_nodes) -> dict:
    n = min(len(full_nodes), len(jit_nodes))
    if n == 0:
        return {"steps": 0, "match_%": 0.0, "prefix": 0,
                "len_full": len(full_nodes), "len_jit": len(jit_nodes)}
    matches = sum(1 for a, b in zip(full_nodes, jit_nodes) if a == b)
    prefix = 0
    for a, b in zip(full_nodes, jit_nodes):
        if a != b:
            break
        prefix += 1
    return {"steps": n, "match_%": round(100 * matches / n, 1),
            "prefix": prefix, "len_full": len(full_nodes),
            "len_jit": len(jit_nodes)}


def precision(st, graph):
    out = {}
    kinds = {a: x.kind for a, x in graph.assets.items()}
    for kind in ("prompt", "tool"):
        held = wasted = missing = 0
        for s in st.step_stats:
            hk = [a for a in s.ctx if kinds.get(a) == kind]
            held += len(hk)
            wasted += sum(1 for a in hk if a not in s.req)
            missing += sum(1 for a in s.req
                           if kinds.get(a) == kind and a not in s.ctx)
        out[kind] = {"held": held, "injected_but_unused": wasted,
                     "needed_but_missing": missing,
                     "precision_%": round(100 * (1 - wasted / held), 1)
                     if held else 100.0}
    return out


def step_to_dict(s: Step) -> dict:
    return {"node": s.node, "arg_shape": s.arg_shape, "outcome": s.outcome,
            "required": sorted(s.required), "sticky": s.sticky_decls,
            "writes": s.writes, "tool_ms": s.tool_ms, "atomic": s.atomic}


def step_from_dict(d: dict) -> Step:
    return Step(d["node"], d["arg_shape"], d["outcome"], set(d["required"]),
                [tuple(x) for x in d["sticky"]],
                [tuple(x) for x in d["writes"]], d["tool_ms"], d["atomic"])


# ---------------------------------------------------------------- phases ----
def run_onboarding(agent, bridge, gs, log):
    g = agent.graph
    onb = []
    k = 0
    while sum(len(t) for t, _ in onb) < (8 if PROBE else 24) and k < 4:
        task = (TASKS.get(agent.industry, ["Work your queue of cases."])
                [k % 2] or ONBOARD_TASK)
        a = LLMAgent(g, bridge, agent.industry_label, task,
                     max_steps=12, seed=k, window_range=agent.beh.tool_ms)
        traj = a.run_full_context()
        if traj:
            onb.append((traj, a))
        log(f"  onboarding {agent.name} s{k}: {len(traj)} steps "
            f"(stop={a.stop_reason}), {a.api_calls} calls, "
            f"errors={a.model_errors}")
        k += 1
    return onb


def run_test_scenario(agent, bridge, gs, onb_trajs, si, log):
    g, name = agent.graph, agent.name
    tm = fit_t1(g, onb_trajs, gs)
    cas0 = Cascade({name: g}, {name: tm}, gs)
    rules_state: dict = {}
    if onb_trajs:
        JitRuntime(cas0, RefStore()).run(
            name, g, onb_trajs[0], learn=True, rules_state=rules_state)

    task = TASKS.get(agent.industry, ["Work your queue of cases."])[si % 2]

    af = LLMAgent(g, bridge, agent.industry_label, task,
                  max_steps=6 if PROBE else 10, seed=100 + si,
                  window_range=agent.beh.tool_ms)
    t0 = time.perf_counter()
    traj_f = af.run_full_context()
    wall_f = time.perf_counter() - t0
    log(f"  FULL  {name} scen{si}: {len(traj_f)} steps "
        f"(stop={af.stop_reason}, {wall_f:.0f}s, errors={af.model_errors})")

    aj = LLMAgent(g, bridge, agent.industry_label, task,
                  max_steps=6 if PROBE else 10, seed=100 + si,
                  window_range=agent.beh.tool_ms)
    cas = Cascade({name: g}, {name: tm}, gs)
    backend = OpenAICompatBackend.from_config() or AlwaysAbstain()
    rt = JitRuntime(cas, RefStore(), RuntimeCfg(),
                    t2_router=backend, ev_gate=EVGate(), t2_p_hit=0.5)
    t0 = time.perf_counter()
    st = rt.run(name, g, aj.decide, learn=True,
                rules_state=dict(rules_state),
                window_fn=lambda s: s.tool_ms / 1000.0)
    rt.close()
    wall_j = time.perf_counter() - t0
    log(f"  JIT   {name} scen{si}: {st.steps} steps "
        f"(stop={aj.stop_reason}, {wall_j:.0f}s, errors={aj.model_errors}, "
        f"t2 fired={st.t2['fired']} used={st.t2['used']} "
        f"hit1={st.t2['hit1']})")

    t2l = st.t2["latency_ms"]
    return {
        "scenario": si,
        "agreement": agreement([s.node for s in traj_f],
                               [s.node for s in st.step_stats]),
        "full_arm": {"steps": len(traj_f), "stop_reason": af.stop_reason,
                     "errors": af.model_errors,
                     "dec_p50_ms": round(pct(af.decision_latencies_ms, .5)),
                     "api_calls": af.api_calls,
                     "trajectory": [step_to_dict(s) for s in traj_f]},
        "jit_arm": {
            "steps": st.steps,
            "completed_%": round(100 * st.completed / st.steps, 1)
            if st.steps else 0.0,
            "stop_reason": aj.stop_reason,
            "task_completed": aj.stop_reason in ("done", "max_steps"),
            "errors": aj.model_errors,
            "savings_full_%": round(100 * st.savings_full(), 1),
            "rollback_%": round(100 * st.rollback_rate(), 2),
            "first_pass_%": round(100 * st.first_pass / st.steps, 1)
            if st.steps else 0.0,
            "e2e_p50_us": round(pct([n / 1e3 for n in st.e2e_ns], .5), 1),
            "e2e_p99_us": round(pct([n / 1e3 for n in st.e2e_ns], .99), 1),
            "pred_top1": {k: [v[0], v[1]] for k, v in st.pred_top1.items()},
            "t2": {k: (round(pct(v, .5), 1) if k == "latency_ms" and v
                       else v) for k, v in st.t2.items()},
            "t2_lat_p50_ms": round(pct(t2l, .5)) if t2l else None,
            "t2_lat_p99_ms": round(pct(t2l, .99)) if t2l else None,
            "precision": precision(st, g),
            "sticky_used": sorted(aj.used_sticky),
            "extra_used": sorted(aj.used_extra),
        },
    }


# ---------------------------------------------------------------- summary ---
def summarize(report, out_path):
    matches, savs, rbs, e2es = [], [], [], []
    t2_agg = {"fired": 0, "used": 0, "late": 0, "stale": 0, "abstain": 0,
              "errors": 0, "hit1": 0}
    t2_lat, completions = [], []
    top1 = {"T0": [0, 0], "T1": [0, 0], "T2": [0, 0]}
    n_scen = 0
    for ag in report["agents"]:
        for sc in ag.get("scenarios", []):
            n_scen += 1
            a = sc["agreement"]
            if a["steps"]:
                matches.append(a["match_%"])
            j = sc["jit_arm"]
            completions.append(j["task_completed"])
            savs.append(j["savings_full_%"])
            rbs.append(j["rollback_%"])
            e2es.append(j["e2e_p99_us"])
            for k in t2_agg:
                t2_agg[k] += j["t2"].get(k, 0)
            if j.get("t2_lat_p50_ms"):
                t2_lat.append(j["t2_lat_p50_ms"])
            for t, v in j["pred_top1"].items():
                top1[t][0] += v[0]
                top1[t][1] += v[1]
    report["summary"] = {
        "scenarios": n_scen,
        "agreement_match_%": round(statistics.mean(matches), 1)
        if matches else None,
        "task_completion_%": round(100 * statistics.mean(completions), 1)
        if completions else None,
        "savings_%": round(statistics.mean(savs), 1) if savs else None,
        "rollback_%": round(statistics.mean(rbs), 2) if rbs else None,
        "e2e_p99_us": round(max(e2es), 1) if e2es else None,
        "t2": t2_agg,
        "t2_lat_p50_ms": round(statistics.mean(t2_lat), 1) if t2_lat else None,
        "pred_top1": {t: [v[0], v[1], round(100 * v[0] / v[1], 1)]
                      for t, v in top1.items() if v[1]},
    }
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    s = report["summary"]
    print(f"\nSUMMARY ({len(report['agents'])} agents, {n_scen} scenarios):")
    print(f"  agreement(JIT vs FULL) = {s['agreement_match_%']}%  "
          f"task_completion = {s['task_completion_%']}%")
    print(f"  savings = {s['savings_%']}%  rollback = {s['rollback_%']}%  "
          f"e2e_p99 = {s['e2e_p99_us']}us")
    print(f"  T2 (REAL hosted model): {s['t2']}  lat_p50="
          f"{s['t2_lat_p50_ms']}ms")
    print(f"  pred_top1: {s['pred_top1']}")
    print(f"Saved -> {out_path}")


def merge_records(seed, agdir):
    recs: dict[str, dict] = {}
    for f in sorted(agdir.glob(f"seed_{seed}_agent_*_onboarding.json")):
        idx = f.stem.replace(f"seed_{seed}_agent_", "").replace(
            "_onboarding", "")
        recs.setdefault(idx, {"scenarios": []})
        recs[idx].update(json.loads(f.read_text()))
    for f in sorted(agdir.glob(f"seed_{seed}_agent_*_scen_*.json")):
        stem = f.stem.replace(f"seed_{seed}_agent_", "")
        idx, si = stem.split("_scen_")
        recs.setdefault(idx, {"scenarios": []})
        recs[idx]["scenarios"].append(json.loads(f.read_text()))
    for f in sorted(agdir.glob(f"seed_{seed}_agent_*.json")):
        stem = f.stem.replace(f"seed_{seed}_agent_", "")
        if "_onboarding" in stem or "_scen" in stem:
            continue
        recs.setdefault(stem, {"scenarios": []})
        recs[stem].update(json.loads(f.read_text()))
    if not recs:
        print("no per-agent records for this seed")
        return
    for r in recs.values():
        r["scenarios"].sort(key=lambda s: s["scenario"])
    report = {"seed": seed, "probe": False,
              "agents": [recs[k] for k in sorted(recs)],
              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": None}
    summarize(report, ROOT / "results" / "real_agent_eval.json")


# ---------------------------------------------------------------- main ------
def main():
    global PROBE
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--phase", choices=["onboard", "test"], default=None)
    ap.add_argument("--scen", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    PROBE = args.probe
    seed = args.seed if args.seed is not None else int.from_bytes(
        os.urandom(4), "little")
    t_start = time.perf_counter()
    agdir = ROOT / "results" / "real_agent_eval_agents"
    agdir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_records(seed, agdir)
        return

    def log(msg):
        print(msg, flush=True)

    batch = generate_batch(seed, per_industry=1,
                           out_dir=ROOT / "results" / "real_agents" / str(seed))
    if PROBE:
        picks = [next(a for a in batch if a.industry == "fin")]
    else:
        want = ["supervisor", "switcher", "loop_retry", "hitl", "recovery",
                "fanout", "dag"]
        picks, used_ind, used_topo = [], set(), set()
        for topo in want:
            for a in batch:
                if (a.topology == topo and a.industry not in used_ind
                        and a.topology not in used_topo):
                    picks.append(a)
                    used_ind.add(a.industry)
                    used_topo.add(a.topology)
                    break
            if len(picks) == 3:
                break
        while len(picks) < 3:
            for a in batch:
                if a not in picks and a.industry not in used_ind:
                    picks.append(a)
                    used_ind.add(a.industry)
                    break

    todo = [picks[args.only]] if args.only is not None else picks
    gs = build_static_prior()
    log(f"=== REAL-MODEL EVAL  seed={seed}  picks="
        f"{[(p.name, p.topology) for p in picks]}  probe={PROBE} ===")

    # ---- phase slicing ----
    if args.phase == "onboard":
        agent = todo[0]
        log(f"ONBOARD {agent.name} ({agent.industry_label}, "
            f"topology={agent.topology}, nodes={len(agent.graph.nodes)})")
        with HTTPBridge() as bridge:
            onb = run_onboarding(agent, bridge, gs, log)
        rec = {"name": agent.name, "industry": agent.industry,
               "industry_label": agent.industry_label,
               "topology": agent.topology,
               "onboarding": {
                   "sessions": len(onb),
                   "steps": sum(len(t) for t, _ in onb),
                   "api_calls": sum(a.api_calls for _, a in onb),
                   "model_errors": sum(a.model_errors for _, a in onb),
                   "dec_p50_ms": round(pct(
                       [x for _, a in onb for x in a.decision_latencies_ms],
                       .5)) or None,
                   "trajectories": [[step_to_dict(s) for s in t]
                                    for t, _ in onb]}}
        (agdir / f"seed_{seed}_agent_{args.only}_onboarding.json").write_text(
            json.dumps(rec, indent=2))
        print(f"saved onboarding for agent {args.only} "
              f"({rec['onboarding']['steps']} steps)")
        return

    if args.phase == "test":
        agent = todo[0]
        onb_path = agdir / f"seed_{seed}_agent_{args.only}_onboarding.json"
        assert onb_path.exists(), "run --phase onboard first"
        onb_rec = json.loads(onb_path.read_text())
        onb_trajs = [[step_from_dict(d) for d in tr]
                     for tr in onb_rec["onboarding"]["trajectories"]]
        scen_ids = [args.scen] if args.scen is not None else [0, 1]
        with HTTPBridge() as bridge:
            for si in scen_ids:
                log(f"TEST {agent.name} scen{si}")
                rec = run_test_scenario(agent, bridge, gs, onb_trajs, si, log)
                (agdir / f"seed_{seed}_agent_{args.only}_scen_{si}.json") \
                    .write_text(json.dumps(rec, indent=2))
                print(f"saved scen{si} for agent {args.only}")
        return

    # ---- unsliced: whole agents, one --only at a time recommended ----
    report = {"seed": seed, "probe": PROBE, "agents": [],
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with HTTPBridge() as bridge:
        for agent in todo:
            log(f"AGENT {agent.name} ({agent.industry_label}, "
                f"topology={agent.topology}, nodes={len(agent.graph.nodes)})")
            onb = run_onboarding(agent, bridge, gs, log)
            onb_trajs = [t for t, _ in onb]
            per_scen = [run_test_scenario(agent, bridge, gs, onb_trajs, si,
                                          log)
                        for si in ((0,) if PROBE else (0, 1))]
            api = sum(a.api_calls for _, a in onb)
            dec = [x for _, a in onb for x in a.decision_latencies_ms]
            rec = {"name": agent.name, "industry": agent.industry,
                   "industry_label": agent.industry_label,
                   "topology": agent.topology,
                   "onboarding": {"sessions": len(onb),
                                  "steps": sum(len(t) for t, _ in onb),
                                  "api_calls": api,
                                  "model_errors": sum(a.model_errors
                                                      for _, a in onb),
                                  "dec_p50_ms": round(pct(dec, .5))
                                  if dec else None},
                   "scenarios": per_scen}
            report["agents"].append(rec)
            if args.only is not None:
                (agdir / f"seed_{seed}_agent_{args.only}.json").write_text(
                    json.dumps(rec, indent=2))
                print("per-agent record saved; run --merge when all done")
                return
    report["wall_s"] = round(time.perf_counter() - t_start, 1)
    out_path = ROOT / "results" / ("real_agent_eval_probe.json" if PROBE
                                   else "real_agent_eval.json")
    summarize(report, out_path)


if __name__ == "__main__":
    main()
