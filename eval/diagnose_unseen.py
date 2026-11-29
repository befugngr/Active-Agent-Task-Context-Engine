#!/usr/bin/env python3
"""Forensics for unseen-agent rollback violations: reproduce the exact test
protocol for one agent and dump every RB event with its physics (node,
missing asset, atomicity, undeclared-pool membership, visit counts, EV-gate
inputs). Also dumps prompt-slice structure for the sysprompt-savings gap."""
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
    GRAPHS,
    MAIN_APPS,
    gen_trajectory,
)
from subjects.gen_unseen import generate_batch
from run_unseen_eval import N_HELDOUT, N_TRAIN, N_TEST, transitions

SEED = 20261111
TARGET = sys.argv[1] if len(sys.argv) > 1 else None
MODE = sys.argv[2] if len(sys.argv) > 2 else "rb"


def main():
    gs = GlobalStruct()
    rng_static = random.Random(42)
    for a in MAIN_APPS:
        for _ in range(N_TRAIN):
            for n1, n0, t, sh, out in transitions(gen_trajectory(a, rng_static)):
                gs.observe(GRAPHS[a], n0, t, sh, out)

    agents = generate_batch(SEED, per_industry=2,
                            out_dir=ROOT / "results" / "unseen_agents" / str(SEED))
    for agent in agents:
        if TARGET and agent.name != TARGET:
            continue
        g, beh = agent.graph, agent.beh
        trajs = {
            "train": [gen_trajectory(agent.name, random.Random(SEED + k),
                                     beh=beh, graph=g) for k in range(N_TRAIN)],
            "heldout": [gen_trajectory(agent.name,
                                       random.Random(SEED + 1000 + k),
                                       beh=beh, graph=g)
                        for k in range(N_HELDOUT)],
            "test": [gen_trajectory(agent.name, random.Random(SEED + 2000 + k),
                                    beh=beh, graph=g) for k in range(N_TEST)],
        }
        tm = TenantMarkov(g)
        for traj in trajs["train"]:
            for n1, n0, t, sh, out in transitions(traj):
                tm.observe(n1, n0, t)
        samples = [(n1, n0, t, gs.prior(g, n0, sh, out))
                   for traj in trajs["heldout"]
                   for n1, n0, t, sh, out in transitions(traj)]
        fit_lambda_grid(tm, samples)
        pilot = None
        cas = Cascade({g.name: g}, {g.name: tm}, gs)
        rt = JitRuntime(cas, RefStore())
        from engine import RunStats
        agg = RunStats()
        for traj in trajs["test"]:
            s = rt.run(g.name, g, traj, learn=False)
            agg.steps += s.steps
            agg.rollbacks += s.rollbacks
            agg.first_pass += s.first_pass
            agg.e2e_ns.extend(s.e2e_ns)
            if MODE == "rb":
                for e in s.events:
                    if e[1] == "RB":
                        node, missing, atomic = e[2], e[3], e[4]
                        nd = g.nodes[node]
                        in_pool = [a in beh.undeclared_pool for a in missing]
                        in_pool_fired_before = None
                        print(f"RB step={e[0]} node={node} atomic={atomic} "
                              f"missing={list(missing)} "
                              f"pool_hit={in_pool} "
                              f"node_closure={sorted(g.closure_assets(node))} "
                              f"probs_keys={list((beh.probs.get(node) or {}).keys())}")
            agg.step_stats.extend(s.step_stats)
            agg.events.extend(s.events)
            agg.comp = {k: agg.comp[k] + v for k, v in s.comp.items()}
            agg.jit_tokens += s.jit_tokens
            agg.full_tokens += s.full_tokens
        print(f"\n== {agent.name} ({agent.topology}) test: steps={agg.steps} "
              f"rb={agg.rollbacks} ({100*agg.rollbacks/agg.steps:.2f}%) "
              f"first_pass={100*agg.first_pass/agg.steps:.1f}%")
        if MODE == "rb":
            # how often did each (node, missing) pair occur in TRAIN?
            from collections import Counter
            train_fires = Counter()
            train_visits = Counter()
            for traj in trajs["train"]:
                pending = []
                for s in traj:
                    req_sticky = set()
                    carry = []
                    for a, t in pending:
                        req_sticky.add(a)
                        if t - 1 > 0:
                            carry.append((a, t - 1))
                    pending = carry
                    for a, ttl in beh.sticky.get(s.node, ()):
                        if a in g.assets:
                            pending.append((a, ttl))
                            req_sticky.add(a)
                    train_visits[s.node] += 1
                    for x in s.required - g.closure_assets(s.node) - req_sticky:
                        train_fires[(s.node, x)] += 1
            print("train ad-hoc fire rates (node, asset)->count/visits:")
            for k, c in sorted(train_fires.items()):
                print(f"  {k}: {c}/{train_visits[k[0]]}")
            print(f"undeclared_pool={beh.undeclared_pool} p={beh.undeclared_p:.3f}")
            print(f"atomic nodes: {[n for n in g.nodes if g.nodes[n].atomic]}")
        if MODE == "prompt":
            kinds = {a: x.kind for a, x in g.assets.items()}
            prompts = sorted(a for a, k in kinds.items() if k == "prompt")
            print(f"sections ({len(prompts)}):")
            for p in prompts:
                users = [n for n in g.nodes if p in g.closure_assets(n)]
                print(f"  {p.split(':')[-1]:<14} used_by={len(users)}/{len(g.nodes)} nodes")
            import collections
            need_per_step = collections.Counter()
            samples = {}
            for s in agg.step_stats:
                n = sum(1 for a in s.req if kinds.get(a) == "prompt")
                h = sum(1 for a in s.ctx if kinds.get(a) == "prompt")
                need_per_step[(n, h)] += 1
                if (n, h) not in samples:
                    samples[(n, h)] = s
            print("steps by (needed_sections, held_sections):",
                  dict(sorted(need_per_step.items())))
            for (n, h), s in sorted(samples.items()):
                if h - n < 2 and h < 8:
                    continue
                held = sorted(a.split(":sys:")[-1] for a in s.ctx
                              if kinds.get(a) == "prompt")
                need = sorted(a.split(":sys:")[-1] for a in s.req
                              if kinds.get(a) == "prompt")
                print(f"  sample step i={s.i} node={s.node} tier={s.tier} "
                      f"need={need} held={held}")
        if TARGET:
            break


if __name__ == "__main__":
    main()
