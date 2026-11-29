"""T1 — Hierarchical Markov predictor with Beta credible gates.

Levels (backoff):
  L2 exact context: (prev2, prev1) -> next        [order-2]
  L1 node level:    (prev1) -> next               [order-1]
  L0 global structural prior (cross-tenant, privacy-safe: structural signatures
     only — asset-kind tuples, arg shapes, outcomes — never tenant-local names).

HARD GATE: predictions are restricted to graph successors from the T0 mesh —
the predictor can never name an off-graph node. Abstains (falls back to T0
conservative closure) when the credible lower bound is starved.

Latency: pure dict arithmetic, measured by callers with perf_counter_ns.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def beta_lb(p: float, n: int, z: float = 1.28) -> float:
    """One-sided ~90% lower credible bound of a Beta posterior (normal approx).
    Returns 0.0 when evidence is starved (n < 4) — forces abstain/backoff."""
    if n < 4 or p <= 0.0:
        return 0.0
    sd = math.sqrt(p * (1.0 - p) / (n + 2.0))
    return max(0.0, p - z * sd)


@dataclass
class Pred:
    nodes: list = field(default_factory=list)   # [(node, p, lb)] descending by p
    mass: float = 0.0                            # total covered probability mass
    abstain: bool = True


class TenantMarkov:
    """Per-tenant concrete transition counts (two vocabularies: concrete here,
    structural in GlobalStruct — concrete names never leave the tenant)."""

    def __init__(self, graph, lam=(0.55, 0.35, 0.10)):
        self.g = graph
        self.lam = list(lam)                     # (L2, L1, L0-structural)
        self.c2: dict = {}                       # (n1, n0) -> {t: count}
        self.c2t: dict = {}                      # (n1, n0) -> total
        self.c1: dict = {}                       # n0 -> {t: count}
        self.c1t: dict = {}                      # n0 -> total
        self.seen: set = set()

    def observe(self, n1, n0, t):
        self.seen.add(n0)
        k2 = (n1, n0)
        d = self.c2.setdefault(k2, {})
        d[t] = d.get(t, 0) + 1
        self.c2t[k2] = self.c2t.get(k2, 0) + 1
        d1 = self.c1.setdefault(n0, {})
        d1[t] = d1.get(t, 0) + 1
        self.c1t[n0] = self.c1t.get(n0, 0) + 1

    def predict(self, n1, n0, struct_prior: dict) -> Pred:
        succ = self.g.successors(n0)
        if not succ:
            return Pred([], 0.0, True)
        c1, t1 = self.c1.get(n0, {}), self.c1t.get(n0, 0)
        c2, t2 = ({}, 0)
        if n1 is not None:
            c2, t2 = self.c2.get((n1, n0), {}), self.c2t.get((n1, n0), 0)
        # HARD GATE: starved evidence with no cross-tenant prior -> clean abstain
        if t1 == 0 and not struct_prior:
            return Pred([], 0.0, True)
        l2, l1, l0 = self.lam
        uniform = 1.0 / len(succ)
        scores: dict = {}
        lbs: dict = {}
        for t in succ:
            p2 = (c2.get(t, 0) / t2) if t2 >= 3 else 0.0
            p1 = (c1.get(t, 0) / t1) if t1 > 0 else 0.0
            p0 = struct_prior.get(self.g.nodes[t].struct, uniform * 0.5)
            scores[t] = l2 * p2 + l1 * p1 + l0 * p0
            if t2 >= 3 and c2.get(t, 0) > 0:
                lbs[t] = beta_lb(c2[t] / t2, t2)
            elif t1 > 0 and c1.get(t, 0) > 0:
                lbs[t] = beta_lb(c1[t] / t1, t1)
            else:
                lbs[t] = 0.0
        ranked = sorted(succ, key=lambda t: scores[t], reverse=True)
        nodes = [(t, scores[t], lbs[t]) for t in ranked if scores[t] > 1e-9]
        if not nodes:
            return Pred([], 0.0, True)
        mass = sum(p for _, p, _ in nodes)
        # Beta-gate abstain — UNLESS a cross-tenant structural prior exists
        # (cold start: the prior is real evidence transferred from other tenants).
        abstain = max(lb for _, _, lb in nodes) < 0.15 and not struct_prior
        return Pred(nodes, mass, abstain)


class GlobalStruct:
    """Cross-tenant structural chain: (struct(n0), arg_shape, outcome) ->
    distribution over struct(next). Privacy: structural types only."""

    def __init__(self):
        self.c: dict = {}
        self.t: dict = {}

    def observe(self, graph, n0, t, shape, outcome):
        k = (graph.nodes[n0].struct, shape, outcome)
        d = self.c.setdefault(k, {})
        st = graph.nodes[t].struct
        d[st] = d.get(st, 0) + 1
        self.t[k] = self.t.get(k, 0) + 1

    def prior(self, graph, n0, shape, outcome) -> dict:
        k = (graph.nodes[n0].struct, shape, outcome)
        c, t = self.c.get(k, {}), self.t.get(k, 0)
        if t == 0:
            return {}
        return {s: v / t for s, v in c.items()}


def fit_lambda_grid(mk: TenantMarkov, samples, grid=None):
    """Fit interpolation weights on held-out samples by maximizing hit@1.
    samples: [(n1, n0, actual_next, struct_prior)]. Returns (best_lam, acc)."""
    if grid is None:
        grid = [(a, b, c) for a in (0.30, 0.45, 0.60, 0.75)
                for b in (0.20, 0.35, 0.50)
                for c in (0.05, 0.15, 0.30)
                if a + b + c <= 1.0]
    best, best_acc = tuple(mk.lam), -1.0
    orig = list(mk.lam)
    for lam in grid:
        mk.lam = list(lam)
        hits = 0
        for n1, n0, t, sp in samples:
            pr = mk.predict(n1, n0, sp)
            if pr.nodes and pr.nodes[0][0] == t:
                hits += 1
        acc = hits / max(1, len(samples))
        if acc > best_acc:
            best_acc, best = acc, lam
    mk.lam = list(best)
    return best, best_acc, orig == list(best)
