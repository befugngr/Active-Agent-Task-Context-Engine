"""Prediction cascade: T0 -> T1, with T2 as an injected model prior.

T0  deterministic mesh lookups (guaranteed recall, ~µs)
T1  per-tenant hierarchical Markov, hard-gated to graph successors
T2  AI-model fallback — NOT called inline. The runtime fires it
    asynchronously during the previous step's tool window (EV-gated; see
    runtime.py) and feeds the harvested ranking back as `model_prior`.
    When T1 abstains and a fresh model prior exists for this junction, the
    prior wins (hard-gated to valid successors). This keeps the synchronous
    prediction path deterministic and microsecond-fast while the model call
    hides in the tool window — the production latency story, not a bench
    trick.

Every call is timed with perf_counter_ns; tier penetration is counted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Prediction:
    tier: str                       # "T0" | "T1" | "T2"
    nodes: list                     # ranked [(node, p, lb)]
    assets: set                     # narrowed prefetch set (mass-target prefix)
    abstain: bool
    t_ns: int
    note: str = ""


class Cascade:
    def __init__(self, meshes, tenant_markovs, global_struct):
        self.meshes = meshes                    # tenant -> AppGraph
        self.tms = tenant_markovs               # tenant -> TenantMarkov
        self.gs = global_struct                 # shared structural chain
        self.tier_counts = {"T0": 0, "T1": 0, "T2": 0, "T2_abstained": 0}

    def predict(self, tenant, n1, n0, shape, outcome,
                mass_target=0.95, preload_policy="all",
                model_prior=None) -> Prediction:
        """model_prior: [(node, p)] harvested from the async T2 prefetch of
        the PREVIOUS step's tool window, if it was fired for this junction
        and completed in time. None = no model in play this step."""
        t_start = time.perf_counter_ns()
        g = self.meshes[tenant]
        tm = self.tms.get(tenant)
        sp = self.gs.prior(g, n0, shape, outcome)

        if tm is not None and n0 in tm.seen:
            pred = tm.predict(n1, n0, sp)
            if not pred.abstain and pred.nodes:
                self.tier_counts["T1"] += 1
                return Prediction("T1", pred.nodes,
                                  self._narrow(g, pred.nodes, mass_target,
                                               atomic_only=preload_policy == "atomic"),
                                  False, time.perf_counter_ns() - t_start)

            # ---- T2: prefetched AI-model prior (async, already complete) ----
            if model_prior:
                succ = set(g.successors(n0))
                nodes = [(t, p, 0.0) for t, p in model_prior if t in succ]
                if nodes:
                    self.tier_counts["T2"] += 1
                    return Prediction(
                        "T2", nodes,
                        self._narrow(g, nodes, 0.95,
                                     atomic_only=preload_policy == "atomic"),
                        False, time.perf_counter_ns() - t_start)
            self.tier_counts["T2_abstained"] += 1

        # T0 conservative fallback: assets of all ranked successors — recall
        # 100%. Under the atomic-only policy only atomic successors are
        # preloaded (non-atomic misses are served by demand paging at equal
        # token cost when needed and zero cost when not).
        self.tier_counts["T0"] += 1
        succ = g.successors(n0)
        ranked = [(t, 1.0 / len(succ), 0.0) for t in succ] if succ else []
        return Prediction("T0", ranked,
                          g.reachable_assets(n0, k=2)
                          if preload_policy != "atomic"
                          else self._narrow(g, ranked, 0.95, atomic_only=True),
                          True,
                          time.perf_counter_ns() - t_start,
                          note="abstain" if tm is None else "low-confidence")

    @staticmethod
    def _narrow(g, ranked, mass_target, p_floor=0.15, atomic_only=False) -> set:
        """Preload set = union of ranked successors' closures within the mass
        target. PRUNE rules (hard):
        - successors below p_floor are never preloaded (waste control); the
          top successor is always considered;
        - atomic_only: ONLY atomic successors contribute closures. A miss on a
          non-atomic step costs a demand fetch (equal tokens when needed, zero
          when not); a miss on an atomic step costs a rollback (2x context).
          Preload is therefore insurance priced only for atomic next-steps.
        - prompt-kind assets (system-prompt sections) ride along ONLY for the
          TOP-ranked successor (i==0). Sections are generation-critical at the
          step they serve; for a non-top successor that slice is pure
          speculation — measured on unseen agents as the dominant slice waste
          (e.g. held 9 needing 5). Physical insurance is unchanged.
        Mass accumulates over included successors only, so a wide mass target
        cannot balloon the preload set beyond the atomic closures."""
        out, cum = set(), 0.0
        for i, (t, p, _) in enumerate(ranked):
            if i > 0 and p < p_floor:
                break
            if not atomic_only or g.nodes[t].atomic:
                cl = g.closure_assets(t)
                if atomic_only and i > 0:
                    cl = {a for a in cl if g.assets[a].kind != "prompt"}
                out |= cl
                cum += p
            if cum >= mass_target:
                break
        return out
