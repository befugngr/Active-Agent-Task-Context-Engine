"""EV-gated + SLO-constrained primed rules from onboarding trajectories.

When a developer connects an agent, the platform runs the trajectory farmer
(train/) over recorded sessions. The resulting trajectories carry ground-truth
per-step requirements, from which recurring AD-HOC needs — assets the static
mesh cannot see (not in any closure) — are mined as (node, asset) statistics.

Three hard gates, all on measured quantities, nothing hand-tuned:

1. EV gate (token economics, atomic nodes only — a non-atomic miss is a
   demand fetch at exactly the token cost of a rule injection, so priming
   there saves nothing):
     prime (node, asset) iff  benefit > cost
       benefit = P(>=1 fire per session) * rb_est      [rollback avoided]
       cost    = tok(asset) * (1 - p) * v              [injected when unneeded]
   with p = fire rate at the node, v = visits/node/session (onboarding
   corpus), rb_est = measured mean rollback token cost of a pilot run,
   tok = mesh token size. Rules inject AT VISITS ONLY (no lingering tail),
   so this cost model is exact.

1b. Same-signature family generalization (R13): an ad-hoc need OBSERVED at
   one atomic node is evidence about its STRUCTURAL SIBLINGS (nodes with the
   same structural signature — the same step physics in the same tenant).
   The family's pooled fire rate feeds the SAME EV gate; a sibling inherits
   the rule only when the family evidence opens the EV. This is the rule-
   memory analogue of the cross-tenant structural prior (T1): same idea,
   applied to tenant ad-hoc pools. Measured driver: a recurring tenant's
   branch-sibling paid a first-encounter rollback for an ad-hoc asset its
   same-signature sibling had already needed during onboarding (real 2.08%
   learned-rollback breach on rec_ticket_triage, seed 61667797).

2. SLO fill (rollback SLO, e.g. rate < 2%):
   If the pilot's measured rollback rate projects above the SLO, additional
   pairs from the pilot's REAL rollback events are primed in ascending order
   of cost-per-rollback-avoided (cheapest insurance first) until the
   projection meets the SLO. A fill pair is capped: its cost-per-avoided
   rollback must stay below 2 * rb_est (never spend more than twice the
   rollback's own token cost on insurance). If the evidence cannot reach the
   SLO within the cap, the cap wins — the remaining risk is left to in-run
   learning and the AIMD valve (no unbounded insurance spend).

Primed rules behave exactly like rules learned in-run (injected at visits,
same event stream with tag PRIMED) — they only exist before the first step.
"""
from __future__ import annotations

from collections import Counter, defaultdict


def extract_adhoc(app_graph, behavior, trajs):
    """(node, asset) -> fire count and per-node visit counts, excluding
    closure assets and sticky-carried needs. Replicates the carry semantics
    of the trajectory generator exactly (declared ttl decays per step)."""
    g = app_graph
    visits: Counter = Counter()
    fires: dict = defaultdict(Counter)
    for traj in trajs:
        pending = []
        for s in traj:
            req_sticky = set()
            carry = []
            for a, t in pending:
                req_sticky.add(a)
                if t - 1 > 0:
                    carry.append((a, t - 1))
            pending = carry
            for a, ttl in behavior.sticky.get(s.node, ()):
                if a in g.assets:
                    pending.append((a, ttl))
                    req_sticky.add(a)
            visits[s.node] += 1
            for x in s.required - g.closure_assets(s.node) - req_sticky:
                fires[s.node][x] += 1
    return visits, fires


SLO_CAP_RB_MULT = 2.0     # insurance spend cap, in units of rb_est


def reprice_rules(app_graph, behavior, trajs, rb_est: float,
                  rules: dict) -> dict:
    """Tenant-level EV re-price of learned rules before they persist across
    sessions. Rules learned in-run under SLO-hatch pressure are emergency
    insurance; carrying them forever costs tok*(1-p)*v per session forever.
    A rule persists ONLY if it passes the same corpus EV gate as priming
    (measured driver: un-repriced carry cost up to 18pts of savings).
    rules: {node: set(assets)} — the tenant's learned state; returns the
    filtered subset that may persist."""
    g = app_graph
    pool_trajs = trajs or []
    visits, fires = extract_adhoc(g, behavior, pool_trajs)
    out: dict = {}
    for node, assets in (rules or {}).items():
        for a in assets:
            if node not in g.nodes or a not in g.assets:
                continue
            if not g.nodes[node].atomic:
                continue          # non-atomic rules are pure waste by design
            v = visits[node] / len(pool_trajs) if pool_trajs else 0.0
            if v <= 0:
                continue
            p = fires[node][a] / visits[node] if visits[node] else 0.0
            benefit = (1.0 - (1.0 - p) ** v) * rb_est
            cost = g.assets[a].tokens * (1.0 - p) * v
            if benefit > cost:
                out.setdefault(node, set()).add(a)
    return out


def prime_rules(app_graph, behavior, trajs, rb_est: float,
                pilot=None, slo: float = 0.0) -> dict:
    """EV gate + family generalization + optional SLO fill.

    pilot: a RunStats from a pilot run on held-out sessions (source of REAL
    atomic-rollback events); slo: max allowed rollback rate (fraction).
    Returns {node: set(assets)}. Rules inject AT VISITS ONLY — the cost model
    below is exact (no lingering tail)."""
    g = app_graph
    pool = {a for a in behavior.undeclared_pool if a in g.assets}
    if not pool or behavior.undeclared_p == 0 or not trajs:
        return {}
    visits, fires = extract_adhoc(g, behavior, trajs)
    if not visits:
        return {}

    def rate(node, a):
        return fires[node][a] / visits[node] if visits[node] else 0.0

    def vsess(node):
        return visits[node] / len(trajs)

    def cost(node, a, p):
        # tokens wasted per session by injecting at every visit (exact: one
        # injection per visit, no tail)
        return g.assets[a].tokens * (1.0 - p) * vsess(node)

    def v_tot_all():
        return sum(visits.values())

    primed: dict = {}

    def prime(node, a):
        primed.setdefault(node, set()).add(a)

    # ---- gate 1: EV-positive pairs -------------------------------------
    # ONLY atomic nodes. A non-atomic miss demand-fetches at exactly the
    # token cost of a rule injection, so priming there saves nothing and
    # pays (1-p)*tok waste per visit — never prime for non-atomic nodes.
    if rb_est > 0:
        for node, cnts in fires.items():
            if not g.nodes[node].atomic:
                continue
            v = vsess(node)
            if v <= 0:
                continue
            for a, k in cnts.items():
                if a not in pool:
                    continue
                p = rate(node, a)
                benefit = (1.0 - (1.0 - p) ** v) * rb_est
                if benefit > cost(node, a, p):
                    prime(node, a)

    # ---- gate 1b: same-signature family generalization -----------------
    # An ad-hoc need observed at one atomic node is evidence about its
    # structural siblings (identical asset-kind signature = same step
    # physics). Pool the family's fire rate and feed the SAME EV gate; a
    # sibling inherits the rule only when the family evidence opens the EV.
    # This is the rule-memory analogue of the cross-tenant structural prior
    # (T1): same idea, applied to tenant ad-hoc pools. Measured driver: a
    # recurring tenant's branch-sibling paid a first-encounter rollback for
    # an ad-hoc asset its same-signature sibling had already needed during
    # onboarding (real 2.08% learned-rollback breach on rec_ticket_triage,
    # seed 61667797).
    if rb_est > 0:
        fam: defaultdict = defaultdict(list)
        for n, nd in g.nodes.items():
            fam[nd.struct].append(n)
        for sig, nodes in fam.items():
            if len(nodes) < 2:
                continue
            atomic_nodes = [n for n in nodes if g.nodes[n].atomic]
            if len(atomic_nodes) < 2:
                continue
            fam_assets = {a for n in nodes for a in fires[n]
                          if a in pool}
            for a in fam_assets:
                # pooled family rate: P(family member needs a per visit).
                # The EV gate IS the credible discipline here (it prices the
                # waste of a wrong p; tenant re-price self-corrects later) —
                # a beta lower bound would abstain forever on exactly the
                # sparse sibling evidence this gate exists to use.
                f_tot = sum(fires[n][a] for n in nodes)
                v_tot = sum(visits[n] for n in nodes)
                if f_tot <= 0 or v_tot < 4:
                    continue
                p_fam = f_tot / v_tot
                for n in atomic_nodes:
                    if a in primed.get(n, set()) or fires[n][a] > 0:
                        continue          # own evidence already decided
                    v = vsess(n)
                    if v <= 0:
                        continue
                    benefit = (1.0 - (1.0 - p_fam) ** v) * rb_est
                    if benefit > cost(n, a, p_fam):
                        prime(n, a)

    # ---- gate 2: SLO fill from pilot rollback evidence ------------------
    # Dimension-honest pricing (R13 fix, measured): a fill pair costs
    # tok*(1-p)*v tokens PER SESSION and avoids (1-(1-p)^v) rollbacks PER
    # SESSION — the previous cap divided a per-visit cost by an observed
    # event COUNT and compared it to a per-EVENT cost (rb_est): a dimension
    # mismatch that bought insurance 3-4x dearer than the risk it priced
    # (measured: one recurring tenant's savings fell to 50.6% < 60% SLO on
    # an insurance policy whose honest per-avoidance price was 35.7k tokens
    # vs a 15.6k cap). Per-avoidance price <= 2*rb_est, ranked cheapest
    # first, projection in per-session units.
    rb_pairs: Counter = Counter()
    n_rb = n_steps = 0
    if pilot is not None and slo > 0:
        n_rb, n_steps = pilot.rollbacks, pilot.steps
        for e in pilot.events:
            if e[1] == "RB":
                node, missing = e[2], e[3]
                for a in missing:
                    if a in pool:
                        rb_pairs[(node, a)] += 1
        if n_steps and n_rb / n_steps > slo:
            n_sess = max(1, len(trajs))
            steps_per_sess = max(1.0, v_tot_all() / n_sess)
            rb_per_sess = n_rb / n_sess
            cands = []
            for (n, a), c in rb_pairs.items():
                if a in primed.get(n, set()):
                    continue
                p = rate(n, a)
                if n not in g.nodes or not g.nodes[n].atomic:
                    continue
                avoided = 1.0 - (1.0 - p) ** vsess(n) if p > 0 else 0.0
                if avoided <= 0:
                    continue
                cps = cost(n, a, p)                 # tokens per session
                cpa = cps / avoided                 # tokens per avoided RB
                cands.append((cpa, (n, a), avoided, cps))
            cands.sort()
            for cpa, (n, a), avoided, cps in cands:
                if cpa > SLO_CAP_RB_MULT * rb_est:
                    break                # insurance dearer than 2x the risk
                prime(n, a)
                rb_per_sess -= avoided
                if steps_per_sess and \
                        rb_per_sess / steps_per_sess <= slo:
                    break
    return primed
