"""Scripted test subjects — SYNTHETIC, clearly labeled (subjects/, not engine/).

These are weighted-dice agents used ONLY as a cheap regression gate for the
engine (run_backtests / run_forward_tests / run_unseen_eval synthetic track).
They are NOT evidence of real-model accuracy — the real-model track lives in
eval/run_real_agent_eval.py with subjects/llm_agent.py.

Behavior specs drive trajectory generation with exact ground-truth per-step
asset requirements (required = closure(node) ∪ active-sticky ∪ undeclared
needs). All runtime/predictor/store metrics measured on these trajectories
are real executions of the ENGINE — the agent behavior itself is simulated
and labeled as such.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path

from engine.graph import crawl_all
from engine.types import Step

# The static archetypes (regression corpus). apps/ is the developer-side
# integration example set — crawled, never imported.
APPS_DIR = Path(__file__).resolve().parents[1] / "apps"


@dataclass
class Behavior:
    entry: str
    probs: dict = field(default_factory=dict)     # node -> {outcome: p}
    arg_shapes: tuple = ("id", "query", "batch", "none")
    undeclared_p: float = 0.0                      # prob of an ad-hoc need
    undeclared_pool: tuple = ()
    sticky: dict = field(default_factory=dict)     # node -> [(asset, ttl)]
    writes: dict = field(default_factory=dict)     # node -> [(entity, p)]
    tool_ms: tuple = (80, 900)
    hitl_ms: dict = field(default_factory=dict)    # node -> (lo, hi)
    min_len: int = 24
    max_len: int = 48
    restart_p: float = 0.6                         # multi-task session restart
    outcome_default: str = "ok"


BEHAVIOR: dict[str, Behavior] = {
    "itops_runbook": Behavior(
        entry="collect",
        probs={"diagnose": {"ok": 0.55, "retry": 0.30, "fail": 0.15},
               "apply_fix": {"ok": 0.80, "retry": 0.20},
               "verify": {"ok": 0.85, "fail": 0.15}},
        arg_shapes=("id", "text", "batch"),
        undeclared_p=0.06,
        undeclared_pool=("doc:runbook_pdf_full", "memory_block:env_topology"),
        writes={"apply_fix": [("db:incidents", 0.5)],
                "escalate": [("db:incidents", 0.7)],
                "close": [("db:incidents", 0.9)]},
        tool_ms=(120, 2200),
    ),
    "fin_recon": Behavior(
        entry="load",
        probs={"parse": {"ok": 0.85, "retry": 0.15},
               "match": {"matched": 0.55, "mismatch": 0.33, "error": 0.12},
               "investigate": {"resolved": 0.75, "fraud": 0.25}},
        arg_shapes=("batch", "id", "query"),
        undeclared_p=0.05,
        undeclared_pool=("api:fx_rates_api", "doc:sox_controls"),
        writes={"post": [("db:ledger", 0.9)],
                "report": [("db:recon_reports", 0.9)],
                "flag_fraud": [("db:fraud_cases", 0.8)]},
        tool_ms=(150, 1800),
    ),
    "fin_recon_v2": Behavior(  # drift variant, same shape as fin_recon
        entry="load",
        probs={"parse": {"ok": 0.85, "retry": 0.15},
               "normalize": {"ok": 0.80, "skip": 0.20},
               "match": {"matched": 0.55, "mismatch": 0.33, "error": 0.12},
               "investigate": {"resolved": 0.75, "fraud": 0.25}},
        arg_shapes=("batch", "id", "query"),
        undeclared_p=0.05,
        undeclared_pool=("api:fx_rates_api", "doc:sox_controls"),
        writes={"post": [("db:ledger", 0.9)],
                "report": [("db:recon_reports", 0.9)]},
        tool_ms=(150, 1800),
    ),
    "retail_order": Behavior(
        entry="fetch_order",
        probs={"check_stock": {"in_stock": 0.60, "backorder": 0.40},
               "wait_supplier": {"received": 0.70, "delayed": 0.30},
               "ship": {"ok": 0.90, "damaged": 0.10}},
        arg_shapes=("id", "batch"),
        undeclared_p=0.05,
        undeclared_pool=("api:carrier_tracking", "doc:return_policy"),
        writes={"ship": [("db:shipments", 0.9)],
                "refund": [("db:refunds", 0.9)],
                "restock": [("db:inventory", 0.8)]},
        tool_ms=(100, 1500),
    ),
    "health_intake": Behavior(
        entry="greet",
        probs={"triage": {"routine": 0.70, "urgent": 0.30},
               "escalate_doctor": {"approve": 0.80, "deny": 0.20}},
        arg_shapes=("id", "none"),
        sticky={"collect_history": [("memory_block:patient_prefs", 3)],
                "escalate_doctor": [("memory_block:patient_prefs", 2)]},
        undeclared_p=0.05,
        undeclared_pool=("doc:hipaa_notice",),
        writes={"order_labs": [("db:lab_orders", 0.9)]},
        hitl_ms={"escalate_doctor": (8000, 25000)},
        tool_ms=(100, 1200),
    ),
    "mfg_incident": Behavior(
        entry="sensor_alert",
        probs={"assess": {"minor": 0.92, "major": 0.08},
               "dispatch_tech": {"fixed": 0.75, "unsafe": 0.25}},
        arg_shapes=("query", "batch"),
        undeclared_p=0.04,
        undeclared_pool=("doc:safety_manual", "file:specs/equipment_manual.pdf"),
        writes={"shutdown_line": [("db:maintenance_log", 0.9)],
                "restart_line": [("db:maintenance_log", 0.9)],
                "escalate_safety": [("db:safety_incidents", 1.0)]},
        tool_ms=(80, 900),
    ),
    "legal_review": Behavior(
        entry="load_contract",
        probs={"clause_scan": {"nda": 0.40, "msa": 0.35, "dpa": 0.25},
               "summarize": {"approve": 0.80, "revise": 0.20}},
        arg_shapes=("text", "query"),
        sticky={"load_contract": [("doc:contract_full", 2)],
                "clause_scan": [("doc:contract_full", 3)]},
        undeclared_p=0.12,
        undeclared_pool=("doc:precedent_dpa", "memory_block:counsel_notes"),
        writes={"redraft": [("db:contracts", 0.6)],
                "file_opinion": [("db:legal_opinions", 0.9)]},
        tool_ms=(300, 4000),
        max_len=56,
    ),
    "supervisor_delegator": Behavior(
        entry="intake",
        probs={"route": {"research": 0.40, "code": 0.35, "data": 0.25},
               "review": {"ok": 0.85, "redo": 0.15}},
        arg_shapes=("text", "none"),
        sticky={"delegate_research": [("memory_block:handoff_summary", 2)],
                "delegate_coder": [("memory_block:handoff_summary", 2)],
                "delegate_analyst": [("memory_block:handoff_summary", 2)]},
        undeclared_p=0.06,
        undeclared_pool=("doc:style_guide", "api:jira_api"),
        tool_ms=(200, 3000),
    ),
    "random_walk": Behavior(
        entry="hub",
        probs={"hub": {"a": 0.20, "b": 0.20, "c": 0.20, "d": 0.20, "e": 0.20}},
        arg_shapes=("none", "id"),
        undeclared_p=0.05,
        undeclared_pool=("doc:doc_f", "doc:doc_g"),
        tool_ms=(50, 400),
        max_len=40,
    ),
    "context_switcher": Behavior(
        entry="a1",
        probs={n: {"continue": 0.75, "switch": 0.25}
               for n in ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4",
                         "c1", "c2", "c3", "c4")},
        arg_shapes=("text", "id"),
        undeclared_p=0.05,
        undeclared_pool=("memory_block:task_notes", "doc:ops_handbook"),
        tool_ms=(80, 700),
    ),
    "data_mutator": Behavior(
        entry="read_entity",
        probs={"compute": {"ok": 0.80, "stale": 0.20},
               "validate": {"ok": 0.70, "fail": 0.30}},
        arg_shapes=("id", "batch"),
        undeclared_p=0.15,
        undeclared_pool=("api:erp_api", "doc:data_dictionary"),
        writes={"write_entity": [("db:inventory", 1.0)]},
        tool_ms=(60, 500),
        min_len=30,
        max_len=60,
    ),
}

# Adversarial crutch-alarm probe: random_walk topology with heavy ad-hoc needs.
CHAOS = Behavior(
    entry="hub",
    probs={"hub": {"a": 0.20, "b": 0.20, "c": 0.20, "d": 0.20, "e": 0.20}},
    arg_shapes=("none", "id"),
    undeclared_p=0.35,
    undeclared_pool=("doc:doc_f", "doc:doc_g"),
    tool_ms=(50, 400),
    min_len=80,
    max_len=120,
)

# ---------------------------------------------------------------------------
# RECURRING workflows (user-specified archetypes, R12): tool order rarely
# changes, entities known at start, same records each run, rare branching.
# These are the MODELLESS sweet spot: after minimal onboarding, T0+T1 must
# serve them with ~100% first-pass, exact slices, no model calls.
# ---------------------------------------------------------------------------
REC_BEHAVIOR: dict[str, Behavior] = {
    "rec_ticket_triage": Behavior(
        entry="read_ticket",
        probs={"classify": {"general": 0.82, "billing": 0.11, "technical": 0.07},
               "set_priority": {"general": 0.82, "billing": 0.11, "technical": 0.07}},
        arg_shapes=("id", "text"),
        undeclared_p=0.02,
        undeclared_pool=("doc:support_playbook", "memory_block:customer_history"),
        writes={"route_general": [("db:tickets", 0.9)],
                "route_billing": [("db:tickets", 0.9)],
                "route_technical": [("db:tickets", 0.9)]},
        tool_ms=(120, 900), min_len=6, max_len=9, restart_p=0.9),
    "rec_invoice_processing": Behavior(
        entry="receive_pdf",
        probs={"match_po": {"matched": 0.88, "no_match": 0.12},
               "check_approval": {"approved": 0.92, "blocked": 0.08}},
        arg_shapes=("batch", "id"),
        undeclared_p=0.02,
        undeclared_pool=("doc:approval_policy",),
        writes={"post_accounting": [("db:ledger", 1.0)],
                "flag_exception": [("db:ap_exceptions", 1.0)]},
        tool_ms=(200, 1800), min_len=6, max_len=8, restart_p=0.9),
    "rec_lead_enrichment": Behavior(
        entry="new_signup",
        probs={},
        arg_shapes=("id", "query"),
        undeclared_p=0.015,
        undeclared_pool=("memory_block:icp_notes",),
        writes={"write_crm": [("db:crm_contacts", 1.0)]},
        tool_ms=(150, 1200), min_len=6, max_len=6, restart_p=0.95),
    "rec_pr_review": Behavior(
        entry="fetch_diff",
        probs={"check_missing_tests": {"clean": 0.80, "gaps": 0.20}},
        arg_shapes=("text", "id"),
        undeclared_p=0.02,
        undeclared_pool=("doc:lint_config", "doc:ci_policies"),
        writes={},
        tool_ms=(400, 3500), min_len=6, max_len=6, restart_p=0.95),
    "rec_weekly_reporting": Behavior(
        entry="query_metrics",
        probs={},
        arg_shapes=("query", "none"),
        undeclared_p=0.01,
        undeclared_pool=("doc:metric_definitions",),
        writes={},
        tool_ms=(200, 1500), min_len=5, max_len=5, restart_p=0.95),
    "rec_order_status": Behavior(
        entry="lookup_order",
        probs={},
        arg_shapes=("id",),
        sticky={"lookup_order": [("memory_block:customer_context", 2)]},
        undeclared_p=0.015,
        undeclared_pool=("doc:shipping_policy",),
        writes={},
        tool_ms=(100, 700), min_len=3, max_len=3, restart_p=0.95),
    "rec_password_reset": Behavior(
        entry="verify_identity",
        probs={"check_lock": {"unlocked": 0.90, "locked_hard": 0.10}},
        arg_shapes=("id", "none"),
        undeclared_p=0.02,
        undeclared_pool=("doc:account_policy",),
        writes={"trigger_reset": [("db:accounts", 0.5)],
                "escalate_security": [("db:security_cases", 1.0)]},
        tool_ms=(150, 1000), min_len=4, max_len=6, restart_p=0.9),
    "rec_expense_check": Behavior(
        entry="read_expenses",
        probs={"check_policy": {"clean": 0.72, "violations": 0.28}},
        arg_shapes=("batch", "id"),
        undeclared_p=0.025,
        undeclared_pool=("doc:expense_policy",),
        writes={"approve": [("db:expenses", 1.0)],
                "flag_violations": [("db:expense_flags", 0.9)]},
        tool_ms=(200, 1600), min_len=4, max_len=7, restart_p=0.9),
    "rec_pipeline_failure": Behavior(
        entry="alert_fired",
        probs={"match_error": {"known": 0.85, "unknown": 0.15}},
        arg_shapes=("id", "query"),
        sticky={"match_error": [("memory_block:known_errors", 2)]},
        undeclared_p=0.02,
        undeclared_pool=("doc:runbook_index", "doc:failure_playbook"),
        writes={"apply_fix": [("db:jobs", 1.0)],
                "post_incident": [("db:incidents", 1.0)]},
        tool_ms=(250, 2200), min_len=4, max_len=7, restart_p=0.85),
    "rec_appointment": Behavior(
        entry="check_calendar",
        probs={},
        arg_shapes=("id", "none"),
        undeclared_p=0.01,
        undeclared_pool=("memory_block:provider_prefs",),
        writes={"book": [("db:appointments", 1.0)]},
        tool_ms=(120, 900), min_len=4, max_len=4, restart_p=0.95),
}
REC_APPS = list(REC_BEHAVIOR)

GRAPHS = crawl_all(str(APPS_DIR))
MAIN_APPS = ["itops_runbook", "fin_recon", "retail_order", "health_intake",
             "mfg_incident", "legal_review", "supervisor_delegator",
             "random_walk", "context_switcher", "data_mutator"]
# the 11th vertical (IT/Ops software) is served by itops_runbook +
# rec_pr_review + rec_pipeline_failure

# gen_trajectory lookup order: REC behaviors take precedence for rec_ apps
def _behavior_for(app):
    if app in REC_BEHAVIOR:
        return REC_BEHAVIOR[app]
    return BEHAVIOR.get(app)


def gen_trajectory(app: str, rng: random.Random, beh: Behavior | None = None,
                   min_len: int | None = None, max_len: int | None = None,
                   graph=None) -> list[Step]:
    graph = graph if graph is not None else GRAPHS[app]
    b = beh or _behavior_for(app)
    if b is None:
        raise ValueError(f"gen_trajectory needs a Behavior for '{app}'")
    lo = min_len or b.min_len
    hi = max_len or b.max_len
    target = rng.randint(lo, hi)
    steps: list[Step] = []
    node = b.entry
    pending: list[tuple[str, int]] = []      # active sticky carryovers
    while len(steps) < target:
        nd = graph.nodes[node]
        required = graph.closure_assets(node)
        # sticky carryovers active this step
        carry = []
        for a, t in pending:
            required.add(a)
            if t - 1 > 0:
                carry.append((a, t - 1))
        pending = carry
        decls = []
        for a, ttl in b.sticky.get(node, ()):
            if a in graph.assets:
                pending.append((a, ttl))
                required.add(a)
                decls.append((a, ttl))
        # outcome & successor
        if nd.branch:
            outs = b.probs.get(node) or {o: 1.0 / len(nd.branch) for o in nd.branch}
            outcome = rng.choices(list(outs.keys()), weights=list(outs.values()))[0]
            succs = nd.branch.get(outcome) or nd.nxt
        else:
            outcome = b.outcome_default
            succs = nd.nxt
        # ad-hoc undeclared need: half recurring per node (learnable), half random
        if b.undeclared_p > 0 and rng.random() < b.undeclared_p:
            pool = [a for a in b.undeclared_pool if a in graph.assets]
            if pool:
                if rng.random() < 0.5:
                    k = int(hashlib.sha256(node.encode()).hexdigest()[:6], 16) % len(pool)
                else:
                    k = rng.randrange(len(pool))
                required.add(pool[k])
        writes = [(e, f"{app}|{e}|step{len(steps)}")
                  for e, p in b.writes.get(node, ()) if rng.random() < p]
        tlo, thi = b.hitl_ms.get(node, b.tool_ms)
        steps.append(Step(node, rng.choice(b.arg_shapes), outcome, required,
                          decls, writes, rng.uniform(tlo, thi), nd.atomic))
        if succs:
            node = rng.choice(succs)
        else:
            if len(steps) < lo or rng.random() < b.restart_p:
                node = b.entry
            else:
                break
    return steps
