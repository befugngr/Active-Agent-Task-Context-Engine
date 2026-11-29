"""Fresh unseen-agent generator — the anti-overfitting eval corpus (R10).

Every run emits NEW agents the engine has never seen: fresh names, graphs,
assets, behaviors, datasets. The generator writes REAL Python DSL source files
(parsed by the production AST crawler — no special-cased test paths), across
the 10 mandated industries and 10 workflow topology families (linear chains,
branching DAGs, supervisor+delegator, parallel fan-out/fan-in, retry loops,
HITL interrupt/resume, failure recovery, context switching, random-walk hubs,
state-mutating loops).

System prompt model: each agent has 6-9 prompt-section assets (role, scope,
compliance, escalation, tools policy, output format, ...). Nodes reference
only the 1-3 sections they need, so "grab only the specific parts of the
system prompt" is a measurable property: held-slice tokens vs whole-prompt
tokens, plus injected-but-unused precision.

Seed discipline: a fresh seed every run => the engine is always evaluated on
agents it has never been tuned against (no architecture change may be fitted
to a fixed benchmark). Fixed seeds are supported for regression tests only.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from subjects.scripted import Behavior
from engine.graph import crawl

# ----------------------------------------------------------------------------
# Industries (the 10 mandated verticals) with realistic asset vocabularies.
# ----------------------------------------------------------------------------
INDUSTRIES = [
    {"slug": "fin", "label": "Financial Services & Banking",
     "tool_ms": (150, 1800),
     "db": ["accounts", "transactions", "ledger", "kyc_records",
            "card_auths", "dispute_cases", "statements", "risk_scores"],
     "file": ["uploads/statement.pdf", "uploads/txn_batch.csv",
              "uploads/id_scan.png", "reports/exposure.xlsx"],
     "doc": ["aml_handbook", "kyc_policy", "basel_notes", "fraud_playbook"],
     "tool": ["parse_pdf", "fx_convert", "kyc_verify", "risk_score",
              "aml_screen", "iban_validate", "fraud_detect"],
     "api": ["swift_gateway", "credit_bureau_api", "fx_rates_api"],
     "mem": ["client_profile", "case_notes"]},
    {"slug": "health", "label": "Healthcare & Life Sciences",
     "tool_ms": (100, 1200),
     "db": ["patients", "encounters", "lab_orders", "medications",
            "allergies", "claims", "consents"],
     "file": ["uploads/intake_form.pdf", "uploads/lab_result.hl7",
              "uploads/imaging.dcm", "notes/discharge_summary.txt"],
     "doc": ["hipaa_notice", "triage_protocol", "formulary", "care_pathway"],
     "tool": ["parse_hl7", "icd10_code", "drug_interaction_check",
              "eligibility_check", "anonimize"],
     "api": ["ehr_fhir_api", "payer_api", "lab_portal_api"],
     "mem": ["patient_prefs", "care_team_notes"]},
    {"slug": "custops", "label": "Customer Operations & Support",
     "tool_ms": (60, 900),
     "db": ["tickets", "customers", "interactions", "sla_policies",
            "refunds", "kb_articles_meta"],
     "file": ["uploads/ticket_thread.eml", "uploads/screenshot.png",
              "kb/runbook_delayed_refund.md"],
     "doc": ["refund_policy", "escalation_matrix", "tone_guide"],
     "tool": ["classify_intent", "sentiment_score", "kb_search",
              "refund_issued", "ticket_merge"],
     "api": ["crm_api", "billing_api", "chat_gateway"],
     "mem": ["conversation_summary", "customer_history"]},
    {"slug": "retail", "label": "Retail & E-Commerce",
     "tool_ms": (100, 1500),
     "db": ["orders", "shipments", "inventory", "returns", "customers",
            "payouts"],
     "file": ["uploads/order_batch.csv", "uploads/label.pdf",
              "catalog/price_list.xlsx"],
     "doc": ["return_policy", "marketplace_rules", "packaging_guide"],
     "tool": ["check_stock", "print_label", "chargeback_defend",
              "price_optimize", "carrier_book"],
     "api": ["carrier_tracking", "marketplace_api", "payments_api"],
     "mem": ["seller_prefs", "case_context"]},
    {"slug": "legal", "label": "Legal & Compliance",
     "tool_ms": (300, 4000),
     "db": ["contracts", "clauses", "matters", "legal_opinions", "filings",
            "entities"],
     "file": ["uploads/contract.docx", "uploads/exhibit_b.pdf",
              "dockets/court_filing.pdf"],
     "doc": ["precedent_msa", "playbook_positions", "jurisdiction_notes",
             "gdpr_checklist"],
     "tool": ["clause_extract", "cite_check", "redline_diff",
              "compliance_flag", "doc_assemble"],
     "api": ["court_efiling_api", "docket_api"],
     "mem": ["counsel_notes", "matter_context"]},
    {"slug": "prof", "label": "Professional Services & Consulting",
     "tool_ms": (200, 2500),
     "db": ["engagements", "timesheets", "deliverables", "clients",
            "expenses", "resources"],
     "file": ["uploads/client_data.xlsx", "drafts/findings.pptx",
              "templates/sow_template.docx"],
     "doc": ["methodology_playbook", "qa_standards", "benchmark_data"],
     "tool": ["data_profile", "chart_render", "doc_assemble",
              "financial_model", "qa_review"],
     "api": ["crm_api", "erp_api"],
     "mem": ["engagement_context", "client_style"]},
    {"slug": "supply", "label": "Supply Chain & Logistics",
     "tool_ms": (120, 1600),
     "db": ["purchase_orders", "asn", "warehouse_stock", "lanes",
            "carriers", "customs_docs"],
     "file": ["uploads/asn.edi", "uploads/bol.pdf",
              "rates/freight_rates.csv"],
     "doc": ["incoterms_guide", "customs_manual", "sop_crossdock"],
     "tool": ["optimize_route", "book_carrier", "customs_classify",
              "eta_predict", "slot_book"],
     "api": ["carrier_api", "port_community_api", "fx_rates_api"],
     "mem": ["lane_notes", "exception_log"]},
    {"slug": "hr", "label": "Human Resources & Recruiting",
     "tool_ms": (100, 1300),
     "db": ["candidates", "requisitions", "interviews", "employees",
            "comp_bands", "onboarding_tasks"],
     "file": ["uploads/resume.pdf", "uploads/offer_letter.docx",
              "policies/handbook_2026.pdf"],
     "doc": ["interview_guide", "comp philosophy", "compliance_eeo"],
     "tool": ["resume_parse", "skills_match", "schedule_interview",
              "offer_draft", "bgcheck_run"],
     "api": ["ats_api", "payroll_api", "calendar_api"],
     "mem": ["candidate_notes", "panel_feedback"]},
    {"slug": "mfg", "label": "Manufacturing & Operations",
     "tool_ms": (80, 900),
     "db": ["work_orders", "maintenance_log", "equipment", "quality_holds",
            "shifts", "safety_incidents"],
     "file": ["uploads/line_sensor_log.csv", "specs/equipment_manual.pdf",
              "uploads/defect_photo.jpg"],
     "doc": ["safety_manual", "oee_methodology", "iso_9001_sop"],
     "tool": ["predict_maintenance", "schedule_slot", "root_cause_tree",
              "capa_open", "vision_inspect"],
     "api": ["mes_api", "erp_api"],
     "mem": ["line_status", "tech_notes"]},
    {"slug": "realest", "label": "Real Estate & Property Management",
     "tool_ms": (150, 2000),
     "db": ["properties", "leases", "tenants", "work_orders", "payments",
            "inspections"],
     "file": ["uploads/lease.pdf", "uploads/inspection_photos.zip",
              "statements/owner_statement.xlsx"],
     "doc": ["landlord_tenant_law", "maintenance_sla", "fair_housing_policy"],
     "tool": ["rent_roll", "maintenance_dispatch", "lease_abstraction",
              "market_comp", "escrow_reconcile"],
     "api": ["listing_api", "payments_api", "utility_api"],
     "mem": ["tenant_prefs", "property_notes"]},
]

# System-prompt section archetypes — the "specific parts" the engine must
# grab. Several (compliance, escalation, output format) are shared by many
# nodes, like a real system prompt.
SYS_SECTIONS = ["role", "scope", "tools_policy", "compliance", "escalation",
                "data_handling", "output_format", "examples", "guardrails",
                "state_rules"]

_NAME_WORDS = ["atlas", "beacon", "cipher", "delta", "ember", "falcon",
               "granite", "helix", "iris", "juniper", "kestrel", "lumen",
               "meridian", "nimbus", "onyx", "prism", "quartz", "relay",
               "summit", "talon", "ultra", "vertex", "wren", "xenon"]


@dataclass
class _Node:
    id: str
    body: list = field(default_factory=list)   # DSL source lines
    nxt: list = field(default_factory=list)
    branch: dict = field(default_factory=dict)
    atomic: bool = False
    hitl: bool = False


class _Vocab:
    """Per-agent asset pools with fresh random names (sharing happens inside
    the pool; names never repeat across agents in a batch)."""

    def __init__(self, rng: random.Random, ind: dict, tag: str):
        self.rng = rng
        self.ind = ind
        self.tag = tag
        self._pool = {}
        for kind, lo, hi in (("db", 4, 7), ("file", 2, 3), ("doc", 2, 4),
                             ("tool", 3, 6), ("api", 1, 3), ("mem", 1, 2)):
            src = ind[kind]
            n = rng.randint(lo, min(hi, len(src)))
            self._pool[kind] = rng.sample(src, n)

    def draw(self, kind: str) -> str:
        name = self.rng.choice(self._pool[kind])
        return f"{name}_{self.tag}"


class _AgentSpec:
    """Plain class (manual __init__ — a @dataclass here would overwrite it)."""

    def __init__(self):
        self.nodes: dict[str, _Node] = {}
        self.entry: str = ""
        self.sys_sections: list[str] = []       # full section ids
        self.write_nodes: list[str] = []
        self.write_assets: dict = {}            # node -> written db entity
        self.hitl_nodes: list[str] = []
        self.sticky_nodes: list[str] = []       # candidate sticky carriers


def _inject_writes(spec: _AgentSpec, vocab: _Vocab):
    """Single source of truth for write dependencies: pick the written entity
    (a real db asset of this agent), inject db_write(...) into the node body,
    record it for the Behavior — mesh, trajectory and token accounting then
    agree exactly, like the hand-written apps. The Behavior uses the crawler's
    prefixed asset id (db:<name>) so write-invalidation marks the RESIDENT
    copy stale — a raw name would silently no-op the invalidation."""
    for nid in spec.write_nodes:
        ent = vocab.draw("db")
        spec.nodes[nid].body.insert(0, f"    db_write({ent!r})")
        spec.write_assets[nid] = f"db:{ent}"


# ----------------------------------------------------------------------------
# Topology emitters. Each returns an _AgentSpec with DSL bodies attached.
# ----------------------------------------------------------------------------
# kind -> production DSL call name. The crawler (mesh.DSL) only recognizes
# the mapped names; emitting the raw kind (db(...), tool(...)) would make the
# whole physical dependency layer invisible to T0 — caught by the first real
# unseen run (first_pass 100% / rollback 0% was the smell, savings collapsed).
DSL_OF = {"db": "db_query", "file": "open_file", "tool": "call_tool",
          "doc": "use_doc", "api": "api_call", "mem": "mem_block"}


def _mk_body(rng, vocab, core, sections):
    lines = []
    for kind in core:
        lines.append(f"    {DSL_OF[kind]}({vocab.draw(kind)!r})")
    for s in sections:
        lines.append(f"    use_prompt({s!r})")
    return lines


def _topo_chain(rng, vocab, sys):
    spec = _AgentSpec()
    k = rng.randint(6, 9)
    nodes = [f"st{i}" for i in range(k)]
    cores = [["file", "db"], ["tool", "db"], ["db", "api"], ["tool", "doc"],
             ["db", "tool"], ["db"], ["tool", "db"], ["db", "mem"],
             ["db", "file"]]
    for i, nid in enumerate(nodes):
        nd = _Node(nid)
        core = [c for c in cores[i % len(cores)] if c != "api" or rng.random() < 0.4]
        nd.body = _mk_body(rng, vocab, core, _assign_sections(rng, sys))
        if i + 1 < k:
            if i == k // 2 and rng.random() < 0.7:
                nd.branch = {"ok": [nodes[i + 1]], "retry": [nid]}
            else:
                nd.nxt = [nodes[i + 1]]
        spec.nodes[nid] = nd
    spec.entry = nodes[0]
    spec.nodes[nodes[-1]].atomic = True
    spec.write_nodes = [nodes[-1]]
    return spec


def _topo_dag(rng, vocab, sys):
    spec = _AgentSpec()
    seed = "root"
    spec.nodes[seed] = _Node(seed, _mk_body(rng, vocab, ["file", "db"],
                                            _assign_sections(rng, sys)),
                             nxt=["left", "right"])
    for side in ("left", "right"):
        nid = side
        spec.nodes[nid] = _Node(nid, _mk_body(
            rng, vocab, ["tool", "db"] if side == "left" else ["db", "tool"],
            _assign_sections(rng, sys)), nxt=["merge"])
    spec.nodes["merge"] = _Node("merge", _mk_body(
        rng, vocab, ["db", "tool"], _assign_sections(rng, sys)),
        branch={"ok": ["final"], "fix": ["left"]})
    spec.nodes["final"] = _Node("final", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)))
    spec.nodes["final"].atomic = True
    spec.entry = seed
    spec.write_nodes = ["final"]
    return spec


def _topo_supervisor(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["intake"] = _Node("intake", _mk_body(
        rng, vocab, ["file", "db", "mem"], _assign_sections(rng, sys)),
        nxt=["route"])
    outs = {}
    delegates = []
    for i in range(rng.randint(2, 3)):
        d = f"delegate_{i}"
        delegates.append(d)
        outs[f"t{i}"] = [d]
        spec.nodes[d] = _Node(d, _mk_body(
            rng, vocab, ["tool", "db"], _assign_sections(rng, sys)),
            nxt=["review"])
    spec.nodes["route"] = _Node("route", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)), branch=outs)
    spec.nodes["review"] = _Node("review", _mk_body(
        rng, vocab, ["db", "doc"], _assign_sections(rng, sys)),
        branch={"ok": ["done"], "redo": ["route"]})
    spec.nodes["done"] = _Node("done", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)))
    spec.nodes["done"].atomic = True
    spec.entry = "intake"
    spec.write_nodes = ["done"]
    spec.sticky_nodes = delegates
    return spec


def _topo_fanout(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["split"] = _Node("split", _mk_body(
        rng, vocab, ["file", "db"], _assign_sections(rng, sys)),
        nxt=["p0", "p1", "p2"])
    for i in range(3):
        spec.nodes[f"p{i}"] = _Node(f"p{i}", _mk_body(
            rng, vocab, ["tool", "db"], _assign_sections(rng, sys)),
            nxt=["join"])
    spec.nodes["join"] = _Node("join", _mk_body(
        rng, vocab, ["db", "tool"], _assign_sections(rng, sys)),
        branch={"ok": ["qc"], "retry": ["split"]})
    spec.nodes["qc"] = _Node("qc", _mk_body(
        rng, vocab, ["tool", "doc"], _assign_sections(rng, sys)),
        branch={"pass": ["publish"], "fix": ["join"]})
    spec.nodes["publish"] = _Node("publish", _mk_body(
        rng, vocab, ["db", "api"], _assign_sections(rng, sys)))
    spec.nodes["publish"].atomic = True
    spec.entry = "split"
    spec.write_nodes = ["publish"]
    return spec


def _topo_loop_retry(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["gather"] = _Node("gather", _mk_body(
        rng, vocab, ["file", "db"], _assign_sections(rng, sys)),
        nxt=["check"])
    spec.nodes["check"] = _Node("check", _mk_body(
        rng, vocab, ["db", "tool"], _assign_sections(rng, sys)),
        branch={"ok": ["commit"], "fail": ["fix"]})
    spec.nodes["fix"] = _Node("fix", _mk_body(
        rng, vocab, ["tool", "doc"], _assign_sections(rng, sys)),
        branch={"fixed": ["check"], "escalate": ["human"]})
    spec.nodes["human"] = _Node("human", _mk_body(
        rng, vocab, ["db", "mem"], _assign_sections(rng, sys)),
        hitl=True, nxt=["check"])
    spec.nodes["commit"] = _Node("commit", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)))
    spec.nodes["commit"].atomic = True
    spec.entry = "gather"
    spec.write_nodes = ["commit"]
    spec.hitl_nodes = ["human"]
    return spec


def _topo_hitl(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["prepare"] = _Node("prepare", _mk_body(
        rng, vocab, ["file", "db"], _assign_sections(rng, sys)),
        nxt=["auto"])
    spec.nodes["auto"] = _Node("auto", _mk_body(
        rng, vocab, ["tool", "db"], _assign_sections(rng, sys)),
        branch={"auto_ok": ["finish"], "needs_human": ["approve"]})
    spec.nodes["approve"] = _Node("approve", _mk_body(
        rng, vocab, ["doc", "mem"], _assign_sections(rng, sys)),
        hitl=True, branch={"approve": ["record"], "reject": ["prepare"]})
    spec.nodes["record"] = _Node("record", _mk_body(
        rng, vocab, ["db", "mem"], _assign_sections(rng, sys)),
        nxt=["finish"])
    spec.nodes["finish"] = _Node("finish", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)))
    spec.nodes["finish"].atomic = True
    spec.entry = "prepare"
    spec.write_nodes = ["finish"]
    spec.hitl_nodes = ["approve"]
    return spec


def _topo_recovery(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["try"] = _Node("try", _mk_body(
        rng, vocab, ["api", "db"], _assign_sections(rng, sys)),
        branch={"ok": ["finish"], "error": ["fallback"]})
    spec.nodes["fallback"] = _Node("fallback", _mk_body(
        rng, vocab, ["tool", "doc"], _assign_sections(rng, sys)),
        branch={"recovered": ["finish"], "critical": ["compensate"]})
    spec.nodes["compensate"] = _Node("compensate", _mk_body(
        rng, vocab, ["db", "api"], _assign_sections(rng, sys)),
        branch={"done": ["verify"], "recheck": ["fallback"]})
    spec.nodes["verify"] = _Node("verify", _mk_body(
        rng, vocab, ["tool", "db"], _assign_sections(rng, sys)),
        nxt=["finish"])
    # terminal commit: db only. A commit step does not read memory blocks —
    # the db+mem+atomic triple stack made its need 6/10 sections (measured
    # slice-savings ceiling ~57%, under the 60% gate regardless of engine).
    spec.nodes["finish"] = _Node("finish", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)))
    spec.nodes["finish"].atomic = True
    spec.entry = "try"
    spec.write_nodes = ["compensate", "finish"]
    return spec


def _topo_switcher(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["hub"] = _Node("hub", _mk_body(
        rng, vocab, ["db", "mem"], _assign_sections(rng, sys)),
        branch={"toA": ["a1"], "toB": ["b1"]})
    for lane in ("a", "b"):
        n = rng.randint(2, 3)
        chain = [f"{lane}{i}" for i in range(1, n + 1)]
        for i, nid in enumerate(chain):
            spec.nodes[nid] = _Node(nid, _mk_body(
                rng, vocab,
                ["tool", "db"] if lane == "a" else ["db", "tool"],
                _assign_sections(rng, sys)),
                nxt=[chain[i + 1]] if i + 1 < len(chain) else ["hub"])
        # lane checkpoint: like context_switcher's atomic lane terminals,
        # the last step before switching context cannot pause to fetch
        spec.nodes[chain[-1]].atomic = True
    spec.entry = "hub"
    spec.sticky_nodes = ["a1", "b1"]
    return spec


def _topo_hub(rng, vocab, sys):
    spec = _AgentSpec()
    outs = {}
    for i, letter in enumerate("abcde"):
        nid = f"spoke_{letter}"
        outs[letter] = [nid]
        nd = _Node(nid, _mk_body(
            rng, vocab, ["tool", "doc" if i % 2 else "db"],
            _assign_sections(rng, sys)), nxt=["hub"])
        # like random_walk's atomic spokes: 2 of 5 actions are irreversible
        nd.atomic = i in (0, 2)
        spec.nodes[nid] = nd
    spec.nodes["hub"] = _Node("hub", _mk_body(
        rng, vocab, ["db", "mem"], _assign_sections(rng, sys)), branch=outs)
    spec.entry = "hub"
    return spec


def _topo_mutator(rng, vocab, sys):
    spec = _AgentSpec()
    spec.nodes["read"] = _Node("read", _mk_body(
        rng, vocab, ["db", "api"], _assign_sections(rng, sys)),
        nxt=["compute"])
    spec.nodes["compute"] = _Node("compute", _mk_body(
        rng, vocab, ["tool", "db"], _assign_sections(rng, sys)),
        branch={"ok": ["validate"], "stale": ["read"]})
    spec.nodes["validate"] = _Node("validate", _mk_body(
        rng, vocab, ["db", "doc"], _assign_sections(rng, sys)),
        branch={"ok": ["write"], "fail": ["compute"]})
    spec.nodes["write"] = _Node("write", _mk_body(
        rng, vocab, ["db"], _assign_sections(rng, sys)), atomic=True,
        branch={"more": ["read"], "done": ["report"]})
    spec.nodes["report"] = _Node("report", _mk_body(
        rng, vocab, ["db", "file"], _assign_sections(rng, sys)), atomic=True)
    spec.entry = "read"
    spec.write_nodes = ["write"]
    return spec


def _assign_sections(rng, sys_sections):
    # Random per-node sampling is superseded by the policy pass below — real
    # system prompts are NOT uniform: a few universal sections (role,
    # guardrails) + conditional ones (tool policy on tool steps, escalation
    # on HITL steps, output format on commit steps...). Uniform assignment
    # made whole-promptneed universal and sliced nothing (measured: slice
    # savings ceiling ~50% on 8/20 agents). Emitters still pass this arg for
    # body construction; the policy pass owns the final assignment.
    return []


SECTION_SCOPES = {
    "role": "global", "guardrails": "near-global",
    "scope": "entry", "escalation": "hitl",
    "tools_policy": "tool", "data_handling": "data",
    "examples": "doc", "compliance": "api+atomic",
    "state_rules": "mem", "output_format": "commit",
}


def _apply_section_policy(spec: _AgentSpec, rng: random.Random, name: str):
    """Assign system-prompt sections by node role (the realistic model):
    one universal section (role), everything else conditional on the step's
    physics — tool policy on tool steps, escalation on HITL, output format /
    data handling on commit steps, compliance on irreversible or external-API
    steps, state rules on memory-carry steps, scope on entry. All 10 sections
    exist in the prompt; a section no rule touches is anchored to one random
    node (a real prompt always carries sections some steps need).
    Measured driver: need-concentration, not engine waste, set the old
    slice-savings ceiling (e.g. 341/426 steps needing 4 of 6 sections)."""
    sec = {s: f"sys:{name}:{s}" for s in SYS_SECTIONS}

    def have(s: str) -> bool:
        return sec[s] in spec.sys_sections

    used = set()
    nids = list(spec.nodes)
    # guardrails is near-global but NOT universal — cap at 2 nodes so rng
    # variance cannot recreate whole-prompt need (measured: 4/5 nodes on a
    # 5-node agent created a 7-section-need step = 30% slice ceiling)
    gr_nodes = set(rng.sample(nids, min(2, len(nids))))
    loads = dict.fromkeys(nids, 0)
    for nid, nd in spec.nodes.items():
        nd.body = [ln for ln in nd.body
                   if not ln.strip().startswith("use_prompt")]
        kinds = {ln.strip().split("(")[0] for ln in nd.body if "(" in ln}
        picks = []
        if have("role"):
            picks.append(sec["role"])
        if nid in gr_nodes and have("guardrails"):
            picks.append(sec["guardrails"])
        if nid == spec.entry and have("scope"):
            picks.append(sec["scope"])
        if nd.hitl and have("escalation"):
            picks.append(sec["escalation"])
        if "call_tool" in kinds and have("tools_policy"):
            picks.append(sec["tools_policy"])
        if "db_write" in kinds:
            if have("data_handling"):
                picks.append(sec["data_handling"])
            if have("output_format"):
                picks.append(sec["output_format"])
        if "use_doc" in kinds and have("examples") and rng.random() < 0.8:
            picks.append(sec["examples"])
        if (("api_call" in kinds and rng.random() < 0.5) or nd.atomic) \
                and have("compliance"):
            picks.append(sec["compliance"])
        if "mem_block" in kinds and have("state_rules") and rng.random() < 0.7:
            picks.append(sec["state_rules"])
        for p in picks:
            used.add(p)
            loads[nid] += 1
            nd.body.append(f"    use_prompt({p!r})")
    # coverage guarantee: every section of the prompt exists on >= 1 node,
    # anchored to the LOWEST-loaded nodes (never stack onto busy nodes)
    unused = [sid for sid in spec.sys_sections if sid not in used]
    for sid in unused:
        nid = min(loads, key=lambda k: (loads[k], nids.index(k)))
        spec.nodes[nid].body.append(f"    use_prompt({sid!r})")
        loads[nid] += 1


TOPOLOGIES = {
    "chain": _topo_chain,
    "dag": _topo_dag,
    "supervisor": _topo_supervisor,
    "fanout": _topo_fanout,
    "loop_retry": _topo_loop_retry,
    "hitl": _topo_hitl,
    "recovery": _topo_recovery,
    "switcher": _topo_switcher,
    "hub": _topo_hub,
    "mutator": _topo_mutator,
}


# ----------------------------------------------------------------------------
# Rendering: _AgentSpec -> DSL source that mesh.crawl parses (production path).
# ----------------------------------------------------------------------------
def _render(spec: _AgentSpec, name: str) -> str:
    out = [f"# Generated unseen agent: {name} (fresh eval corpus, not hand-",
           "# tuned; parsed by the production AST crawler)."]
    seen_fn = set()
    for nid, nd in spec.nodes.items():
        fn = f"fn_{nid}"
        if fn in seen_fn:
            continue
        seen_fn.add(fn)
        out.append(f"def {fn}():")
        for line in nd.body:
            out.append(line)
        if not nd.body:
            out.append("    pass")
        out.append("")
    atomic = [nid for nid, nd in spec.nodes.items() if nd.atomic]
    out.append(f"workflow.name({name!r})")
    out.append(f"workflow.entry({spec.entry!r})")
    for nid, nd in spec.nodes.items():
        args = [repr(nid), repr(f"fn_{nid}")]
        if nd.nxt:
            args.append(f"next={nd.nxt!r}")
        if nd.branch:
            args.append(f"branch={nd.branch!r}")
        out.append(f"workflow.add_node({', '.join(args)})")
    if atomic:
        out.append("workflow.atomic(" + ", ".join(repr(a) for a in atomic) + ")")
    return "\n".join(out) + "\n"


def _behavior(rng, spec: _AgentSpec, ind: dict, vocab: _Vocab,
              g) -> Behavior:
    probs = {}
    # realistic outcome priors: primary outcomes dominate, recovery/exception
    # paths are the minority (uniform-random weights made recovery branches
    # co-equal, inflating fallback/recheck visit shares beyond realism)
    _POSITIVE = {"ok", "done", "approve", "pass", "recovered", "fixed",
                 "auto_ok", "matched", "resolved", "in_stock", "received"}
    for nid, nd in spec.nodes.items():
        if nd.branch:
            keys = list(nd.branch.keys())
            if all(k in _POSITIVE or len(k) <= 2 for k in keys) and len(keys) > 2:
                w = [rng.random() + 0.05 for _ in keys]      # hub-style uniform
            else:
                w = [((0.75 + 0.1 * rng.random()) if k in _POSITIVE
                      else (0.15 + 0.1 * rng.random())) for k in keys]
            tot = sum(w)
            probs[nid] = {k: x / tot for k, x in zip(keys, w)}
    sticky = {}
    for nid in spec.sticky_nodes:
        # sticky carriers keep a memory/doc/prompt asset active for 2-3 steps
        pool = [a for a in g.closure_assets(nid)
                if g.assets[a].kind in ("memory_block", "doc", "prompt")]
        if pool and rng.random() < 0.8:
            a = rng.choice(pool)
            sticky[nid] = [(a, rng.randint(2, 3))]
    writes = {nid: [(spec.write_assets[nid], rng.uniform(0.7, 1.0))]
              for nid in spec.write_nodes}
    # undeclared (ad-hoc) pool: real assets of adhoc kinds present in the graph
    pool = [a for a, aset in g.assets.items()
            if aset.kind in ("doc", "api", "memory_block")]
    hub_like = spec.entry == "hub"
    undeclared_p = rng.uniform(0.10, 0.18) if hub_like else rng.uniform(0.03, 0.09)
    return Behavior(
        entry=spec.entry,
        probs=probs,
        arg_shapes=tuple(rng.sample(
            ("id", "query", "batch", "text", "none"), rng.randint(2, 4))),
        undeclared_p=undeclared_p if pool else 0.0,
        undeclared_pool=tuple(rng.sample(pool, min(len(pool), rng.randint(1, 3))))
        if pool else (),
        sticky=sticky,
        writes=writes,
        tool_ms=ind["tool_ms"],
        hitl_ms={n: (8000, 25000) for n in spec.hitl_nodes},
        min_len=rng.randint(22, 28),
        max_len=rng.randint(40, 56),
        restart_p=rng.uniform(0.5, 0.7),
    )


@dataclass
class UnseenAgent:
    name: str
    industry: str                 # slug
    industry_label: str
    topology: str
    source: str
    source_path: str
    graph: object                 # AppGraph (crawled by the production crawler)
    beh: Behavior
    meta: dict = field(default_factory=dict)


def generate_agent(seed: int, industry_idx: int, topology: str,
                   out_dir: str | Path) -> UnseenAgent:
    rng = random.Random(seed)
    ind = INDUSTRIES[industry_idx % len(INDUSTRIES)]
    tag = f"{rng.getrandbits(24):06x}"
    word = rng.choice(_NAME_WORDS)
    name = f"{ind['slug']}_{word}_{tag}"
    vocab = _Vocab(rng, ind, tag)
    # system prompt: ALL 10 sections (a real enterprise agent carries the
    # full prompt; the engine's job is to slice it per step)
    sections = list(SYS_SECTIONS)
    sys_ids = [f"sys:{name}:{s}" for s in sections]
    topo_fn = TOPOLOGIES[topology]
    spec = topo_fn(rng, vocab, sys_ids)
    spec.sys_sections = sys_ids
    _inject_writes(spec, vocab)
    _apply_section_policy(spec, rng, name)
    src = _render(spec, name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.py"
    p.write_text(src)
    g = crawl(str(p))                       # production AST crawler
    issues = g.lint()
    if issues:
        raise AssertionError(f"generated agent {name} failed lint: {issues}")
    beh = _behavior(rng, spec, ind, vocab, g)
    return UnseenAgent(
        name=name, industry=ind["slug"], industry_label=ind["label"],
        topology=topology, source=src, source_path=str(p), graph=g, beh=beh,
        meta={"nodes": len(g.nodes), "assets": len(g.assets),
              "sysprompt_sections": len(sys_ids),
              "sysprompt_tokens": sum(
                  g.assets[f"prompt:{a}"].tokens for a in sys_ids
                  if f"prompt:{a}" in g.assets),
              "atomic_nodes": sum(1 for n in g.nodes.values() if n.atomic)})


def generate_batch(seed: int, per_industry: int = 2,
                   out_dir: str | Path = "/tmp/jit_unseen") -> list[UnseenAgent]:
    """Fresh agents for one eval run. Topology assignment (industry_idx + j)
    % 10 covers ALL 10 workflow families in every batch. Same seed =>
    byte-identical batch (regression tests); new seed => new world."""
    agents = []
    used = set()
    for i in range(len(INDUSTRIES)):
        for j in range(per_industry):
            topo = list(TOPOLOGIES.keys())[(i + j) % len(TOPOLOGIES)]
            # deterministic per-(i,j) seed stream; on a (astronomically rare)
            # name clash, advance the stream deterministically — never use
            # object hashes (they are process-randomized in Python).
            for attempt in range(8):
                a = generate_agent(
                    seed * 1_000_003 + i * 977 + j * 131 + attempt * 17 + 7,
                    i, topo, out_dir)
                if a.name not in used:
                    break
            else:
                raise AssertionError("unresolved agent name clash")
            used.add(a.name)
            agents.append(a)
    return agents


def sanitize_check(src: str) -> bool:
    """The rendered source must be plain DSL (crawler-safe), no imports."""
    return not re.search(r"^\s*(import|from)\s", src, re.M)
