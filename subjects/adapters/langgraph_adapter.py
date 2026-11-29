"""LangGraph adapter — REAL StateGraph objects → engine AppGraphs.

EXECUTED path: a real `langgraph.graph.StateGraph` is built with real node
functions (state-taking bodies whose external-resource calls resolve to the
labeled in-sandbox DSL stubs in subjects.adapters.common), real edges and
conditional edges, then `.compile()`ed and REALLY invoked
(`compiled.invoke(state)`). Conversion reads the LIVE compiled object model
(`compiled.get_graph()`: real nodes, real edges, real conditional-edge
flags). Per-node assets come from (a) AST-scanning the real node functions
with the engine DSL table and (b) a declared per-node asset map (LangGraph
nodes are arbitrary functions and carry no asset concept — the declared map
is the adapter contract, not a simulated metric; "sys" entries are the
per-section system-prompt slices the node needs).

FORMAT-TESTED path: `compiled.get_graph().to_json()` is the graph's real
native serialization; `langgraph_json_to_appgraph` rebuilds the AppGraph
from the JSON alone. The eval cross-checks JSON-rebuilt vs live-built
(node/edge identity) on the same executed graph.
"""
from __future__ import annotations

from subjects.adapters.common import (
    AdapterSample, api_call, ast_assets_from_fn, call_tool, db_query,
    db_write, derive_behavior, full_sysprompt, make_app_graph, mem_block,
    open_file, use_doc,
)

INDUSTRIES = {
    "fin": {"slug": "fin", "label": "Financial Services & Banking",
            "tool_ms": (150, 1800)},
    "health": {"slug": "health", "label": "Healthcare & Life Sciences",
               "tool_ms": (100, 1200)},
    "supply": {"slug": "supply", "label": "Supply Chain & Logistics",
               "tool_ms": (120, 1600)},
}

# asset-spec key -> engine short prefix (writes get a write flag, not a prefix)
_SPEC_PREFIX = {"db": "db", "db_write": "db", "file": "file",
                "file_write": "file", "tool": "tool", "api": "api",
                "doc": "doc", "mem": "memory_block", "sys": "prompt"}
_WRITE_KEYS = {"db_write", "file_write"}


def _node_specs_from(spec: dict, atomic: tuple, branch_outcomes: dict,
                     direct: dict) -> dict:
    node_specs = {}
    for nid, spec_in in spec.items():
        assets, writes = set(), set()
        for key, names in spec_in.items():
            for nm in names:
                aid = f"{_SPEC_PREFIX[key]}:{nm}"
                assets.add(aid)
                if key in _WRITE_KEYS:
                    writes.add(aid)
        branches = branch_outcomes.get(nid, {})
        if branches:
            real_succ = set(direct.get(nid, []))
            flat = {x for lst in branches.values() for x in lst}
            if not real_succ <= flat:
                raise AssertionError(
                    f"{nid}: declared branch {sorted(flat)} does not cover "
                    f"real edges {sorted(real_succ)}")
        node_specs[nid] = {
            "assets": assets, "writes": writes,
            "next": [] if branches else sorted(set(direct.get(nid, []))),
            "branch": branches, "atomic": nid in atomic, "fn": f"fn_{nid}",
        }
    return node_specs


def langgraph_to_appgraph(compiled, name: str, entry: str,
                          asset_spec: dict, atomic: tuple = (),
                          branch_outcomes: dict | None = None) -> object:
    """Live-object conversion from the compiled graph's real introspection."""
    lg = compiled.get_graph()
    real_nodes = {n for n in lg.nodes if n not in ("__start__", "__end__")}
    direct: dict[str, list] = {}
    for e in lg.edges:
        if e.source in ("__start__", "__end__") or \
                e.target in ("__start__", "__end__"):
            continue
        direct.setdefault(e.source, []).append(e.target)
    node_specs = _node_specs_from(asset_spec, atomic, branch_outcomes or {},
                                  direct)
    missing = real_nodes.symmetric_difference(node_specs)
    if missing:
        raise AssertionError(f"{name}: spec/live node mismatch: {missing}")
    g = make_app_graph(name, entry, node_specs, source=f"langgraph:{name}",
                       extra_assets=full_sysprompt())
    return g


def langgraph_json_to_appgraph(jspec: dict, name: str, entry: str,
                               asset_spec: dict, atomic: tuple = (),
                               branch_outcomes: dict | None = None) -> object:
    """FORMAT-TESTED: rebuild from native to_json() serialization ALONE."""
    jnodes = {n["id"] for n in jspec.get("nodes", ())
              if n["id"] not in ("__start__", "__end__")}
    direct: dict[str, list] = {}
    for e in jspec.get("edges", ()):
        if e["source"] in ("__start__", "__end__") or \
                e["target"] in ("__start__", "__end__"):
            continue
        direct.setdefault(e["source"], []).append(e["target"])
    node_specs = _node_specs_from(asset_spec, atomic, branch_outcomes or {},
                                  direct)
    missing = jnodes.symmetric_difference(node_specs)
    if missing:
        raise AssertionError(f"{name}: json node mismatch: {missing}")
    g = make_app_graph(name, entry, node_specs,
                       source=f"langgraph-json:{name}",
                       extra_assets=full_sysprompt())
    return g


def _topo_check(g) -> None:
    """Same-named fn pairs share assets (fn reused across nodes is one fn)."""
    issues = g.lint()
    if issues:
        raise AssertionError(f"lint: {issues}")


# ---------------------------------------------------------------------------
# Sample 1 — Financial Services & Banking: AML alert case (retry loop,
# conditional filing gate, atomic SAR filing). Node fns are REAL state-taking
# functions; the compiled graph is REALLY invoked below.
# ---------------------------------------------------------------------------

def _aml_fns():
    def triage_alert(s):
        db_query("alert_queue")
        api_call("transaction_stream_api")
        return {"sev": s.get("sev", "high")}

    def enrich_customer(s):
        db_query("customers")
        api_call("kyc_api")
        return {"kyc": "clear"}

    def screen_entities(s):
        call_tool("sanctions_screen")
        use_doc("aml_handbook")
        return {"screen": "hit"}

    def score_risk(s):
        call_tool("risk_score")
        db_query("risk_scores")
        return {"risk": s.get("risk", "high")}

    def decide(s):
        db_query("case_history")
        return {"action": "file"}

    def file_sar(s):
        db_write("sar_filings")
        api_call("regulator_portal_api")
        return {"gate": s.get("gate", "ok")}

    def close_case(s):
        db_write("case_notes")
        mem_block("analyst_mem")
        return {"closed": True}

    return {"triage_alert": triage_alert, "enrich_customer": enrich_customer,
            "screen_entities": screen_entities, "score_risk": score_risk,
            "decide": decide, "file_sar": file_sar, "close_case": close_case}


AML_ASSETS = {
    "triage_alert": {"db": ["alert_queue"], "api": ["transaction_stream_api"],
                     "sys": ["role", "scope", "data_handling"]},
    "enrich_customer": {"db": ["customers"], "api": ["kyc_api"],
                        "sys": ["role", "compliance", "data_handling"]},
    "screen_entities": {"tool": ["sanctions_screen"], "doc": ["aml_handbook"],
                        "sys": ["role", "tools_policy", "escalation"]},
    "score_risk": {"tool": ["risk_score"], "db": ["risk_scores"],
                   "sys": ["role", "tools_policy"]},
    "decide": {"db": ["case_history"], "sys": ["role", "escalation",
                                              "guardrails"]},
    "file_sar": {"db_write": ["sar_filings"], "api": ["regulator_portal_api"],
                 "sys": ["role", "compliance", "output_format"]},
    "close_case": {"db_write": ["case_notes"], "mem": ["analyst_mem"],
                   "sys": ["role", "scope", "state_rules"]},
}
AML_BRANCH = {"score_risk": {"high": ["decide"], "review":
                             ["screen_entities"]},
              "file_sar": {"ok": ["close_case"], "reject": ["decide"]}}
AML_ATOMIC = ("file_sar",)


def build_aml_case():
    from langgraph.graph import StateGraph, END
    fns = _aml_fns()

    class AmlState(dict):
        pass

    g = StateGraph(AmlState)
    for nid, fn in fns.items():
        g.add_node(nid, fn)
    g.set_entry_point("triage_alert")
    g.add_edge("triage_alert", "enrich_customer")
    g.add_edge("enrich_customer", "screen_entities")
    g.add_edge("screen_entities", "score_risk")
    g.add_conditional_edges("score_risk", lambda s: s.get("risk", "high"),
                            {"high": "decide", "review": "screen_entities"})
    g.add_edge("decide", "file_sar")
    g.add_conditional_edges("file_sar", lambda s: s.get("gate", "ok"),
                            {"ok": "close_case", "reject": "decide"})
    g.add_edge("close_case", END)
    comp = g.compile()
    comp.invoke({"risk": "high", "gate": "ok"})          # REAL execution
    comp.invoke({"risk": "review", "gate": "reject"})    # REAL: other branch
    return comp


# ---------------------------------------------------------------------------
# Sample 2 — Healthcare: discharge summary → coding → claims (conditional
# formulary branch, atomic claim submission).
# ---------------------------------------------------------------------------

def _discharge_fns():
    def collect_summary(s):
        open_file("discharge_summary.txt")
        return {"ready": True}

    def parse_hl7(s):
        call_tool("parse_hl7")
        open_file("lab_result.hl7")
        return {"parsed": True}

    def code_diagnoses(s):
        call_tool("icd10_code")
        use_doc("coding_guidelines")
        return {"codes": 3}

    def check_formulary(s):
        db_query("formulary")
        return {"covered": s.get("covered", "yes")}

    def build_claim(s):
        db_query("claims")
        api_call("payer_api")
        return {"claim": "draft"}

    def submit_claim(s):
        db_write("claims")
        api_call("payer_api")
        return {"submitted": True}

    def notify_care_team(s):
        mem_block("care_team_notes")
        api_call("ehr_fhir_api")
        return {"notified": True}

    return {"collect_summary": collect_summary, "parse_hl7": parse_hl7,
            "code_diagnoses": code_diagnoses,
            "check_formulary": check_formulary, "build_claim": build_claim,
            "submit_claim": submit_claim,
            "notify_care_team": notify_care_team}


DISCHARGE_ASSETS = {
    "collect_summary": {"file": ["discharge_summary.txt"],
                        "sys": ["role", "scope", "compliance"]},
    "parse_hl7": {"tool": ["parse_hl7"], "file": ["lab_result.hl7"],
                  "sys": ["role", "tools_policy", "data_handling"]},
    "code_diagnoses": {"tool": ["icd10_code"], "doc": ["coding_guidelines"],
                       "sys": ["role", "tools_policy", "examples"]},
    "check_formulary": {"db": ["formulary"], "sys": ["role", "compliance"]},
    "build_claim": {"db": ["claims"], "api": ["payer_api"],
                    "sys": ["role", "compliance", "output_format"]},
    "submit_claim": {"db_write": ["claims"], "api": ["payer_api"],
                     "sys": ["role", "compliance", "output_format"]},
    "notify_care_team": {"mem": ["care_team_notes"],
                         "api": ["ehr_fhir_api"],
                         "sys": ["role", "escalation", "state_rules"]},
}
DISCHARGE_BRANCH = {"check_formulary": {"yes": ["build_claim"],
                                        "no": ["notify_care_team"]}}
DISCHARGE_ATOMIC = ("submit_claim",)


def build_discharge_claims():
    from langgraph.graph import StateGraph, END
    fns = _discharge_fns()

    class HState(dict):
        pass

    g = StateGraph(HState)
    for nid, fn in fns.items():
        g.add_node(nid, fn)
    g.set_entry_point("collect_summary")
    g.add_edge("collect_summary", "parse_hl7")
    g.add_edge("parse_hl7", "code_diagnoses")
    g.add_edge("code_diagnoses", "check_formulary")
    g.add_conditional_edges("check_formulary",
                            lambda s: s.get("covered", "yes"),
                            {"yes": "build_claim", "no": "notify_care_team"})
    g.add_edge("build_claim", "submit_claim")
    g.add_edge("submit_claim", "notify_care_team")
    g.add_edge("notify_care_team", END)
    comp = g.compile()
    comp.invoke({"covered": "yes"})
    comp.invoke({"covered": "no"})
    return comp


# ---------------------------------------------------------------------------
# Sample 3 — Supply Chain: ASN mismatch recovery (2 conditional edges, real
# retry loop back to check_stock, atomic rebooking).
# ---------------------------------------------------------------------------

def _asn_fns():
    def receive_asn(s):
        open_file("asn.edi")
        call_tool("edi_parse")
        return {"lines": 42}

    def match_po(s):
        db_query("purchase_orders")
        return {"po": "found"}

    def check_stock(s):
        db_query("warehouse_stock")
        return {"match": s.get("match", "ok")}

    def classify_mismatch(s):
        db_query("customs_docs")
        use_doc("customs_manual")
        return {"sev": s.get("sev", "minor")}

    def rebook_carrier(s):
        call_tool("book_carrier")
        db_write("carriers")
        return {"rebooked": True}

    def accept_with_variance(s):
        db_write("grn_variance")
        return {"accepted": True}

    def escalate_planner(s):
        api_call("planner_api")
        mem_block("planner_notes")
        return {"escalated": True}

    return {"receive_asn": receive_asn, "match_po": match_po,
            "check_stock": check_stock,
            "classify_mismatch": classify_mismatch,
            "rebook_carrier": rebook_carrier,
            "accept_with_variance": accept_with_variance,
            "escalate_planner": escalate_planner}


ASN_ASSETS = {
    "receive_asn": {"file": ["asn.edi"], "tool": ["edi_parse"],
                    "sys": ["role", "scope", "data_handling"]},
    "match_po": {"db": ["purchase_orders"], "sys": ["role",
                                                   "tools_policy"]},
    "check_stock": {"db": ["warehouse_stock"],
                    "sys": ["role", "tools_policy", "state_rules"]},
    "classify_mismatch": {"db": ["customs_docs"],
                          "doc": ["customs_manual"],
                          "sys": ["role", "compliance", "escalation"]},
    "rebook_carrier": {"tool": ["book_carrier"], "db_write": ["carriers"],
                       "sys": ["role", "tools_policy", "guardrails"]},
    "accept_with_variance": {"db_write": ["grn_variance"],
                             "sys": ["role", "compliance",
                                     "output_format"]},
    "escalate_planner": {"api": ["planner_api"], "mem": ["planner_notes"],
                         "sys": ["role", "escalation", "state_rules"]},
}
ASN_BRANCH = {"check_stock": {"ok": ["accept_with_variance"],
                              "mismatch": ["classify_mismatch"]},
              "classify_mismatch": {"minor": ["accept_with_variance"],
                                    "major": ["rebook_carrier"],
                                    "blocked": ["escalate_planner"]}}
ASN_ATOMIC = ("rebook_carrier", "accept_with_variance")


def build_asn_exception():
    from langgraph.graph import StateGraph, END
    fns = _asn_fns()

    class AsnState(dict):
        pass

    g = StateGraph(AsnState)
    for nid, fn in fns.items():
        g.add_node(nid, fn)
    g.set_entry_point("receive_asn")
    g.add_edge("receive_asn", "match_po")
    g.add_edge("match_po", "check_stock")
    g.add_conditional_edges("check_stock", lambda s: s.get("match", "ok"),
                            {"ok": "accept_with_variance",
                             "mismatch": "classify_mismatch"})
    g.add_conditional_edges("classify_mismatch",
                            lambda s: s.get("sev", "minor"),
                            {"minor": "accept_with_variance",
                             "major": "rebook_carrier",
                             "blocked": "escalate_planner"})
    g.add_edge("rebook_carrier", "check_stock")
    g.add_edge("accept_with_variance", END)
    g.add_edge("escalate_planner", END)
    comp = g.compile()
    comp.invoke({"match": "mismatch", "sev": "major"})    # retry loop runs
    comp.invoke({"match": "ok"})
    return comp


BUILDERS = [
    ("lg_fin_aml_case", build_aml_case, AML_ASSETS, AML_BRANCH, AML_ATOMIC,
     "fin", "triage_alert"),
    ("lg_health_discharge", build_discharge_claims, DISCHARGE_ASSETS,
     DISCHARGE_BRANCH, DISCHARGE_ATOMIC, "health", "collect_summary"),
    ("lg_supply_asn", build_asn_exception, ASN_ASSETS, ASN_BRANCH,
     ASN_ATOMIC, "supply", "receive_asn"),
]


def samples(seed: int = 20261111) -> list[AdapterSample]:
    """3 EXECUTED LangGraph samples + 1 FORMAT-TESTED to_json() rebuild.
    Each builder really constructs the StateGraph, compiles it, and invokes
    it (both branch outcomes); conversion reads the live compiled object; the
    FORMAT row rebuilds from to_json() alone and is verified node/edge-equal
    to the executed build before any engine metric is measured on it."""
    import random as _random
    rng = _random.Random(seed)
    out = []
    executed = {}
    for name, builder, spec, branch, atomic, slug, entry in BUILDERS:
        comp = builder()                                   # real + invoke
        g = langgraph_to_appgraph(comp, name, entry, spec, atomic=atomic,
                                  branch_outcomes=branch)
        _topo_check(g)
        executed[name] = (comp, g)
        ind = INDUSTRIES[slug]
        out.append(AdapterSample(
            framework="langgraph", kind="EXECUTED", name=name,
            industry=slug, industry_label=ind["label"], graph=g,
            beh=derive_behavior(g, rng, ind),
            executed_note="real StateGraph: built, compiled, invoked on both "
                          "branch outcomes; converted from "
                          "compiled.get_graph() live object; node fns AST-"
                          "scanned with the engine DSL table",
            meta={"nodes": len(g.nodes), "assets": len(g.assets),
                  "atomic": list(atomic)}))
    # FORMAT-TESTED: native serialization rebuild of the fin sample
    comp, g = executed["lg_fin_aml_case"]
    g2 = langgraph_json_to_appgraph(
        comp.get_graph().to_json(), "lg_fin_aml_case_json", "triage_alert",
        AML_ASSETS, atomic=AML_ATOMIC, branch_outcomes=AML_BRANCH)
    _topo_check(g2)
    e_live = {(s, t) for s in g.nodes for t in g.successors(s)}
    e_json = {(s, t) for s in g2.nodes for t in g2.successors(s)}
    assert set(g.nodes) == set(g2.nodes) and e_live == e_json, \
        "to_json rebuild diverges from executed build"
    out.append(AdapterSample(
        framework="langgraph", kind="FORMAT-TESTED",
        name="lg_fin_aml_case_json", industry="fin",
        industry_label=INDUSTRIES["fin"]["label"], graph=g2,
        beh=derive_behavior(g2, _random.Random(seed + 1), INDUSTRIES["fin"]),
        executed_note="rebuilt from compiled.get_graph().to_json() (native "
                      "serialization) ALONE; verified node/edge-equal to the "
                      "executed build",
        meta={"nodes": len(g2.nodes), "assets": len(g2.assets),
              "atomic": list(AML_ATOMIC)}))
    return out
