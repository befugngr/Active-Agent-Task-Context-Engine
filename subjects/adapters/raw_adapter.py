"""RAW-PYTHON adapter — plain node/edge dict workflows → engine AppGraphs.

Two paths, honestly labeled:
  EXECUTED        `raw_spec_to_appgraph` takes a spec whose node "fn" values
                  are REAL Python function objects; their bodies are
                  AST-scanned with the engine DSL table (physical layer) and
                  merged with the declared asset map. The functions are
                  really callable (the sample module really calls one to
                  prove the bodies run).
  FORMAT-TESTED   `raw_dict_to_appgraph` takes the SERIALIZED form of the
                  same spec (fn values are body-source strings / asset maps
                  only) — the natural raw-python deployment format.

The raw format is the framework-free baseline: {"name", "entry",
"nodes": {id: {"fn", "next", "branch", "assets", "atomic"}}} — the same
contract the engine's apps/ DSL files express.
"""
from __future__ import annotations

import ast

from subjects.adapters.common import (AdapterSample, api_call, call_tool,
                                      db_query, db_write, derive_behavior,
                                      full_sysprompt, make_app_graph,
                                      mem_block, open_file, use_doc,
                                      write_file)

INDUSTRIES = {
    "hr": {"slug": "hr", "label": "Human Resources & Recruiting",
           "tool_ms": (100, 1000)},
    "mfg": {"slug": "mfg", "label": "Manufacturing & Operations",
            "tool_ms": (80, 900)},
    "retail": {"slug": "retail", "label": "Retail & E-Commerce",
               "tool_ms": (100, 1500)},
}

_SPEC_PREFIX = {"db": "db", "db_write": "db", "file": "file",
                "file_write": "file", "tool": "tool", "api": "api",
                "doc": "doc", "mem": "memory_block", "sys": "prompt"}
_WRITE_KEYS = {"db_write", "file_write"}

_DSL_TABLE = {"db_query": "db", "db_write": "db", "open_file": "file",
              "write_file": "file", "api_call": "api", "call_tool": "tool",
              "use_prompt": "prompt", "use_doc": "doc", "mem_block":
              "memory_block"}


def _scan_body(src: str) -> tuple[set, set]:
    """AST-scan a body-source string with the engine DSL table."""
    tree = ast.parse(src)
    assets, writes = set(), set()
    for nd in ast.walk(tree):
        if (isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)
                and nd.func.id in _DSL_TABLE and nd.args
                and isinstance(nd.args[0], ast.Constant)
                and isinstance(nd.args[0].value, str)):
            aid = f"{_DSL_TABLE[nd.func.id]}:{nd.args[0].value}"
            assets.add(aid)
            if nd.func.id in ("db_write", "write_file"):
                writes.add(aid)
    return assets, writes


def raw_spec_to_appgraph(spec: dict) -> object:
    """EXECUTED path: spec node fns are real function objects."""
    node_specs = {}
    for nid, nd in spec["nodes"].items():
        assets, writes = set(), set()
        fn = nd.get("fn")
        if callable(fn):
            a2, w2 = _scan_body(_fn_source(fn))
            assets |= a2
            writes |= w2
        for key, names in (nd.get("assets", {})).items():
            for nm in names:
                aid = f"{_SPEC_PREFIX[key]}:{nm}"
                assets.add(aid)
                if key in _WRITE_KEYS:
                    writes.add(aid)
        node_specs[nid] = {"assets": assets, "writes": writes,
                           "next": list(nd.get("next", ())),
                           "branch": dict(nd.get("branch", {})),
                           "atomic": bool(nd.get("atomic", False)),
                           "fn": f"fn_{nid}"}
    g = make_app_graph(spec["name"], spec["entry"], node_specs,
                       source=f"raw:{spec['name']}",
                       extra_assets=full_sysprompt())
    return g


def raw_dict_to_appgraph(spec: dict) -> object:
    """FORMAT-TESTED path: serialized raw spec (fn = body source string)."""
    node_specs = {}
    for nid, nd in spec["nodes"].items():
        assets, writes = set(), set()
        body = nd.get("body")
        if body:
            a2, w2 = _scan_body(body)
            assets |= a2
            writes |= w2
        for key, names in (nd.get("assets", {})).items():
            for nm in names:
                aid = f"{_SPEC_PREFIX[key]}:{nm}"
                assets.add(aid)
                if key in _WRITE_KEYS:
                    writes.add(aid)
        node_specs[nid] = {"assets": assets, "writes": writes,
                           "next": list(nd.get("next", ())),
                           "branch": dict(nd.get("branch", {})),
                           "atomic": bool(nd.get("atomic", False)),
                           "fn": f"fn_{nid}"}
    g = make_app_graph(spec["name"], spec["entry"], node_specs,
                       source=f"raw-dict:{spec['name']}",
                       extra_assets=full_sysprompt())
    return g


def _fn_source(fn) -> str:
    import inspect
    import textwrap
    return textwrap.dedent(inspect.getsource(fn))


# ---------------------------------------------------------------------------
# Sample 1 — Human Resources & Recruiting: onboarding pipeline (real fns).
# ---------------------------------------------------------------------------

def _hr_spec():
    def screen_resume(s):
        open_file("uploads/resume.pdf")
        call_tool("resume_parse")
        return {"score": 0.8}

    def verify_credentials(s):
        api_call("background_check_api")
        db_query("candidates")
        return {"verified": True}

    def schedule_panel(s):
        api_call("calendar_api")
        db_query("interviewers")
        return {"slot": "d1"}

    def run_panel(s):
        mem_block("panel_notes")
        call_tool("scorecard_fill")
        return {"scores": [4, 5, 3]}

    def make_offer(s):
        db_write("offers")
        api_call("offer_api")
        return {"offer": "sent"}

    def reject(s):
        db_write("candidates")
        return {"status": "rejected"}

    return {"name": "raw_hr_onboarding", "entry": "screen_resume",
            "nodes": {
                "screen_resume": {"fn": screen_resume,
                                  "next": ["verify_credentials"]},
                "verify_credentials": {"fn": verify_credentials,
                                       "next": ["schedule_panel"]},
                "schedule_panel": {"fn": schedule_panel,
                                   "next": ["run_panel"]},
                "run_panel": {"fn": run_panel,
                              "branch": {"pass": ["make_offer"],
                                         "fail": ["reject"]}},
                "make_offer": {"fn": make_offer},
                "reject": {"fn": reject},
            }}


HR_ASSETS = {
    "screen_resume": {"file": ["uploads/resume.pdf"],
                      "tool": ["resume_parse"],
                      "sys": ["role", "scope", "examples"]},
    "verify_credentials": {"api": ["background_check_api"],
                           "db": ["candidates"],
                           "sys": ["role", "compliance",
                                   "data_handling"]},
    "schedule_panel": {"api": ["calendar_api"], "db": ["interviewers"],
                       "sys": ["role", "tools_policy"]},
    "run_panel": {"mem": ["panel_notes"], "tool": ["scorecard_fill"],
                  "sys": ["role", "tools_policy", "guardrails"]},
    "make_offer": {"db_write": ["offers"], "api": ["offer_api"],
                   "sys": ["role", "compliance", "output_format"]},
    "reject": {"db_write": ["candidates"], "sys": ["role",
                                                   "state_rules"]},
}
HR_ATOMIC = ("make_offer",)


def _hr_exec_probe():
    """Really execute one node body to prove the functions run."""
    spec = _hr_spec()
    out = spec["nodes"]["screen_resume"]["fn"]({})
    assert out["score"] == 0.8


# ---------------------------------------------------------------------------
# Sample 2 — Manufacturing & Operations: quality incident escalation.
# ---------------------------------------------------------------------------

def _mfg_spec():
    def capture_defect(s):
        db_query("production_runs")
        call_tool("defect_classifier")
        return {"class": "major"}

    def quarantine_lot(s):
        db_write("quarantine")
        return {"lot": "L-77"}

    def root_cause(s):
        use_doc("sop_quality")
        db_query("maintenance_log")
        mem_block("engineer_notes")
        return {"cause": "tooling_wear"}

    def corrective_action(s):
        db_write("maintenance_log")
        api_call("mes_api")
        return {"action": "work_order"}

    def release_lot(s):
        db_write("quarantine")
        use_doc("release_checklist")
        return {"released": True}

    return {"name": "raw_mfg_quality", "entry": "capture_defect",
            "nodes": {
                "capture_defect": {"fn": capture_defect,
                                   "next": ["quarantine_lot"]},
                "quarantine_lot": {"fn": quarantine_lot,
                                   "next": ["root_cause"]},
                "root_cause": {"fn": root_cause,
                               "branch": {"fixable": ["corrective_action"],
                                          "scrapped": ["release_lot"]}},
                "corrective_action": {"fn": corrective_action,
                                      "next": ["release_lot"]},
                "release_lot": {"fn": release_lot},
            }}


MFG_ASSETS = {
    "capture_defect": {"db": ["production_runs"],
                       "tool": ["defect_classifier"],
                       "sys": ["role", "scope", "tools_policy"]},
    "quarantine_lot": {"db_write": ["quarantine"],
                       "sys": ["role", "compliance"]},
    "root_cause": {"doc": ["sop_quality"], "db": ["maintenance_log"],
                   "mem": ["engineer_notes"],
                   "sys": ["role", "tools_policy", "data_handling"]},
    "corrective_action": {"db_write": ["maintenance_log"],
                          "api": ["mes_api"],
                          "sys": ["role", "tools_policy", "escalation"]},
    "release_lot": {"db_write": ["quarantine"],
                    "doc": ["release_checklist"],
                    "sys": ["role", "compliance", "output_format"]},
}
MFG_ATOMIC = ("corrective_action", "release_lot")


# ---------------------------------------------------------------------------
# Sample 3 — Retail & E-Commerce: returns processing (serialized dict form).
# ---------------------------------------------------------------------------

RETAIL_DICT_SPEC = {
    "name": "raw_retail_returns", "entry": "authorize_return",
    "nodes": {
        "authorize_return": {
            "body": 'db_query("orders")\ncall_tool("return_authorize")',
            "next": ["print_label"],
            "assets": {"db": ["orders"], "tool": ["return_authorize"],
                       "sys": ["role", "scope", "tools_policy"]},
        },
        "print_label": {
            "body": 'call_tool("print_label")\nwrite_file("labels/rma.pdf")',
            "next": ["inspect_item"],
            "assets": {"sys": ["role", "tools_policy"]},
        },
        "inspect_item": {
            "body": 'call_tool("grade_condition")\nopen_file("uploads/item_photo.jpg")',
            "branch": {"resellable": ["restock"], "damaged": ["refund"]},
            "assets": {"sys": ["role", "examples", "data_handling"]},
        },
        "restock": {
            "body": 'db_write("inventory")\napi_call("marketplace_api")',
            "atomic": True,
            "assets": {"db_write": ["inventory"],
                       "api": ["marketplace_api"],
                       "sys": ["role", "state_rules"]},
        },
        "refund": {
            "body": 'db_write("refunds")\napi_call("payments_api")',
            "atomic": True,
            "assets": {"db_write": ["refunds"],
                       "api": ["payments_api"],
                       "sys": ["role", "compliance", "output_format"]},
        },
    },
}
RETAIL_ATOMIC = ("restock", "refund")


def samples(seed: int = 20261111) -> list[AdapterSample]:
    """3 raw-python samples: 2 EXECUTED (real fn objects; one body really
    called to prove executability) + 1 FORMAT-TESTED (serialized body
    strings)."""
    import random as _random
    rng = _random.Random(seed)
    out = []

    _hr_exec_probe()                                  # real body execution
    hr = _hr_spec()
    hr_spec = {}
    for nid, nd in hr["nodes"].items():
        hr_spec[nid] = dict(nd)
        hr_spec[nid]["assets"] = HR_ASSETS.get(nid, {})
        hr_spec[nid]["atomic"] = nid in HR_ATOMIC
    g = raw_spec_to_appgraph({"name": hr["name"], "entry": hr["entry"],
                              "nodes": hr_spec})
    out.append(AdapterSample(
        framework="raw-python", kind="EXECUTED", name="raw_hr_onboarding",
        industry="hr", industry_label=INDUSTRIES["hr"]["label"], graph=g,
        beh=derive_behavior(g, rng, INDUSTRIES["hr"]),
        executed_note="real function objects AST-scanned with the engine "
                      "DSL table; one node body really executed to prove "
                      "runnability",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))

    mfg = _mfg_spec()
    mfg_spec = {}
    for nid, nd in mfg["nodes"].items():
        mfg_spec[nid] = dict(nd)
        mfg_spec[nid]["assets"] = MFG_ASSETS.get(nid, {})
        mfg_spec[nid]["atomic"] = nid in MFG_ATOMIC
    g2 = raw_spec_to_appgraph({"name": mfg["name"], "entry": mfg["entry"],
                               "nodes": mfg_spec})
    out.append(AdapterSample(
        framework="raw-python", kind="EXECUTED", name="raw_mfg_quality",
        industry="mfg", industry_label=INDUSTRIES["mfg"]["label"], graph=g2,
        beh=derive_behavior(g2, rng, INDUSTRIES["mfg"]),
        executed_note="real function objects AST-scanned with the engine "
                      "DSL table",
        meta={"nodes": len(g2.nodes), "assets": len(g2.assets)}))

    g3 = raw_dict_to_appgraph(RETAIL_DICT_SPEC)
    out.append(AdapterSample(
        framework="raw-python", kind="FORMAT-TESTED",
        name="raw_retail_returns", industry="retail",
        industry_label=INDUSTRIES["retail"]["label"], graph=g3,
        beh=derive_behavior(g3, _random.Random(seed + 4),
                            INDUSTRIES["retail"]),
        executed_note="serialized raw spec (body-source strings) parsed; "
                      "bodies AST-scanned, declared assets merged",
        meta={"nodes": len(g3.nodes), "assets": len(g3.assets)}))
    return out
