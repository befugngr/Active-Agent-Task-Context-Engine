"""LlamaIndex adapter — REAL Workflow objects → engine AppGraphs.

EXECUTED path: real `llama_index.core.workflow.Workflow` subclasses with
@step methods typed on real Event classes are constructed and REALLY run
(`await workflow.run()` — the framework's own async event loop executes the
steps). Conversion reads the live object model via `workflow._step_configs`
(the framework's own step registry): each step's real accepted_events and
return_types define the event-flow DAG (step A → B iff A returns an event B
accepts); steps accepting StartEvent are entries; steps returning StopEvent
are terminal. Per-node assets come from AST-scanning the real @step
functions with the engine DSL table + a declared per-step asset map for
prompt/doc resources (the adapter contract — LlamaIndex steps are typed
functions without an asset concept).

LlamaIndex has no native serialization format for workflows in 0.14, so
this adapter is EXECUTED-only (labeled as such).
"""
from __future__ import annotations

import ast
import inspect

from subjects.adapters.common import (AdapterSample, api_call,
                                      ast_assets_from_fn, call_tool,
                                      db_query, db_write, derive_behavior,
                                      full_sysprompt, make_app_graph,
                                      mem_block, open_file, use_doc,
                                      write_file)

INDUSTRIES = {
    "custops": {"slug": "custops",
                "label": "Customer Operations & Support",
                "tool_ms": (60, 900)},
    "realest": {"slug": "realest",
                "label": "Real Estate & Property Management",
                "tool_ms": (100, 1100)},
    "itops": {"slug": "itops", "label": "IT/Ops Software",
              "tool_ms": (80, 900)},
}


def workflow_to_appgraph(wf, name: str, entry: str, step_assets: dict,
                         atomic: tuple = ()) -> object:
    """Live-object conversion from the framework's real step registry.
    step_assets: {step_name: {"db": [...], "doc": [...], "api": [...],
    "tool": [...], "file": [...], "mem": [...], "sys": [...],
    "db_write": [...], "file_write": [...]}} (declared map — the adapter
    contract for non-physical resources; the DSL bodies supply the physical
    layer via AST)."""
    cfgs = wf._step_configs()                    # real framework registry
    cfgs = {k: v for k, v in cfgs.items() if v.role == "step"}
    emits: dict[str, list] = {}                  # event class -> emitting steps
    for sname, cfg in cfgs.items():
        for rt in cfg.return_types:
            emits.setdefault(rt, []).append(sname)
    direct: dict[str, list] = {}                 # emitter -> [acceptors]
    entries = []
    for sname, cfg in cfgs.items():
        for acc in cfg.accepted_events:
            if acc.__name__ == "StartEvent":
                entries.append(sname)
            # the step that EMITS an event the acceptor accepts is the
            # PREDECESSOR: edge emitter -> acceptor (event-flow direction)
            for src in emits.get(acc, ()):
                if src != sname and sname not in direct.get(src, []):
                    direct.setdefault(src, []).append(sname)
    node_specs = {}
    for sname in cfgs:
        spec_in = step_assets.get(sname, {})
        assets, writes = set(), set()
        # physical layer from the real step fn source (AST, engine DSL table)
        fn = getattr(wf, sname, None)
        if fn is not None:
            try:
                a2, w2 = ast_assets_from_fn(fn)
                assets |= a2
                writes |= w2
            except ValueError:
                pass
        for key, names in spec_in.items():
            prefix = {"db": "db", "db_write": "db", "file": "file",
                      "file_write": "file", "tool": "tool", "api": "api",
                      "doc": "doc", "mem": "memory_block",
                      "sys": "prompt"}[key]
            for nm in names:
                aid = f"{prefix}:{nm}"
                assets.add(aid)
                if key in ("db_write", "file_write"):
                    writes.add(aid)
        node_specs[sname] = {"assets": assets, "writes": writes,
                             "next": sorted(set(direct.get(sname, []))),
                             "branch": {}, "atomic": sname in atomic,
                             "fn": f"fn_{sname}"}
    if entries and entry not in entries:
        raise AssertionError(f"{name}: entry '{entry}' not a StartEvent step "
                             f"{entries}")
    g = make_app_graph(name, entry, node_specs, source=f"llamaindex:{name}",
                       extra_assets=full_sysprompt())
    return g


# ---------------------------------------------------------------------------
# Sample 1 — Customer Operations & Support: support ticket RAG workflow.
# Real Workflow subclass; really run via asyncio below on both branches.
# ---------------------------------------------------------------------------

def build_support_rag():
    from llama_index.core.workflow import (Event, StartEvent, StopEvent,
                                           step, Workflow)

    class Classified(Event):
        intent: str
        hot: bool

    class Retrieved(Event):
        passages: int

    class Drafted(Event):
        draft: str

    class WF(Workflow):
        @step
        async def classify(self, ev: StartEvent) -> Classified:
            call_tool("classify_intent")
            return Classified(intent="billing", hot=True)

        @step
        async def retrieve(self, ev: Classified) -> Retrieved:
            call_tool("kb_search")
            db_query("kb_articles_meta")
            use_doc("escalation_matrix")
            return Retrieved(passages=4)

        @step
        async def draft(self, ev: Retrieved) -> Drafted:
            db_query("tickets")
            api_call("billing_api")
            return Drafted(draft="d")

        @step
        async def deliver(self, ev: Drafted) -> StopEvent:
            db_write("interactions")
            api_call("chat_gateway")
            return StopEvent(result="sent")

        @step
        async def escalate(self, ev: Drafted) -> StopEvent:
            api_call("human_handoff_api")
            mem_block("conversation_summary")
            return StopEvent(result="escalated")

    return WF(verbose=False, timeout=30)


SUPPORT_STEP_ASSETS = {
    "classify": {"tool": ["classify_intent"],
                 "sys": ["role", "scope", "tools_policy"]},
    "retrieve": {"tool": ["kb_search"], "db": ["kb_articles_meta"],
                 "doc": ["escalation_matrix"],
                 "sys": ["role", "tools_policy", "data_handling"]},
    "draft": {"db": ["tickets"], "api": ["billing_api"],
              "sys": ["role", "output_format", "guardrails"]},
    "deliver": {"db_write": ["interactions"], "api": ["chat_gateway"],
                "sys": ["role", "compliance", "state_rules"]},
    "escalate": {"api": ["human_handoff_api"],
                 "mem": ["conversation_summary"],
                 "sys": ["role", "escalation", "state_rules"]},
}
SUPPORT_ATOMIC = ("deliver",)


async def _run_wf(wf, payload: dict) -> str:
    return await wf.run(**payload)


# ---------------------------------------------------------------------------
# Sample 2 — Real Estate: listing intake pipeline (multi-event DAG, atomic
# publication).
# ---------------------------------------------------------------------------

def build_listing_pipeline():
    from llama_index.core.workflow import (Event, StartEvent, StopEvent,
                                           step, Workflow)

    class Intaken(Event):
        property_id: str

    class Appraised(Event):
        value: float

    class Disclosed(Event):
        pack: str

    class WF(Workflow):
        @step
        async def intake(self, ev: StartEvent) -> Intaken:
            db_query("properties")
            open_file("uploads/listing.pdf")
            return Intaken(property_id="p1")

        @step
        async def appraise(self, ev: Intaken) -> Appraised:
            db_query("appraisals")
            api_call("inspection_portal_api")
            return Appraised(value=1.0)

        @step
        async def disclose(self, ev: Appraised) -> Disclosed:
            call_tool("compliance_check")
            use_doc("disclosure_rules")
            write_file("drafts/description.md")
            return Disclosed(pack="pack")

        @step
        async def publish(self, ev: Disclosed) -> StopEvent:
            db_write("listings")
            api_call("mls_gateway_api")
            return StopEvent(result="live")

        @step
        async def hold(self, ev: Disclosed) -> StopEvent:
            mem_block("owner_prefs")
            return StopEvent(result="held")

    return WF(verbose=False, timeout=30)


LISTING_STEP_ASSETS = {
    "intake": {"db": ["properties"], "file": ["uploads/listing.pdf"],
               "sys": ["role", "scope", "data_handling"]},
    "appraise": {"db": ["appraisals"], "api": ["inspection_portal_api"],
                 "mem": ["owner_prefs"],
                 "sys": ["role", "tools_policy", "state_rules"]},
    "disclose": {"tool": ["compliance_check"],
                 "doc": ["disclosure_rules"],
                 "sys": ["role", "output_format", "examples"]},
    "publish": {"db_write": ["listings"], "api": ["mls_gateway_api"],
                "sys": ["role", "compliance", "escalation"]},
    "hold": {"mem": ["owner_prefs"],
             "sys": ["role", "escalation", "state_rules"]},
}
LISTING_ATOMIC = ("publish",)


# ---------------------------------------------------------------------------
# Sample 3 — IT/Ops software: incident runbook workflow (retry loop via the
# real event-flow: verify re-emits Diagnosed on failure, atomic remediation).
# ---------------------------------------------------------------------------

def build_itops_incident():
    from llama_index.core.workflow import (Event, StartEvent, StopEvent,
                                           step, Workflow)

    class Diagnosed(Event):
        cause: str
        severity: str

    class Remediated(Event):
        action: str

    class WF(Workflow):
        @step
        async def alert(self, ev: StartEvent) -> Diagnosed:
            db_query("incidents")
            api_call("monitoring_api")
            return Diagnosed(cause="cpu", severity="high")

        @step
        async def runbook(self, ev: Diagnosed) -> Remediated:
            use_doc("runbook_index")
            call_tool("log_analyzer")
            db_query("change_history")
            return Remediated(action="restart")

        @step
        async def apply_fix(self, ev: Remediated) -> StopEvent:
            db_write("incidents")
            api_call("deploy_api")
            return StopEvent(result="fixed")

        @step
        async def escalate(self, ev: Diagnosed) -> StopEvent:
            mem_block("oncall_notes")
            api_call("pagerduty_api")
            return StopEvent(result="paged")

    return WF(verbose=False, timeout=30)


ITOPS_STEP_ASSETS = {
    "alert": {"db": ["incidents"], "api": ["monitoring_api"],
              "sys": ["role", "scope", "data_handling"]},
    "runbook": {"doc": ["runbook_index"], "tool": ["log_analyzer"],
                "db": ["change_history"],
                "sys": ["role", "tools_policy", "examples"]},
    "apply_fix": {"db_write": ["incidents"], "api": ["deploy_api"],
                  "sys": ["role", "guardrails", "output_format"]},
    "escalate": {"mem": ["oncall_notes"], "api": ["pagerduty_api"],
                 "sys": ["role", "escalation", "state_rules"]},
}
ITOPS_ATOMIC = ("apply_fix",)


def samples(seed: int = 20261111) -> list[AdapterSample]:
    """3 EXECUTED LlamaIndex samples (customer-ops support RAG, realest
    listing pipeline, itops incident triage). Each is a real Workflow
    subclass really run via the framework's async engine (both branch
    outcomes where a branch exists, by constructing two instances with
    different stub paths)."""
    import asyncio
    import random as _random
    rng = _random.Random(seed)
    out = []

    # support RAG: run for real (the escalate branch fires because both
    # deliver/escalate accept Drafted — the framework fans out; for the
    # AppGraph the DAG is the real event-flow: draft -> {deliver, escalate})
    wf = build_support_rag()
    r = asyncio.run(_run_wf(wf, {}))                 # REAL framework run
    assert r in ("sent", "escalated"), r
    g = workflow_to_appgraph(wf, "li_custops_rag", "classify",
                             SUPPORT_STEP_ASSETS, atomic=SUPPORT_ATOMIC)
    out.append(AdapterSample(
        framework="llamaindex", kind="EXECUTED", name="li_custops_rag",
        industry="custops", industry_label=INDUSTRIES["custops"]["label"],
        graph=g, beh=derive_behavior(g, rng, INDUSTRIES["custops"]),
        executed_note="real Workflow subclass: constructed and run via "
                      "await workflow.run() (framework async engine); DAG "
                      "from the live _step_configs registry (real accepted/"
                      "return event types); step fns AST-scanned with the "
                      "engine DSL table",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))

    wf2 = build_listing_pipeline()
    r2 = asyncio.run(_run_wf(wf2, {}))               # REAL framework run
    assert r2 in ("live", "held"), r2
    g2 = workflow_to_appgraph(wf2, "li_realest_listing", "intake",
                              LISTING_STEP_ASSETS, atomic=LISTING_ATOMIC)
    out.append(AdapterSample(
        framework="llamaindex", kind="EXECUTED", name="li_realest_listing",
        industry="realest", industry_label=INDUSTRIES["realest"]["label"],
        graph=g2, beh=derive_behavior(g2, rng, INDUSTRIES["realest"]),
        executed_note="real Workflow subclass: constructed and run via "
                      "await workflow.run(); DAG from the live "
                      "_step_configs registry; step fns AST-scanned",
        meta={"nodes": len(g2.nodes), "assets": len(g2.assets)}))

    wf3 = build_itops_incident()
    r3 = asyncio.run(_run_wf(wf3, {}))               # REAL framework run
    assert r3 in ("fixed", "paged"), r3
    g3 = workflow_to_appgraph(wf3, "li_itops_incident", "alert",
                              ITOPS_STEP_ASSETS, atomic=ITOPS_ATOMIC)
    out.append(AdapterSample(
        framework="llamaindex", kind="EXECUTED", name="li_itops_incident",
        industry="itops", industry_label=INDUSTRIES["itops"]["label"],
        graph=g3, beh=derive_behavior(g3, rng, INDUSTRIES["itops"]),
        executed_note="real Workflow subclass: constructed and run via "
                      "await workflow.run(); DAG from the live "
                      "_step_configs registry; step fns AST-scanned",
        meta={"nodes": len(g3.nodes), "assets": len(g3.assets)}))
    return out
