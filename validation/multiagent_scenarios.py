"""Multi-agent static-conformance corpus - deterministic, ZERO model calls.

What this measures: the multi-agent MACHINERY (static layers only) -
  - handoff delivery (payload reaches the receiving agent's next step)
  - handoff error pivots (error handoffs force the cold path)
  - shared-block visibility with Letta semantics (one update, every agent's
    next compile sees it; frozen blocks refuse updates)
  - per-agent isolation (no cross-agent context bleed, parallel preload
    windows never cross-contaminate)
  - per-agent policy overrides (never_include / always_keep / include_peers)
  - agents-as-tools: OpenAI Agents SDK span shapes (duck-typed fixtures at
    the documented mapping seam) map to canonical events and drive the
    receiving agent's run

Selections are GOLD-LABELED and played through GoldBackend at the
documented SelectorBackend seam. This is a conformance suite for the
STATIC machinery - it is NOT a model-intelligence benchmark; model
selection quality stays the daily single-agent validation loop's job
until the 8B fine-tune exists.

Run:  python3 -m validation.multiagent_scenarios [--write]
Exit: 0 = every conformance check passed; 1 = any failure.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from compiler import Catalog, CatalogItem, DeveloperPolicy, MemoryBlock
from engine import AgentSpec, JitEngine, MultiAgentCoordinator
from model.prompt import Selection
from otel.canonical import EventKind
from otel.mappings.openai_agents import JITAgentsSdkProcessor

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "multiagent"


# ---------------------------------------------------------------- fixtures
def _item(iid: str, name: str, desc: str, tokens: int = 120) -> CatalogItem:
    return CatalogItem(id=iid, kind="tool", name=name, description=desc,
                       tokens=tokens, content=f"{name.upper()} PAYLOAD "
                       f"({iid}) — {desc}")


def _cat(*items: CatalogItem) -> Catalog:
    return Catalog(list(items))


class GoldBackend:
    """Deterministic selector backend at the documented seam. Routes by the
    agent NAME + step_number carried in the frozen USER layout - which also
    proves agent identity rides the prompt contract unchanged."""

    def __init__(self, gold: dict[tuple[str, int], Selection]):
        self.gold = gold
        self.calls = 0

    def select(self, user_prompt: str, catalog_ids: set[str]) -> Selection:
        self.calls += 1
        payload = json.loads(user_prompt)
        name = payload["agent"]["name"]
        step = payload["step_number"]
        return self.gold.get((name, step), Selection())


# ---------------------------------------------------------------- actions
@dataclass
class Step:
    agent_id: str
    step_number: int
    user_message: str = ""
    gold: list[str] = field(default_factory=list)
    handoff_from: str = ""                # expect a handoff payload from X
    source: str = ""                      # model | preload | auto (""=skip)
    contains: list[str] = field(default_factory=list)   # item ids expected
    excludes: list[str] = field(default_factory=list)   # ids that must NOT
    block_contains: dict[str, str] = field(default_factory=dict)


@dataclass
class Handoff:
    from_agent: str
    to_agent: str
    payload: str
    is_error: bool = False


@dataclass
class Fanout:
    steps: dict[str, int]                                # agent -> step
    gold: dict[str, list[str]]                           # agent -> ids
    user_messages: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class SharedUpdate:
    block: str
    content: str


@dataclass
class SharedUpdateRefused:
    block: str
    content: str


@dataclass
class SdkSpans:
    """Duck-typed OpenAI Agents SDK span fixtures (documented seam: the
    processor never imports the SDK; these shapes mirror the SDK's span
    objects: .span_id/.trace_id/.parent_id/.group_id + .data.type/.name/...)."""
    spans: list[dict]


@dataclass
class SdkSpanDriven:
    """OpenAI Agents SDK spans replayed in TRUE lifecycle order with
    emit_step_boundaries=True: the SPAN STREAM drives the engine's
    per-step cycle (derived STEP_BOUNDARY at every LLM-turn start,
    handoffs bridged into the receiving agent's run) with ZERO
    coordinator begin_agent_step calls - step cadence from OTel, not
    host wiring.

    events: ("start"|"end", span) in real SDK order (children start and
    end while their parent agent span is open)
    expect_steps: agent -> engine step count the span stream advanced
    expect_source: agent -> selection_source of the agent's last step
    expect_outcome: agent -> substring the agent's last-step
    last_action_outcome must contain (handoff contract)
    """
    events: list[tuple[str, object]]
    expect_steps: dict[str, int]
    expect_source: dict[str, str] = field(default_factory=dict)
    expect_outcome: dict[str, str] = field(default_factory=dict)


@dataclass
class Scenario:
    scenario_id: str
    industry: str
    kind: str
    task: str
    agents: list[AgentSpec]
    catalog: Catalog
    policy: DeveloperPolicy
    shared_blocks: list[MemoryBlock]
    gold: dict[tuple[str, int], Selection]
    actions: list[object]


def _sdk_span(span_id: str, parent_id: str, span_type: str, name: str,
              trace_id: str, **data_fields) -> object:
    """Build one duck-typed SDK span object."""
    data = type("Data", (), {"type": span_type, "name": name, **data_fields})()
    return type("Span", (), {"span_id": span_id, "trace_id": trace_id,
                             "parent_id": parent_id, "group_id": "",
                             "data": data})()


# ---------------------------------------------------------------- scenarios
def _clinic() -> Scenario:
    cat = _cat(_item("T1", "schedule_slot", "book a clinic slot"),
               _item("T2", "patient_record", "full patient history"),
               _item("T3", "order_imaging", "create imaging order"),
               _item("T4", "imaging_viewer", "open DICOM viewer"),
               _item("T5", "care_plan_template", "care plan skeleton"),
               _item("T6", "billing_codes", "CPT billing codes"))
    pol = DeveloperPolicy(
        memory_blocks=[MemoryBlock(name="persona",
                                   content="You are a clinic operations "
                                           "agent.")],
        always_keep=["T2"])
    gold = {("triage", 1): Selection(include=["T1"]),
            ("imaging", 1): Selection(include=["T4"]),
            ("planner", 1): Selection(include=["T5"])}
    return Scenario(
        scenario_id="ma_clinic_triage", industry="healthcare",
        kind="sequential-handoff",
        task="Handle a chest-paint patient end to end",
        agents=[AgentSpec("triage", "triage", role="intake"),
                AgentSpec("imaging", "imaging", role="radiology"),
                AgentSpec("planner", "planner", role="care planning")],
        catalog=cat, policy=pol,
        shared_blocks=[MemoryBlock(name="patient_summary",
                                   content="52M, hypertension, penicillin "
                                           "allergy")],
        gold=gold,
        actions=[
            Step("triage", 1, "patient reports chest pain", gold=["T1"],
                 contains=["T2", "M:patient_summary", "M:persona"]),
            Handoff("triage", "imaging", "order chest CT; contrast ok"),
            Step("imaging", 1, gold=["T4"], handoff_from="triage",
                 contains=["T2"]),
            Handoff("imaging", "planner",
                    "CT: small pleural effusion, recommend follow-up in 2w"),
            Step("planner", 1, gold=["T5"], handoff_from="imaging",
                 contains=["T2"]),
        ])


def _logistics() -> Scenario:
    cat = _cat(_item("T1", "dispatch_board", "live dispatch board"),
               _item("T2", "route_optimizer", "multi-stop route optimizer"),
               _item("T3", "customs_forms", "customs declaration forms"),
               _item("T4", "cost_model", "lane cost model"),
               _item("T5", "driver_comms", "message drivers"),
               _item("T6", "duty_rates", "tariff lookup"),
               _item("T7", "dispatch_report", "daily dispatch report"))
    pol = DeveloperPolicy(memory_blocks=[])
    gold = {("dispatcher", 1): Selection(include=["T1"],
                                         preload_next=["T7"]),
            ("dispatcher", 2): Selection(include=["T7"]),
            ("router", 1): Selection(include=["T2"]),
            ("customs", 1): Selection(include=["T3", "T6"]),
            ("costing", 1): Selection(include=["T4"])}
    return Scenario(
        scenario_id="ma_logistics_fanout", industry="logistics",
        kind="parallel-fanout",
        task="Ship 3 pallets JFK->Rotterdam today",
        agents=[AgentSpec("dispatcher", "dispatcher", role="orchestrator"),
                AgentSpec("router", "router", role="routing"),
                AgentSpec("customs", "customs", role="customs"),
                AgentSpec("costing", "costing", role="costing")],
        catalog=cat, policy=pol, shared_blocks=[],
        gold=gold,
        actions=[
            Step("dispatcher", 1, "ship 3 pallets today", source="model"),
            Fanout({"router": 1, "customs": 1, "costing": 1},
                   gold={"router": ["T2"], "customs": ["T3", "T6"],
                         "costing": ["T4"]},
                   sources={"router": "model", "customs": "model",
                            "costing": "model"}),
            Step("dispatcher", 2, source="preload"),
        ])


def _finance() -> Scenario:
    cat = _cat(_item("T1", "exposure_calc", "counterparty exposure engine"),
               _item("T2", "market_feed", "live market data feed"),
               _item("T3", "report_template", "risk report template"),
               _item("T4", "audit_trail", "immutable audit log"))
    pol = DeveloperPolicy(memory_blocks=[])
    gold = {("analyst", 1): Selection(include=["T1", "T2"]),
            ("writer", 1): Selection(include=["T3"])}
    return Scenario(
        scenario_id="ma_finance_sharedblock", industry="finance",
        kind="shared-block",
        task="Produce the weekly counterparty risk report",
        agents=[AgentSpec("analyst", "analyst", role="exposure analysis"),
                AgentSpec("writer", "writer", role="report writing")],
        catalog=cat, policy=pol,
        shared_blocks=[MemoryBlock(name="risk_register",
                                   content="no entries yet"),
                       MemoryBlock(name="compliance_rules",
                                   content="MiFID II reporting rules",
                                   update_policy="frozen")],
        gold=gold,
        actions=[
            Step("analyst", 1, "compute weekly exposure", gold=["T1", "T2"],
                 block_contains={"M:risk_register": "no entries yet"}),
            SharedUpdate("risk_register",
                         "ESG exposure 12.4M EUR; counterparty X overdue 3d"),
            Step("writer", 1, "write the report", gold=["T3"],
                 block_contains={"M:risk_register": "12.4M"}),
            SharedUpdateRefused("compliance_rules", "rules relaxed"),
        ])


def _support() -> Scenario:
    cat = _cat(_item("T1", "kb_search", "knowledge base search"),
               _item("T2", "payment_logs", "payment webhook logs"),
               _item("T3", "escalation_runbook", "escalation runbook"),
               _item("T4", "refund_tool", "issue refund"))
    pol = DeveloperPolicy(memory_blocks=[])
    gold = {("tier1", 1): Selection(include=["T1"], preload_next=["T4"]),
            ("specialist", 1): Selection(include=["T2"]),
            ("tier1", 2): Selection(include=["T3", "T1"])}
    # tier1's step-1 selection preloads the refund tool for step 2 - the
    # error handoff must INVALIDATE that prediction (guard_error -> cold
    # path), which is exactly what the error-pivot check asserts
    return Scenario(
        scenario_id="ma_support_error_pivot", industry="saas-support",
        kind="handoff-error-pivot",
        task="Customer: webhooks failing with 500",
        agents=[AgentSpec("tier1", "tier1", role="frontline"),
                AgentSpec("specialist", "specialist", role="payments")],
        catalog=cat, policy=pol, shared_blocks=[],
        gold=gold,
        actions=[
            Step("tier1", 1, "webhook 500s since 9am", gold=["T1"]),
            Handoff("tier1", "specialist", "payment webhook endpoint 500"),
            Step("specialist", 1, gold=["T2"], handoff_from="tier1"),
            Handoff("specialist", "tier1",
                    "endpoint revoked by provider — not fixable at tier 2",
                    is_error=True),
            Step("tier1", 2, source="model", handoff_from="specialist",
                 gold=["T3"]),
        ])


def _research() -> Scenario:
    cat = _cat(_item("T1", "web_search_tool", "web search"),
               _item("T2", "citation_db", "citation database"),
               _item("T3", "outline_tool", "document outliner"))
    pol = DeveloperPolicy(memory_blocks=[])
    gold = {("main", 1): Selection(include=["T1"]),
            ("searcher", 1): Selection(include=["T2"])}
    trace = "trace_" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
    return Scenario(
        scenario_id="ma_research_agents_as_tools", industry="research",
        kind="agents-as-tools",
        task="Write a brief on JIT context engines",
        agents=[AgentSpec("main", "main", role="orchestrator"),
                AgentSpec("searcher", "searcher", role="subagent")],
        catalog=cat, policy=pol, shared_blocks=[],
        gold=gold,
        actions=[
            Step("main", 1, "research JIT context engines", gold=["T1"]),
            SdkSpans(spans=[
                _sdk_span("span-main-01", "", "agent", "main", trace),
                _sdk_span("span-fn-01", "span-main-01", "function",
                          "web_search_tool", trace),
                _sdk_span("span-ho-01", "span-main-01", "handoff", "",
                          trace, from_agent="main", to_agent="searcher",
                          input="find primary sources on JIT context"),
                _sdk_span("span-sub-01", "", "agent", "searcher", trace),
                _sdk_span("span-gen-01", "span-sub-01", "generation",
                          "searcher-llm", trace,
                          input="find primary sources", output="12 sources",
                          input_tokens=210, output_tokens=64),
            ]),
            Step("searcher", 1, gold=["T2"], handoff_from="main"),
        ])


def _span_driven() -> Scenario:
    """Span-driven steps: an OpenAI Agents SDK trace (2 LLM turns of
    `main`, then a handoff to `searcher`, then its LLM turn) advances the
    engine runs BY ITSELF - gold selections route through the standard
    prompt contract, main's turn 2 rides the PRELOAD swap-in (the window
    survives span-driven boundaries), and the handoff payload lands in
    the receiving agent's first compiled step."""
    cat = _cat(_item("T1", "web_search_tool", "web search"),
               _item("T2", "citation_db", "citation database"),
               _item("T3", "draft_tool", "draft assembler"))
    pol = DeveloperPolicy(memory_blocks=[])
    gold = {("main", 1): Selection(include=["T1"], preload_next=["T3"]),
            ("searcher", 1): Selection(include=["T2"])}
    trace = "trace_" + "b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6a7b8"
    m = _sdk_span("span-sd-main", "", "agent", "main", trace)
    g1 = _sdk_span("span-sd-g1", "span-sd-main", "generation",
                   "main-llm", trace, output="found leads")
    g2 = _sdk_span("span-sd-g2", "span-sd-main", "generation",
                   "main-llm", trace, output="draft ready")
    h = _sdk_span("span-sd-ho", "span-sd-main", "handoff", "", trace,
                  from_agent="main", to_agent="searcher",
                  input="verify citations")
    s = _sdk_span("span-sd-sub", "", "agent", "searcher", trace)
    g3 = _sdk_span("span-sd-g3", "span-sd-sub", "generation",
                   "searcher-llm", trace, output="verified")
    return Scenario(
        scenario_id="ma_research_span_driven", industry="research",
        kind="span-driven-steps",
        task="Write a brief on JIT context engines",
        agents=[AgentSpec("main", "main", role="orchestrator"),
                AgentSpec("searcher", "searcher", role="subagent")],
        catalog=cat, policy=pol, shared_blocks=[], gold=gold,
        actions=[
            SdkSpanDriven(
                events=[
                    ("start", m), ("start", g1), ("end", g1),
                    ("start", g2), ("end", g2),
                    ("start", h), ("end", h), ("end", m),
                    ("start", s), ("start", g3), ("end", g3), ("end", s),
                ],
                expect_steps={"main": 2, "searcher": 1},
                expect_source={"main": "preload", "searcher": "model"},
                expect_outcome={"searcher": "[handoff from main]"},
            ),
        ])


def _marketing() -> Scenario:
    cat = _cat(_item("T1", "compliance_check", "brand compliance linter"),
               _item("T2", "brand_voice", "brand voice guide"),
               _item("T3", "style_guide", "visual style guide"),
               _item("T4", "draft_templates", "campaign draft templates"))
    pol = DeveloperPolicy(always_keep=["T2"], memory_blocks=[])
    gold = {("brand_guard", 1): Selection(include=["T1", "T4"]),
            ("creative", 1): Selection(include=["T4"])}
    return Scenario(
        scenario_id="ma_marketing_overrides", industry="marketing",
        kind="per-agent-policy",
        task="Launch the Q4 campaign",
        agents=[AgentSpec("brand_guard", "brand_guard", role="compliance",
                          never_include=["T4"], include_peers=False),
                AgentSpec("creative", "creative", role="copywriting",
                          always_keep=["T3"])],
        catalog=cat, policy=pol, shared_blocks=[],
        gold=gold,
        actions=[
            Step("brand_guard", 1, "check the campaign draft", gold=["T1"],
                 contains=["T2"], excludes=["T4", "M:workflow_peers"]),
            Step("creative", 1, "draft the campaign", gold=["T4"],
                 contains=["T2", "T3", "M:workflow_peers"]),
        ])


def build_scenarios() -> list[Scenario]:
    return [_clinic(), _logistics(), _finance(), _support(), _research(),
            _span_driven(), _marketing()]


# ---------------------------------------------------------------- runner
def p_out(pair) -> str:
    return (pair[1] or {}).get("output", "")


def _check(rows: list, scenario: str, kind: str, action: str, check: str,
           ok: bool, detail: str = "") -> None:
    rows.append({"scenario": scenario, "kind": kind, "action": action,
                 "check": check, "ok": bool(ok), "detail": detail})


def _grade_step(rows: list, sc: Scenario, act: Step, result) -> None:
    tag = f"step:{act.agent_id}:{act.step_number}"
    ids = result.agent_context.item_ids
    if act.gold:
        missing = [g for g in act.gold if g not in ids]
        _check(rows, sc.scenario_id, sc.kind, tag, "gold_delivered",
               not missing, f"missing={missing}" if missing else "")
    if act.handoff_from:
        outcome = result.state.last_action_outcome
        _check(rows, sc.scenario_id, sc.kind, tag, "handoff_delivered",
               f"[handoff from {act.handoff_from}]" in outcome,
               outcome[:80])
    if act.source:
        _check(rows, sc.scenario_id, sc.kind, tag, "selection_source",
               result.selection_source == act.source,
               f"got={result.selection_source} want={act.source}")
    for iid in act.contains:
        _check(rows, sc.scenario_id, sc.kind, tag, f"contains:{iid}",
               iid in ids)
    for iid in act.excludes:
        _check(rows, sc.scenario_id, sc.kind, tag, f"excludes:{iid}",
               iid not in ids)
    if act.block_contains:
        contents = {b.item_id: b.content
                    for b in result.agent_context.blocks}
        for iid, sub in act.block_contains.items():
            _check(rows, sc.scenario_id, sc.kind, tag,
                   f"block_content:{iid}", sub in contents.get(iid, ""),
                   contents.get(iid, "")[:80])


def run_conformance(write: bool = False) -> dict:
    rows: list[dict] = []
    summary: dict = {}
    for sc in build_scenarios():
        backend = GoldBackend(sc.gold)
        engine = JitEngine(sc.catalog, sc.policy, backend)
        coord = MultiAgentCoordinator(engine, sc.catalog, sc.policy)
        coord.create_workflow(sc.scenario_id, sc.task, sc.agents,
                              shared_blocks=sc.shared_blocks)
        n_before = len(rows)
        for act in sc.actions:
            if isinstance(act, Step):
                res = coord.begin_agent_step(
                    sc.scenario_id, act.agent_id, act.step_number,
                    act.user_message or None)
                _grade_step(rows, sc, act, res)
            elif isinstance(act, Handoff):
                rec = coord.record_handoff(
                    sc.scenario_id, act.from_agent, act.to_agent,
                    act.payload, is_error=act.is_error)
                _check(rows, sc.scenario_id, sc.kind,
                       f"handoff:{act.from_agent}->{act.to_agent}",
                       "recorded", rec.payload == act.payload
                       and rec.is_error == act.is_error)
            elif isinstance(act, Fanout):
                res = coord.run_parallel(sc.scenario_id, act.steps,
                                         act.user_messages)
                for aid, r in res.items():
                    _grade_step(rows, sc, Step(
                        agent_id=aid, step_number=act.steps[aid],
                        gold=act.gold.get(aid, []),
                        source=act.sources.get(aid, "")), r)
            elif isinstance(act, SharedUpdate):
                b = coord.update_shared_block(sc.scenario_id, act.block,
                                              act.content)
                _check(rows, sc.scenario_id, sc.kind,
                       f"shared_update:{act.block}", "updated",
                       act.content in b.content)
            elif isinstance(act, SharedUpdateRefused):
                try:
                    coord.update_shared_block(sc.scenario_id, act.block,
                                              act.content)
                    ok, detail = False, "frozen block was mutated"
                except PermissionError:
                    ok, detail = True, "refused"
                _check(rows, sc.scenario_id, sc.kind,
                       f"frozen_refused:{act.block}", "frozen_refused",
                       ok, detail)
            elif isinstance(act, SdkSpans):
                # host-side adapter sink: namespaces SDK events into the
                # workflow so mapped runs land on the coordinator's agents
                captured: list = []

                def sink(ev, payloads, _wf=sc.scenario_id,
                         _cap=captured):
                    ev.workflow_id = _wf
                    ev.run_id = f"{_wf}::{ev.agent_id or ev.run_id}"
                    _cap.append((ev, payloads))
                    engine.ingest_event(ev, payloads)

                proc = JITAgentsSdkProcessor(sink)
                # start all spans in order, end child-first (the SDK ends
                # children before their parent agent spans)
                for sp in act.spans:
                    proc.on_span_start(sp)
                for sp in reversed(act.spans):
                    proc.on_span_end(sp)
                _check(rows, sc.scenario_id, sc.kind, "sdk_spans",
                       "mapped", proc.stats["spans_mapped"]
                       == len(act.spans)
                       and proc.stats["spans_skipped"] == 0,
                       json.dumps(proc.stats))
                ho = [(ev, p) for ev, p in captured
                      if ev.kind is EventKind.AGENT_HANDOFF]
                _check(rows, sc.scenario_id, sc.kind, "sdk_spans",
                       "handoff_to_receiving_agent",
                       len(ho) == 1 and ho[0][0].agent_id == "searcher"
                       and "[handoff from main]" in p_out(ho[0]),
                       f"n={len(ho)} out={p_out(ho[0])[:60] if ho else ''}")
                llm = [ev for ev, _ in captured
                       if ev.kind is EventKind.LLM_CALL]
                _check(rows, sc.scenario_id, sc.kind, "sdk_spans",
                       "generation_traced",
                       any(ev.tokens_in == 210 and ev.tokens_out == 64
                           and ev.agent_id == "searcher" for ev in llm),
                       f"n={len(llm)}")
            elif isinstance(act, SdkSpanDriven):
                # span-driven steps: the SAME adapter sink (coordinator
                # run convention), but the processor emits boundaries and
                # bridges - the span stream alone advances the engine runs
                steps_before = coord.stats["steps"]
                captured: list = []

                def sink(ev, payloads, _wf=sc.scenario_id,
                         _cap=captured):
                    ev.workflow_id = _wf
                    ev.run_id = f"{_wf}::{ev.agent_id or ev.run_id}"
                    _cap.append((ev, payloads))
                    engine.ingest_event(ev, payloads)

                proc = JITAgentsSdkProcessor(sink,
                                             emit_step_boundaries=True)
                n_spans = len({sp.span_id for _, sp in act.events})
                for op, sp in act.events:
                    (proc.on_span_start if op == "start"
                     else proc.on_span_end)(sp)
                boundaries = [ev for ev, _ in captured
                              if ev.kind is EventKind.STEP_BOUNDARY]
                _check(rows, sc.scenario_id, sc.kind, "sdk_span_driven",
                       "boundaries_derived",
                       len(boundaries) == sum(act.expect_steps.values())
                       and all(ev.step_number is None for ev in boundaries)
                       and all(ev.attributes.get("agents_sdk.step_source")
                               == "derived_llm_turn" for ev in boundaries),
                       f"n={len(boundaries)}")
                _check(rows, sc.scenario_id, sc.kind, "sdk_span_driven",
                       "mapping_clean",
                       proc.stats["spans_mapped"] == n_spans
                       and proc.stats["spans_skipped"] == 0
                       and proc.stats["handoff_bridges"] == 1,
                       json.dumps(proc.stats))
                for aid, want in act.expect_steps.items():
                    run_id = f"{sc.scenario_id}::{aid}"
                    res = engine.runs.get(run_id)
                    cur = res.current if res is not None else None
                    _check(rows, sc.scenario_id, sc.kind, "sdk_span_driven",
                           f"steps_from_spans:{aid}",
                           cur is not None
                           and cur.state.step_number == want,
                           f"step={cur.state.step_number if cur else None}"
                           f" want={want}")
                    if aid in act.expect_source:
                        _check(rows, sc.scenario_id, sc.kind,
                               "sdk_span_driven",
                               f"selection_source:{aid}",
                               cur is not None
                               and cur.selection_source
                               == act.expect_source[aid],
                               f"got={cur.selection_source if cur else None}")
                    if aid in act.expect_outcome:
                        out = (cur.state.last_action_outcome
                               if cur is not None else "")
                        _check(rows, sc.scenario_id, sc.kind,
                               "sdk_span_driven",
                               f"handoff_delivered:{aid}",
                               act.expect_outcome[aid] in out, out[:80])
                _check(rows, sc.scenario_id, sc.kind, "sdk_span_driven",
                       "coordinator_bypassed",
                       coord.stats["steps"] == steps_before,
                       f"steps={coord.stats['steps']} - cadence came from "
                       f"the span stream, not begin_agent_step wiring")
        n_checks = len(rows) - n_before
        passed = sum(1 for r in rows[n_before:] if r["ok"])
        summary[sc.scenario_id] = {"kind": sc.kind, "industry": sc.industry,
                                   "checks": n_checks, "passed": passed}

    total = len(rows)
    passed = sum(1 for r in rows if r["ok"])
    by_kind: dict[str, dict[str, int]] = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"passed": 0, "total": 0})
        k["total"] += 1
        if r["ok"]:
            k["passed"] += 1
    result = {
        "suite": "multiagent-static-conformance",
        "what_it_measures": "static multi-agent machinery (handoffs, shared "
                            "blocks, isolation, overrides, SDK mapping) - "
                            "NOT model intelligence",
        "date": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "scenarios": summary,
        "by_kind": by_kind,
        "checks_passed": passed,
        "checks_total": total,
        "all_pass": passed == total,
        "failed": [r for r in rows if not r["ok"]],
    }
    if write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        day = datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
        out = RESULTS_DIR / f"{day}-static.json"
        out.write_text(json.dumps({**result, "rows": rows}, indent=1,
                                  sort_keys=True))
        result["written"] = str(out)
    return result


def main() -> int:
    write = "--write" in sys.argv
    r = run_conformance(write=write)
    for sid, s in r["scenarios"].items():
        print(f"{'PASS' if s['passed'] == s['checks'] else 'FAIL'}  "
              f"{sid} ({s['kind']}, {s['industry']}): "
              f"{s['passed']}/{s['checks']} checks")
    for row in r["failed"]:
        print(f"  FAILED {row['scenario']} {row['action']} "
              f"{row['check']}: {row['detail']}")
    print(f"\nmulti-agent static conformance: {r['checks_passed']}/"
          f"{r['checks_total']} checks, all_pass={r['all_pass']}")
    if "written" in r:
        print(f"written: {r['written']}")
    return 0 if r["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
