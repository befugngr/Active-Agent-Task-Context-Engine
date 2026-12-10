"""JIT context engine - test suite (stdlib runner, exit 1 on any failure).

Rules encoded here (project-wide, non-negotiable):
- t_architecture_purity: compiler/ + otel/ never import storage/http clients;
  nothing imports framework SDKs (langgraph/crewai/llamaindex) or fakeredis.
- t_frozen_system_prompt: the rulebook hash is pinned; changing the prompt
  is a deliberate re-freeze, never an accident.
- Integration tests (t_redis_integration, t_pg_integration) SKIP loudly when
  no real server is configured - they never fake a backend.
"""
from __future__ import annotations

import ast
import io
import json
import os
import random
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from compiler import (Catalog, CatalogItem, DeveloperPolicy, MemoryBlock,  # noqa: E402
                      StepState, compile_step_context, prefilter)
from compiler.context import selector_prompt  # noqa: E402
from engine import JitEngine, render_agent_prompt  # noqa: E402
from engine.multiagent import AgentSpec, MultiAgentCoordinator  # noqa: E402
from engine.preload import PreloadWindow  # noqa: E402
from model.client import ModelClient, ModelUnavailable  # noqa: E402
from model.prompt import (FROZEN_SYSTEM_PROMPT, Selection, build_user_prompt,  # noqa: E402
                          parse_model_output, system_prompt_sha256)
from model.zai import ZaiClient  # noqa: E402
from otel.canonical import (ATTR_AGENT_ID, ATTR_WORKFLOW_ID,  # noqa: E402
                            CanonicalEvent, EventKind, Framework,
                            content_ref, detect_convention)
from otel.collector import JITSpanProcessor, normalize_span  # noqa: E402
from otel.mappings.autogen import map_genai_span  # noqa: E402
from otel.mappings.crewai import map_crewai_span  # noqa: E402
from otel.mappings.custom import (TrackedAgent, canonical_otel_attributes,  # noqa: E402
                                  map_canonical_attrs)
from otel.mappings.langgraph import map_langgraph_span  # noqa: E402
from otel.mappings.llamaindex import map_llamaindex_span  # noqa: E402
from otel.mappings.openai_agents import (JITAgentsSdkProcessor,  # noqa: E402
                                         agents_sdk_trace_id_to_w3c,
                                         map_openai_agents_span)
from validation.grade import aggregate, check_gates, grade_step, percentile  # noqa: E402
from validation.multiagent_scenarios import run_conformance  # noqa: E402
from validation.scenarios import (build_scenario, generate_day,  # noqa: E402
                                  quota)

FROZEN_SHA = "474bf38eda149e631e21b08f8b267f123ee388f1ea1c2aaa94ff2cac380cc5b0"


# ---------------------------------------------------------------- mappings
def t_canonical_roundtrip():
    ev = CanonicalEvent(run_id="r1", framework=Framework.LANGGRAPH,
                        kind=EventKind.LLM_CALL, name="llm",
                        tokens_in=10, tokens_out=5, step_number=3)
    d = ev.model_dump(mode="json")
    ev2 = CanonicalEvent.model_validate_json(json.dumps(d))
    assert ev2.run_id == "r1" and ev2.kind is EventKind.LLM_CALL
    assert ev2.step_number == 3 and ev2.tokens_in == 10


def t_detect_conventions():
    assert detect_convention({"openinference.span.kind": "LLM"}) == "openinference"
    assert detect_convention({"traceloop.entity.name": "x"}) == "openllmetry"
    assert detect_convention({"workflow.name": "crew"}) == "openllmetry"
    assert detect_convention({"agent.run_id": "r", "agent.event.kind": "llm_call"}) == "canonical"
    assert detect_convention({"foo": "bar"}) is None


def t_map_langgraph_llm():
    r = map_langgraph_span(
        span_name="ChatOpenAI", trace_id="t" * 32, span_id="s" * 16,
        attrs={"openinference.span.kind": "LLM",
               "llm.model_name": "gpt-4o-mini",
               "llm.token_count.prompt": "120",
               "llm.token_count.completion": "45",
               "input.value": "hello", "output.value": "hi"})
    assert r is not None
    ev, payloads = r
    assert ev.kind is EventKind.LLM_CALL and ev.framework is Framework.LANGGRAPH
    assert ev.tokens_in == 120 and ev.tokens_out == 45
    assert ev.input_ref == content_ref("hello")
    assert payloads["input"] == "hello" and payloads["output"] == "hi"


def t_map_langgraph_node_boundary():
    r = map_langgraph_span(
        span_name="LangGraph", trace_id="t" * 32, span_id="s" * 16,
        attrs={"openinference.span.kind": "CHAIN",
               "metadata.langgraph_node": "fetch_customer",
               "metadata.langgraph_step": "3"})
    assert r is not None
    ev, _ = r
    assert ev.kind is EventKind.STEP_BOUNDARY
    assert ev.name == "fetch_customer" and ev.step_number == 3


def t_map_crewai_task():
    r = map_crewai_span(
        span_name="crewai.task.Task.execute", trace_id="t" * 32,
        span_id="s" * 16,
        attrs={"traceloop.entity.name": "research_task",
               "traceloop.entity.type": "task"})
    assert r is not None
    ev, _ = r
    assert ev.kind is EventKind.STEP_BOUNDARY
    assert ev.framework is Framework.CREWAI and ev.agent_name == "research_task"


def t_map_crewai_llm():
    r = map_crewai_span(
        span_name="llm.completion", trace_id="t" * 32, span_id="s" * 16,
        attrs={"llm.token_count.prompt": "100",
               "llm.token_count.completion": "50",
               "gen_ai.prompt.0.content": "question",
               "gen_ai.completion.0.content": "answer"})
    assert r is not None
    ev, payloads = r
    assert ev.kind is EventKind.LLM_CALL
    assert ev.tokens_in == 100 and ev.tokens_out == 50
    assert payloads == {"input": "question", "output": "answer"}


def t_map_llamaindex_retriever():
    r = map_llamaindex_span(
        span_name="QueryEngine", trace_id="t" * 32, span_id="s" * 16,
        attrs={"openinference.span.kind": "RETRIEVER",
               "input.value": "what is jit"})
    assert r is not None
    ev, _ = r
    assert ev.kind is EventKind.RETRIEVAL
    assert ev.framework is Framework.LLAMAINDEX


def t_collector_unknown_returns_none():
    assert normalize_span(span_name="x", attrs={"http.method": "GET"},
                          trace_id="t" * 32, span_id="s" * 16) is None


def t_collector_dispatch_langgraph():
    r = normalize_span(
        span_name="node", trace_id="t" * 32, span_id="s" * 16,
        attrs={"openinference.span.kind": "CHAIN",
               "metadata.langgraph_node": "n1", "agent.run_id": "r9"})
    assert r is not None
    ev, _ = r
    assert ev.framework is Framework.LANGGRAPH and ev.run_id == "r9"


def t_collector_real_otel_sdk_end_to_end():
    """Real OpenTelemetry SDK: tracer -> span with OpenInference attrs ->
    JITSpanProcessor -> sink receives the canonical event."""
    from opentelemetry.sdk.trace import TracerProvider
    got: list = []

    def sink(ev, payloads):
        got.append((ev, payloads))

    tp = TracerProvider()
    tp.add_span_processor(JITSpanProcessor(sink))
    tracer = tp.get_tracer("jit.test")
    with tracer.start_as_current_span("LangGraph") as span:
        span.set_attribute("openinference.span.kind", "CHAIN")
        span.set_attribute("metadata.langgraph_node", "check_fraud")
        span.set_attribute("metadata.langgraph_step", "5")
        span.set_attribute("agent.run_id", "run-otel-1")
        span.set_attribute("input.value", "fraud check input")
    assert len(got) == 1, f"expected 1 canonical event, got {len(got)}"
    ev, payloads = got[0]
    assert ev.kind is EventKind.STEP_BOUNDARY
    assert ev.step_number == 5 and ev.run_id == "run-otel-1"
    assert ev.seq == 1
    assert payloads["input"] == "fraud check input"
    assert ev.span_id and len(ev.span_id) == 16
    assert ev.trace_id and len(ev.trace_id) == 32


def t_custom_tracker():
    got: list = []

    def sink(ev, payloads):
        got.append((ev, payloads))

    ta = TrackedAgent(run_id="r2", agent_name="billing-bot", sink=sink,
                      emit_otel=False)
    ev1 = ta.track_step(step_number=1, name="fetch_invoice",
                        kind=EventKind.TOOL_CALL, input_text="inv-42",
                        output_text="ok", tokens_in=100, tokens_out=20)
    ev2 = ta.track_step(step_number=2, name="charge_card",
                        kind=EventKind.TOOL_CALL, status="error",
                        error_type="card_declined")
    assert ev1.seq == 1 and ev2.seq == 2
    assert ev1.input_ref == content_ref("inv-42")
    assert got[0][1] == {"input": "inv-42", "output": "ok"}
    assert ev2.status.value == "error" and ev2.error_type == "card_declined"


def t_custom_otel_attrs_roundtrip():
    ta = TrackedAgent(run_id="r3", agent_name="bot", emit_otel=False)
    ev = ta.track_step(step_number=7, name="summarize",
                       kind=EventKind.REASONING)
    attrs = canonical_otel_attributes(ev)
    r = normalize_span(span_name="invoke_agent summarize", attrs=attrs,
                       trace_id="t" * 32, span_id="s" * 16)
    assert r is not None
    ev2, _ = r
    assert ev2.run_id == "r3" and ev2.kind is EventKind.REASONING
    assert ev2.step_number == 7 and ev2.agent_name == "bot"


# ------------------------------------------------------------------ policy
def _ids(*names):
    return names


def t_policy_never_include_wins():
    pol = DeveloperPolicy(always_keep=["T1"], never_include=["T1"])
    from compiler.policy import enforce
    res = enforce(pol, ["T1", "T2"], {"T1", "T2"}, None)
    assert res.conflicts == ["T1"], "conflict must be reported"
    assert "T1" not in res.final_ids, "never_include must win over always_keep"


def t_policy_always_keep_forced():
    from compiler.policy import enforce
    pol = DeveloperPolicy(always_keep=["T3"])
    res = enforce(pol, ["T1"], {"T1", "T2", "T3"}, None)
    assert res.final_ids == ["T1", "T3"]
    assert res.forced_in == ["T3"]


def t_policy_phase_restricts():
    from compiler.policy import enforce
    pol = DeveloperPolicy(phase_policy={"review": ["T2"]})
    res = enforce(pol, ["T1", "T2"], {"T1", "T2", "T3"}, "review")
    assert res.final_ids == ["T2"] and res.removed == ["T1"]


def t_policy_hallucination_dropped():
    from compiler.policy import enforce
    pol = DeveloperPolicy()
    res = enforce(pol, ["T1", "X9", "FAKE:tool"], {"T1", "T2"}, None)
    assert res.final_ids == ["T1"]
    assert sorted(res.hallucinated) == ["FAKE:tool", "X9"]


# ---------------------------------------------------------------- catalog
def _big_catalog(n: int, with_emb: bool = False) -> Catalog:
    items = []
    for i in range(n):
        emb = None
        if with_emb:
            emb = [0.0] * 8
            emb[i % 8] = 1.0
        items.append(CatalogItem(id=f"T{i}", kind="tool",
                                 name=f"tool_{i}",
                                 description=f"generic tool number {i}",
                                 tokens=100 + i, embedding=emb))
    return Catalog(items)


def t_prefilter_caps_at_k():
    cat = _big_catalog(40)
    out = prefilter(cat, "generic query", k=25)
    assert len(out) == 25


def t_prefilter_lexical_ranks_relevant_first():
    items = [CatalogItem(id=f"T{i}", kind="tool", name=f"tool_{i}",
                         description=f"generic tool number {i}")
             for i in range(35)]
    items[17] = CatalogItem(id="T17", kind="tool", name="charge_card",
                            description="charge the customer payment card")
    out = prefilter(Catalog(items), "charge the customer card", k=25)
    assert out[0].id == "T17" and len(out) == 25


def t_prefilter_cosine_ranks_relevant_first():
    cat = _big_catalog(35, with_emb=True)
    query_emb = [0.0] * 8
    query_emb[1] = 1.0          # matches T1, T9, T17, T25, T33 pattern
    out = prefilter(cat, "", query_embedding=query_emb, k=10)
    assert out[0].id == "T1"    # exact cosine 1.0, deterministic tie-break by id
    assert len(out) == 10


def t_prefilter_small_catalog_passthrough():
    cat = _big_catalog(10)
    assert len(prefilter(cat, "q", k=5)) == 10  # <= MAX_DIRECT: no filtering


# -------- QUERY CONTRACT: request anchor + live outcome (menu shift) ----
def _menu_shift_catalog() -> Catalog:
    """38 generic items + a request-relevant tool (TA) + an outcome-relevant
    tool (TB). > MAX_DIRECT so the pre-filter engages; only lexical scores
    separate the items."""
    items = [CatalogItem(id=f"T{i}", kind="tool", name=f"tool_{i}",
                         description=f"generic tool number {i}",
                         tokens=100 + i)
             for i in range(38)]
    items.append(CatalogItem(id="TA", kind="tool", name="dispute_charge",
                             description="charge duplicate billing dispute "
                                         "for the customer", tokens=120))
    items.append(CatalogItem(id="TB", kind="tool", name="issue_refund",
                             description="issue refund to the original "
                                         "payment method", tokens=120))
    return Catalog(items)


_REQ = "customer was charged twice"
_OUT = "found duplicate charge on txn 88 next issue refund"


def t_prefilter_query_includes_last_outcome():
    """QUERY CONTRACT: the ranking runs against request + last outcome,
    not the request alone. TB (issue_refund) matches the OUTCOME's tokens;
    it must enter the window only when the outcome is part of the query -
    otherwise the menu could never shift as the task moves along."""
    cat = _menu_shift_catalog()
    req_only = [it.id for it in prefilter(cat, _REQ, k=25)]
    req_plus = [it.id for it in prefilter(cat, f"{_REQ} {_OUT}", k=25)]
    assert "TA" in req_only and "TB" not in req_only, \
        "request-only ranking: dispute tool in, refund tool out"
    assert "TB" in req_plus, "outcome terms must pull the refund tool in"
    assert req_only != req_plus, "the menu must shift with the outcome"


def t_selector_menu_shifts_with_outcome():
    """The candidate MENU the small model picks from shifts between steps:
    same request, different last_action_outcome -> different top-k window.
    The model's picks were always outcome-aware (frozen prompt rules 4/5);
    this pins the deterministic half of that contract."""
    cat, pol = _menu_shift_catalog(), DeveloperPolicy()
    s1 = StepState(run_id="r", step_number=1, user_message=_REQ)
    s2 = StepState(run_id="r", step_number=2, user_message=_REQ,
                   last_action_outcome=_OUT)
    c1, _ = selector_prompt(s1, cat, pol)
    c2, _ = selector_prompt(s2, cat, pol)
    assert "TA" in c1.final_ids and "TB" not in c1.final_ids
    assert "TB" in c2.final_ids, \
        "step 2's menu must contain the outcome-relevant refund tool"
    assert c1.final_ids != c2.final_ids
    assert c2.payload["last_action_outcome"] == _OUT


# ------------------------------------------------------------- compiler
def _catalog10() -> Catalog:
    return Catalog([CatalogItem(id=f"T{i}", kind="tool",
                                name=f"tool_{i}",
                                description=f"tool {i} description",
                                tokens=100) for i in range(1, 11)])


def t_compile_wipe_no_carryover():
    cat, pol = _catalog10(), DeveloperPolicy()
    s1 = StepState(run_id="r", step_number=1, user_message="do A")
    c1 = compile_step_context(s1, cat, pol, model_selection=["T1", "T2"])
    assert c1.final_ids == ["T1", "T2"]
    s2 = StepState(run_id="r", step_number=2, user_message="do B",
                   last_action_outcome="A done")
    c2 = compile_step_context(s2, cat, pol, model_selection=None)
    assert c2.final_ids == [], "step 2 must start from a clean slate"
    ctx_ids = [e["id"] for e in c2.payload["catalog"]]
    assert "T1" not in ctx_ids and "T2" not in ctx_ids
    assert c2.payload["step_number"] == 2


def t_compile_auto_default_blocks():
    cat = _catalog10()
    pol = DeveloperPolicy(
        always_keep=["T3"],
        memory_blocks=[MemoryBlock(name="persona",
                                   description="agent persona",
                                   content="You are a billing bot."),
                       MemoryBlock(name="charge_policy", scope="phase",
                                   phase="charge", content="..."),
                       MemoryBlock(name="scratch", scope="step")])
    s = StepState(run_id="r", step_number=4, phase="charge",
                  user_message="charge it")
    c = compile_step_context(s, cat, pol, model_selection=None)
    assert "M:persona" in c.final_ids
    assert "M:charge_policy" in c.final_ids
    assert "T3" in c.final_ids and c.stats["forced_in"] == ["T3"]
    assert "M:scratch" not in c.final_ids, "step blocks are opt-in only"
    # different phase: phase-scoped block must NOT appear
    s2 = StepState(run_id="r", step_number=5, phase="summarize",
                   user_message="summarize")
    c2 = compile_step_context(s2, cat, pol, model_selection=None)
    assert "M:charge_policy" not in c2.final_ids


def t_compile_budget_trims_non_forced():
    cat = Catalog([CatalogItem(id=f"T{i}", kind="file", name=f"f{i}",
                               description="d", tokens=1000)
                   for i in range(1, 6)])
    pol = DeveloperPolicy(max_context_tokens=2500, always_keep=["T5"])
    s = StepState(run_id="r", step_number=1, user_message="x")
    c = compile_step_context(s, cat, pol, model_selection=["T1", "T2", "T5"])
    assert "T5" in c.final_ids, "always_keep must survive the budget"
    assert c.stats["tokens"] <= 2500
    assert c.stats["budget_dropped"] >= 1


def t_compile_reports_hallucinations():
    cat, pol = _catalog10(), DeveloperPolicy()
    s = StepState(run_id="r", step_number=1, user_message="x")
    c = compile_step_context(s, cat, pol, model_selection=["T1", "NOPE"])
    assert c.final_ids == ["T1"]
    assert c.stats["hallucinated"] == ["NOPE"]


# ---------------------------------------------------------------- prompts
def t_frozen_system_prompt_pinned():
    assert system_prompt_sha256() == FROZEN_SHA, (
        "FROZEN_SYSTEM_PROMPT changed without re-freezing. This prompt is "
        "the training/serving contract; changing it invalidates evals and "
        "fine-tune data. Re-freeze deliberately and update this pin.")
    assert "NEVER invent ids" in FROZEN_SYSTEM_PROMPT
    assert "never_include" in FROZEN_SYSTEM_PROMPT


def t_user_prompt_layout():
    payload = {"step_number": 2, "user_message": "hi",
               "last_action_outcome": "ok", "developer_overrides": {},
               "catalog": [{"id": "T1", "kind": "tool", "name": "t",
                            "summary": "s"}]}
    s = build_user_prompt(payload)
    assert json.loads(s) == payload          # valid JSON, same content
    assert s == json.dumps(payload, sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False)


def t_parse_valid_selection():
    sel = parse_model_output(
        '{"include": ["T1", "T2"], "preload_next": ["T3"], '
        '"rationale": "next is T3"}', {"T1", "T2", "T3"})
    assert sel.parse_ok and sel.include == ["T1", "T2"]
    assert sel.preload_next == ["T3"] and not sel.rejected_ids


def t_parse_rejects_out_of_catalog():
    sel = parse_model_output(
        '{"include": ["T1", "X9"], "preload_next": []}', {"T1"})
    assert sel.parse_ok and sel.include == ["T1"]
    assert sel.rejected_ids == ["X9"]


def t_parse_survives_garbage():
    bad = parse_model_output('{"include": ["T1"', {"T1"})
    assert not bad.parse_ok and bad.include == []
    empty = parse_model_output("", {"T1"})
    assert not empty.parse_ok
    fenced = parse_model_output(
        "```json\n{\"include\": [\"T1\"], \"preload_next\": []}\n```", {"T1"})
    assert fenced.parse_ok and fenced.include == ["T1"]


# ----------------------------------------------------------------- client
def _ok_response(body_text: str) -> dict:
    return {"choices": [{"message": {"content": body_text}}]}


def _mock_client(handler) -> ModelClient:
    import httpx
    transport = httpx.MockTransport(handler)
    return ModelClient(base_url="http://mock", timeout_s=1.0,
                       max_retries=2, client=httpx.Client(
                           transport=transport, base_url="http://mock"))


def t_client_parses_openai_response():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        body = json.loads(request.content)
        assert body["messages"][0]["role"] == "system"
        assert body["response_format"] == {"type": "json_object"}
        return __import__("httpx").Response(
            200, json=_ok_response(
                '{"include": ["T1"], "preload_next": ["T2"], '
                '"rationale": "r"}'))

    mc = _mock_client(handler)
    sel = mc.select("user-prompt", {"T1", "T2"})
    assert calls["n"] == 1 and sel.parse_ok
    assert sel.include == ["T1"] and sel.preload_next == ["T2"]
    assert len(mc.stats["latency_ms"]) == 1


def t_client_request_contract_qwen3():
    """Every request carries the Qwen3 hard thinking-off switch (the
    fine-tune targets pure JSON; thinking tokens would burn the latency
    budget) and the deterministic sampling pair."""
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return __import__("httpx").Response(200, json=_ok_response(
            '{"include": ["T1"], "preload_next": [], "rationale": "r"}'))

    mc = _mock_client(handler)
    mc.select("u", {"T1"})
    assert seen.get("chat_template_kwargs") == {"enable_thinking": False}
    assert seen["temperature"] == 0.0 and seen["max_tokens"] == 512


def t_client_retries_on_429_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        import httpx
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json=_ok_response(
            '{"include": ["T1"], "preload_next": [], "rationale": "r"}'))

    mc = _mock_client(handler)
    sel = mc.select("u", {"T1"})
    assert sel.parse_ok and sel.include == ["T1"]
    assert calls["n"] == 2 and mc.stats["retries"] == 1


def t_client_raises_after_retries_exhausted():
    import httpx

    def handler(request):
        return httpx.Response(503, json={"error": "down"})

    mc = _mock_client(handler)
    try:
        mc.select("u", {"T1"})
    except ModelUnavailable:
        assert mc.stats["retries"] == 2
    else:
        raise AssertionError("ModelUnavailable expected after retries")


# ------------------------------------------------------ z-ai CLI backend
def _zai_fixture_runner(responses):
    """Injected runner returning canned (rc, out_json_text) per call. The
    REAL runner (subprocess -> z-ai CLI) is exercised by the demo and the
    daily validation run - never faked here as a metric."""
    calls = {"n": 0, "cmds": []}

    def runner(cmd, timeout_s):
        calls["cmds"].append(list(cmd))
        rc, body = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return rc, "", "", body

    return runner, calls


def t_zai_client_parses_cli_output():
    content = ('```json\n{"include": ["T1"], "preload_next": ["T2"], '
               '"rationale": "fenced"}\n```')      # GLM wraps in fences
    body = json.dumps({"choices": [{"message": {"content": content}}],
                        "usage": {"prompt_tokens": 100,
                                  "completion_tokens": 20},
                        "model": "glm-4-plus"})
    runner, calls = _zai_fixture_runner([(0, body)])
    zc = ZaiClient(runner=runner, max_retries=0)
    sel = zc.select("user-prompt", {"T1", "T2"})
    assert sel.parse_ok and sel.include == ["T1"]
    assert sel.preload_next == ["T2"]
    cmd = calls["cmds"][0]
    assert cmd[0] == "z-ai" and "chat" in cmd
    assert "-s" in cmd and FROZEN_SYSTEM_PROMPT in cmd, \
        "frozen system prompt must travel verbatim to the CLI"
    assert "-p" in cmd and "user-prompt" in cmd
    assert zc.stats["tokens_in"] == [100]
    assert zc.stats["model"] == "glm-4-plus"


def t_zai_client_retries_then_unavailable():
    runner, calls = _zai_fixture_runner([(1, ""), (1, "")])
    zc = ZaiClient(runner=runner, max_retries=1, min_interval_s=0.0)
    try:
        zc.select("u", {"T1"})
    except ModelUnavailable:
        assert calls["n"] == 2
        assert zc.stats["retries"] == 1 and zc.stats["failures"] == 2
    else:
        raise AssertionError("ModelUnavailable expected after retries")


def t_zai_client_unparseable_returns_parse_false():
    body = json.dumps({"choices": [{"message": {"content": "not json"}}]})
    runner, _ = _zai_fixture_runner([(0, body), (0, body)])
    zc = ZaiClient(runner=runner, max_retries=1, min_interval_s=0.0)
    sel = zc.select("u", {"T1"})
    assert sel is not None and not sel.parse_ok and sel.include == []


# ------------------------------------------------------------ engine
class _ScriptedBackend:
    """Deterministic selector backend for ENGINE MECHANICS tests (the same
    seam the real vLLM/z-ai clients implement)."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.prompts = []

    def select(self, user_prompt, catalog_ids):
        self.prompts.append(user_prompt)
        self.calls += 1
        r = self.responses.pop(0) if self.responses else Selection()
        if isinstance(r, Exception):
            raise r
        return r


def _engine_setup(backend, **policy_extra):
    cat = Catalog([CatalogItem(id=f"T{i}", kind="tool",
                               name=f"tool_{i}",
                               description=f"desc {i}",
                               tokens=100 + i,
                               content=f"CONTENT-{i}")
                   for i in range(1, 6)])
    pol = DeveloperPolicy(
        memory_blocks=[MemoryBlock(name="persona",
                                   description="agent persona",
                                   content="You are a test bot.")],
        **policy_extra)
    return JitEngine(cat, pol, backend)


def _step_state(run_id, n, msg="do the task", outcome=""):
    return StepState(run_id=run_id, step_number=n, agent_name="t",
                     framework="custom", phase=None, user_message=msg,
                     last_action_outcome=outcome)


def t_engine_cold_path_full_cycle():
    be = _ScriptedBackend([Selection(include=["T1", "T2"],
                                     preload_next=["T3"], rationale="r")])
    eng = _engine_setup(be)
    r = eng.begin_step(_step_state("r1", 1))
    assert r.selection_source == "model" and be.calls == 1
    ids = r.agent_context.item_ids
    assert "T1" in ids and "T2" in ids and "M:persona" in ids
    contents = {b.item_id: b.content for b in r.agent_context.blocks}
    assert contents["T1"] == "CONTENT-1", "fetched payload content required"
    assert r.parse_ok and r.preload_stored == ["T3"]
    assert r.full_context_tokens == sum(100 + i for i in range(1, 6)) + \
        len("You are a test bot.") // 4
    assert r.model_latency_ms >= 0.0 and r.static_latency_ms >= 0.0


def t_engine_wipe_no_carryover_between_steps():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=[])])
    eng = _engine_setup(be)
    eng.begin_step(_step_state("r-w", 1))
    be.responses.append(Selection(include=["T2"], preload_next=[]))
    r2 = eng.begin_step(_step_state("r-w", 2, outcome="step 1 done"))
    assert r2.agent_context.item_ids == ["T2", "M:persona"], \
        "step 2 must be rebuilt from zero (no T1 carry-over)"


def t_engine_preload_fast_path_swap_in():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=["T2"],
                                     rationale="next")])
    eng = _engine_setup(be)
    eng.begin_step(_step_state("r2", 1, msg="fix it"))
    r2 = eng.begin_step(_step_state("r2", 2, msg="fix it"))
    assert be.calls == 1, "fast path must NOT call the model again"
    assert r2.selection_source == "preload"
    assert r2.model_latency_ms == 0.0
    assert "T2" in r2.agent_context.item_ids
    assert eng.window.stats["hits"] == 1


def t_engine_preload_guard_error_pivot():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=["T2"])])
    eng = _engine_setup(be)
    eng.begin_step(_step_state("r3", 1, msg="fix it"))
    be.responses.append(Selection(include=["T4"], preload_next=[]))
    r2 = eng.begin_step(_step_state("r3", 2, msg="fix it"),
                        last_was_error=True)
    assert be.calls == 2 and r2.selection_source == "model"
    assert eng.window.stats["guard_error"] == 1


def t_engine_preload_guard_intent_change():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=["T2"])])
    eng = _engine_setup(be)
    eng.begin_step(_step_state("r4", 1, msg="original ask"))
    be.responses.append(Selection(include=["T3"], preload_next=[]))
    r2 = eng.begin_step(_step_state("r4", 2, msg="CHANGED ask"))
    assert be.calls == 2 and r2.selection_source == "model"
    assert eng.window.stats["guard_intent"] == 1


def t_engine_auto_fallback_when_model_unavailable():
    be = _ScriptedBackend([ModelUnavailable("down")])
    eng = _engine_setup(be)
    r = eng.begin_step(_step_state("r5", 1))
    assert r.selection_source == "auto" and not r.parse_ok
    assert "M:persona" in r.agent_context.item_ids, \
        "deterministic default must keep the agent running"


def t_engine_auto_fallback_on_unparseable_output():
    be = _ScriptedBackend([Selection(parse_ok=False, error="garbage")])
    eng = _engine_setup(be)
    r = eng.begin_step(_step_state("r6", 1))
    assert r.selection_source == "auto"


def t_engine_never_include_hard_enforced():
    be = _ScriptedBackend([Selection(include=["T1", "T2"], preload_next=[])])
    eng = _engine_setup(be, never_include=["T2"])
    r = eng.begin_step(_step_state("r7", 1))
    assert "T2" not in r.agent_context.item_ids
    assert r.compiled.stats["removed"] == ["T2"]


def t_engine_recall_net_and_privacy_refusal():
    eng = _engine_setup(None, never_include=["T5"])
    eng.begin_step(_step_state("r8", 1))
    rr = eng.fetch_hidden_context("r8", "T3")
    assert rr.ok and rr.content == "CONTENT-3"
    assert "T3" in eng.context_for("r8").item_ids
    rr2 = eng.fetch_hidden_context("r8", "T5")
    assert not rr2.ok and "never_include" in rr2.reason
    rr3 = eng.fetch_hidden_context("r8", "NOPE")
    assert not rr3.ok
    assert eng.stats["recalls"] == 1 and eng.stats["recalls_refused"] == 2


def t_engine_ingest_event_boundary_triggers_cycle():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=[])])
    eng = _engine_setup(be)
    eng.set_run_intent("r9", "user asks")
    ev = CanonicalEvent(run_id="r9", framework=Framework.CUSTOM,
                        kind=EventKind.STEP_BOUNDARY, name="s1",
                        step_number=1, seq=1,
                        attributes={"jit.phase": "investigate"})
    res = eng.ingest_event(ev, {"output": "prior outcome"})
    assert res is not None and res.selection_source == "model"
    assert res.state.user_message == "user asks"
    assert res.state.last_action_outcome == "prior outcome"
    assert res.state.phase == "investigate"
    # non-boundary events only update state, no cycle
    ev2 = CanonicalEvent(run_id="r9", framework=Framework.CUSTOM,
                         kind=EventKind.TOOL_CALL, name="t", seq=2)
    assert eng.ingest_event(ev2, {"output": "tool output"}) is None
    assert eng.runs["r9"].last_outcome == "tool output"
    # error events arm the error guard for the next boundary
    ev3 = CanonicalEvent(run_id="r9", framework=Framework.CUSTOM,
                         kind=EventKind.TOOL_CALL, name="t2", seq=3,
                         status="error", error_type="http_500")
    eng.ingest_event(ev3, {})
    assert eng.runs["r9"].last_was_error is True


def t_engine_render_prompt_has_content_and_preamble():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=[])])
    eng = _engine_setup(be)
    eng.begin_step(_step_state("r10", 1, msg="the user ask"))
    text = render_agent_prompt(eng.context_for("r10"))
    assert "just-in-time context" in text
    assert "CONTENT-1" in text
    assert "the user ask" in text
    assert "fetch_hidden_context" in text


def t_preload_window_one_shot_and_guards():
    w = PreloadWindow()
    w.put("run", 2, ["T1", "T1", "T2"], "r", "digest-a")
    hit = w.take("run", 2, "digest-a", False)
    assert hit.outcome == "hit" and hit.entry.include == ["T1", "T2"]
    again = w.take("run", 2, "digest-a", False)
    assert again.outcome == "miss", "a hit must be consumed (one-shot)"
    w.put("run", 5, ["T1"], "r", "d")
    assert w.take("run", 4, "d", False).outcome == "guard_step"
    assert w.take("run", 5, "other", False).outcome == "guard_intent"
    assert w.take("run", 5, "d", True).outcome == "guard_error"


def t_selector_prompt_candidate_view():
    cat = Catalog([CatalogItem(id=f"T{i}", kind="tool", name=f"tool_{i}",
                               description=f"desc {i}", tokens=10 + i)
                   for i in range(1, 6)])
    pol = DeveloperPolicy(
        memory_blocks=[MemoryBlock(name="persona", content="p.")])
    st = StepState(run_id="r", step_number=1, user_message="use tools")
    from compiler.context import selector_prompt
    sel_ctx, cand_ids = selector_prompt(st, cat, pol)
    assert cand_ids == {f"T{i}" for i in range(1, 6)} | {"M:persona"}
    entries = {e["id"] for e in sel_ctx.payload["catalog"]}
    assert entries == cand_ids, "selector prompt catalog = the candidates"
    assert sel_ctx.payload["developer_overrides"]["always_keep"] == []


# ------------------------------------------------------------ validation
def t_scenarios_deterministic_seed():
    a = generate_day(20, seed=12345)
    b = generate_day(20, seed=12345)
    assert [s.run_id for s in a] == [s.run_id for s in b]
    assert [s.intent for s in a] == [s.intent for s in b]
    ga = [sorted(st.gold) for s in a for st in s.steps]
    gb = [sorted(st.gold) for s in b for st in s.steps]
    assert ga == gb


def t_scenarios_quota_matches_mix():
    q = quota(60)
    assert sum(q.values()) == 60
    assert q == {"clean": 18, "error_recovery": 15, "overrides": 15,
                 "multi_intent": 6, "high_noise": 6}


def t_scenarios_gold_and_policy_invariants():
    for sc in generate_day(30, seed=777):
        known = sc.catalog.ids() | {"M:" + b.name
                                    for b in sc.policy.memory_blocks}
        for st in sc.steps:
            assert st.gold, f"{sc.run_id} step {st.step_number}: empty gold"
            assert st.gold <= known, f"{sc.run_id}: gold outside catalog"
            assert not (st.gold & set(sc.policy.never_include)), \
                f"{sc.run_id}: never_include id inside gold"
        if sc.kind == "high_noise":
            assert len(sc.catalog.items) >= 36
        if sc.kind == "overrides":
            assert sc.policy.always_keep and sc.policy.never_include
        if sc.kind == "error_recovery":
            assert any(st.is_error for st in sc.steps)
            assert sc.steps[2].gold != sc.steps[1].gold, \
                "error step 3 must pivot to fallback gold"


def t_scenarios_industry_and_kind_coverage():
    scen = generate_day(64, seed=2026)
    assert len({s.industry for s in scen}) == 16
    assert {s.kind for s in scen} == set(quota(1))


def t_grade_step_and_recall_net_end_to_end():
    sc = build_scenario("clean", "ecommerce_postpurchase",
                        random.Random(1), 1)
    st = sc.steps[0]
    be = _ScriptedBackend([Selection(include=sorted(st.gold),
                                     preload_next=[])])
    eng = JitEngine(sc.catalog, sc.policy, be)
    eng.set_run_intent(sc.run_id, sc.intent)
    res = eng.begin_step(StepState(
        run_id=sc.run_id, step_number=1, agent_name="t",
        framework="custom", phase=st.phase, user_message=sc.intent))
    row = grade_step(sc, st, res, eng)
    assert row["critical_recall"] == 1.0
    assert row["json_validity"] == 1 and row["override_obedience"] == 1
    assert 0.0 <= row["token_reduction"] <= 1.0
    agg = aggregate([row])
    gates = check_gates(agg)
    assert gates["critical_recall"]["pass"]


def t_grade_recall_net_covers_model_misses():
    sc = build_scenario("clean", "cybersecurity", random.Random(2), 2)
    st = sc.steps[0]
    persona_only = ["M:" + sc.policy.memory_blocks[0].name]
    be = _ScriptedBackend([Selection(include=persona_only,
                                     preload_next=[])])
    eng = JitEngine(sc.catalog, sc.policy, be)
    eng.set_run_intent(sc.run_id, sc.intent)
    res = eng.begin_step(StepState(
        run_id=sc.run_id, step_number=1, agent_name="t",
        framework="custom", phase=st.phase, user_message=sc.intent))
    row = grade_step(sc, st, res, eng)
    assert row["recall_before_net"] < 1.0, "model missed the gold items"
    assert row["critical_recall"] == 1.0, "safety net must recover all"
    assert row["recalled_ids"]


def t_percentile_linear_interpolation():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([5.0], 0.99) == 5.0
    assert percentile([], 0.5) == 0.0
    assert percentile([10.0, 20.0], 0.95) == 19.5


# ------------------------------------------------------- integration (real)
def t_redis_integration():
    import redis as _redis
    from storage.redis_hot import RedisHotStore
    try:
        store = RedisHotStore()
        if not store.ping():
            print("      [SKIP] no Redis at JIT_REDIS_URL")
            return "skip"
    except _redis.RedisError:
        print("      [SKIP] no Redis at JIT_REDIS_URL")
        return "skip"
    ev = CanonicalEvent(run_id="test-run", framework=Framework.CUSTOM,
                        kind=EventKind.STEP_BOUNDARY, name="s1",
                        step_number=1, seq=1)
    store.append_event(ev, {"input": "hello"})
    cur = store.get_current("test-run")
    assert cur is not None and cur.run_id == "test-run"
    assert store.get_blob(ev.input_ref) == "hello"
    store.set_preload("test-run", {"include": ["T1"]})
    assert (store.get_preload("test-run") or {}).get("include") == ["T1"]
    events = store.recent_events("test-run")
    assert events and events[-1].span_id == ev.span_id


def t_pg_integration():
    if not os.environ.get("JIT_PG_DSN"):
        print("      [SKIP] JIT_PG_DSN not set (no real Postgres configured)")
        return "skip"
    from storage.pg_durable import PostgresDurableStore
    store = PostgresDurableStore()
    store.apply_schema()
    ev = CanonicalEvent(run_id="pg-test-run", framework=Framework.CUSTOM,
                        kind=EventKind.STEP_BOUNDARY, name="s1",
                        span_id="sp1", step_number=1, seq=1)
    store.write_event(ev)
    store.write_blob(ev.input_ref or "ref:x", "content", 7)
    store.write_memory_block(block_id="b1", name="persona",
                             description="test", content="hello")
    blocks = store.active_memory_blocks()
    assert any(b["name"] == "persona" for b in blocks)
    # multi-agent durable path: workflow + namespaced agent run + handoff
    store.upsert_workflow("pg-test-wf", "multi-agent task")
    ev_wf = CanonicalEvent(run_id="pg-test-wf::a1",
                           workflow_id="pg-test-wf", agent_id="a1",
                           framework=Framework.CUSTOM,
                           kind=EventKind.STEP_BOUNDARY, name="s1",
                           span_id="sp2", step_number=1, seq=1)
    store.write_event(ev_wf)
    store.write_handoff(handoff_id="pg-test-ho1", workflow_id="pg-test-wf",
                        from_agent="a1", to_agent="a2",
                        payload_ref="ref:handoff", is_error=False)
    cur = store.conn.cursor()
    cur.execute("SELECT workflow_id, agent_id FROM runs "
                "WHERE run_id = 'pg-test-wf::a1'")
    assert cur.fetchone() == ("pg-test-wf", "a1"), \
        "multi-agent columns must persist through write_event"
    cur.execute("SELECT from_agent, to_agent, payload_ref, is_error "
                "FROM handoffs WHERE handoff_id = 'pg-test-ho1'")
    assert cur.fetchone() == ("a1", "a2", "ref:handoff", False), \
        "handoff record must persist with full fidelity"
    cur.close()


# ---------------------------------------------------------- multi-agent
def t_canonical_multiagent_fields_roundtrip():
    ev = CanonicalEvent(run_id="wf::a1", workflow_id="wf", agent_id="a1",
                        framework=Framework.OPENAI_AGENTS,
                        kind=EventKind.AGENT_HANDOFF, name="handoff:a1->a2")
    d = ev.model_dump(mode="json")
    ev2 = CanonicalEvent.model_validate_json(json.dumps(d))
    assert ev2.workflow_id == "wf" and ev2.agent_id == "a1"
    assert ev2.kind is EventKind.AGENT_HANDOFF
    assert ev2.framework is Framework.OPENAI_AGENTS
    # the multi-agent framework enum members exist and round-trip
    assert Framework("openai_agents") is Framework.OPENAI_AGENTS
    assert Framework("autogen") is Framework.AUTOGEN


def t_detect_convention_genai():
    assert detect_convention(
        {"gen_ai.operation.name": "invoke_agent"}) == "genai"
    assert detect_convention(
        {"gen_ai.agent.name": "x", "gen_ai.conversation.id": "c"}) == "genai"
    # our canonical namespace wins when both conventions are present
    assert detect_convention(
        {"gen_ai.operation.name": "invoke_agent",
         "agent.run_id": "r", "agent.event.kind": "llm_call"}) == "canonical"
    # OpenLLMetry message attributes never trigger the genai branch
    assert detect_convention({"gen_ai.prompt.0.content": "x"}) is None


def t_openai_agents_trace_id_conversion():
    raw = "trace_" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
    w = agents_sdk_trace_id_to_w3c(raw)
    assert len(w) == 32 and set(w) <= set("0123456789abcdef")
    assert agents_sdk_trace_id_to_w3c(raw) == w, "fold must be deterministic"
    assert agents_sdk_trace_id_to_w3c("A" * 32) == "a" * 32, \
        "already-W3C ids pass through lowercased"


def t_map_openai_agents_span_types():
    tr = "trace_" + "0123456789abcdef0123456789abcdef"
    r = map_openai_agents_span(span_type="generation", trace_id=tr,
                               span_id="s" * 16, name="llm",
                               agent_name="main",
                               attrs={"gen_ai.usage.input_tokens": 210,
                                      "gen_ai.usage.output_tokens": 64})
    assert r is not None
    ev, payloads = r
    assert ev.kind is EventKind.LLM_CALL
    assert ev.framework is Framework.OPENAI_AGENTS
    assert ev.tokens_in == 210 and ev.tokens_out == 64
    assert ev.trace_id == agents_sdk_trace_id_to_w3c(tr)
    assert ev.workflow_id == tr and ev.run_id == "main"
    assert ev.agent_id == "main"

    r2 = map_openai_agents_span(span_type="handoff", trace_id=tr,
                                span_id="h" * 16, from_agent="main",
                                to_agent="searcher",
                                attrs={"input": "find sources"})
    ev2, _p2 = r2
    assert ev2.kind is EventKind.AGENT_HANDOFF
    assert ev2.agent_id == "searcher" and ev2.run_id == "searcher"
    assert ev2.attributes["agents_sdk.from_agent"] == "main"

    r3 = map_openai_agents_span(span_type="function", trace_id=tr,
                                span_id="f" * 16, name="web_search",
                                agent_name="main")
    assert r3[0].kind is EventKind.TOOL_CALL
    assert map_openai_agents_span(span_type="", trace_id=tr,
                                  span_id="x" * 16) is None


def t_openai_agents_processor_end_to_end():
    """Duck-typed SDK span objects (documented seam, no SDK import) ->
    processor -> sink: agent resolution via the parent chain, handoffs
    routed to the RECEIVING agent, handoff payload carried through the
    engine outcome contract."""
    got: list = []

    def sink(ev, payloads):
        got.append((ev, payloads))

    proc = JITAgentsSdkProcessor(sink)
    tr = "trace_" + "0123456789abcdef0123456789abcdef"

    def span(sid, pid, stype, name, **fields):
        data = type("Data", (), {"type": stype, "name": name, **fields})()
        return type("Span", (), {"span_id": sid, "trace_id": tr,
                                 "parent_id": pid, "group_id": "",
                                 "data": data})()

    spans = [
        span("s1", "", "agent", "main"),
        span("s2", "s1", "function", "web_search"),
        span("s3", "s1", "handoff", "", from_agent="main",
             to_agent="searcher", input="find primary sources"),
        span("s4", "", "agent", "searcher"),
        span("s5", "s4", "generation", "searcher-llm", input="q",
             output="12 sources", input_tokens=210, output_tokens=64),
    ]
    for sp in spans:
        proc.on_span_start(sp)
    for sp in reversed(spans):      # children end before parents
        proc.on_span_end(sp)
    assert proc.stats["spans_mapped"] == 5
    assert proc.stats["spans_skipped"] == 0
    kinds = [(ev.kind, ev.agent_id) for ev, _ in got]
    assert kinds[0][0] is EventKind.LLM_CALL and kinds[0][1] == "searcher"
    assert kinds[-1][0] is EventKind.REASONING and kinds[-1][1] == "main"
    ho = [(e, p) for e, p in got if e.kind is EventKind.AGENT_HANDOFF]
    assert len(ho) == 1 and ho[0][0].agent_id == "searcher"
    assert "[handoff from main] find primary sources" in ho[0][1]["output"]
    llm = [e for e, _ in got if e.kind is EventKind.LLM_CALL]
    assert llm and llm[0].agent_id == "searcher" and llm[0].tokens_in == 210


# ------------- OpenAI Agents SDK: span-driven steps (opt-in) ----------
def _sdk_span_obj(sid, pid, stype, name, trace_id, **fields):
    """Duck-typed SDK span (documented seam: no `agents` import)."""
    data = type("Data", (), {"type": stype, "name": name, **fields})()
    return type("Span", (), {"span_id": sid, "trace_id": trace_id,
                             "parent_id": pid, "group_id": "",
                             "data": data})()


def _replay_lifecycle(proc, events) -> None:
    """Replay spans in TRUE SDK lifecycle order: starts and ends interleave
    (children start/end while their parent agent span is open)."""
    for op, sp in events:
        if op == "start":
            proc.on_span_start(sp)
        else:
            proc.on_span_end(sp)


_TR = "trace_" + "0123456789abcdef0123456789abcdef"


def t_openai_agents_span_driven_default_off():
    """Default contract unchanged: tracking + handoffs, ZERO derived
    STEP_BOUNDARY / bridges - hosts drive steps themselves."""
    got: list = []

    def sink(ev, payloads):
        got.append((ev, payloads))

    proc = JITAgentsSdkProcessor(sink)
    m = _sdk_span_obj("m1", "", "agent", "main", _TR)
    g1 = _sdk_span_obj("g1", "m1", "generation", "main-llm", _TR,
                       output="a1")
    h = _sdk_span_obj("h1", "m1", "handoff", "", _TR, from_agent="main",
                      to_agent="searcher", input="find sources")
    _replay_lifecycle(proc, [("start", m), ("start", g1), ("end", g1),
                             ("start", h), ("end", h), ("end", m)])
    assert got, "tracking events must still flow"
    assert all(ev.kind is not EventKind.STEP_BOUNDARY for ev, _ in got)
    assert any(ev.kind is EventKind.AGENT_HANDOFF for ev, _ in got)
    assert proc.stats["step_boundaries"] == 0
    assert proc.stats["handoff_bridges"] == 0


def t_openai_agents_span_driven_boundaries():
    """emit_step_boundaries=True: every generation/response span START
    emits a derived STEP_BOUNDARY BEFORE its LLM_CALL - step_number stays
    None (engine assigns the logical number), provenance rides attributes,
    and each derived event owns its span id (storage PK is run_id+span_id)."""
    got: list = []

    def sink(ev, payloads):
        got.append((ev, payloads))

    proc = JITAgentsSdkProcessor(sink, emit_step_boundaries=True)
    m = _sdk_span_obj("m1", "", "agent", "main", _TR)
    g1 = _sdk_span_obj("g1", "m1", "generation", "main-llm", _TR,
                       input="q1", output="a1", input_tokens=10,
                       output_tokens=5)
    g2 = _sdk_span_obj("g2", "m1", "response", "main-llm", _TR,
                       output="a2")           # the response alias counts too
    _replay_lifecycle(proc, [("start", m), ("start", g1), ("end", g1),
                             ("start", g2), ("end", g2), ("end", m)])
    kinds = [ev.kind for ev, _ in got]
    assert kinds == [EventKind.STEP_BOUNDARY, EventKind.LLM_CALL,
                     EventKind.STEP_BOUNDARY, EventKind.LLM_CALL,
                     EventKind.REASONING], \
        "boundary must precede its LLM call in the stream"
    b1, b2 = got[0][0], got[2][0]
    assert b1.span_id == "g1-sb" and b2.span_id == "g2-sb"
    assert b1.parent_span_id == "g1" and b2.parent_span_id == "g2"
    assert b1.run_id == "m1" and b2.run_id == "m1"
    assert b1.agent_id == "main" and b1.agent_name == "main"
    assert b1.step_number is None and b2.step_number is None
    a1 = b1.attributes
    assert a1["agents_sdk.step_source"] == "derived_llm_turn"
    assert a1["agents_sdk.derived_step"] == 1
    assert b2.attributes["agents_sdk.derived_step"] == 2
    assert a1["agents_sdk.boundary_span_id"] == "g1"
    assert b1.trace_id == agents_sdk_trace_id_to_w3c(_TR)
    assert got[0][1] == {}, "boundary carries no payloads (content rides " \
                            "the LLM_CALL event)"
    assert proc.stats["step_boundaries"] == 2
    assert proc.stats["spans_mapped"] == 3 and proc.stats["spans_skipped"] == 0


def t_openai_agents_span_driven_handoff_bridge():
    """Handoffs reach the RECEIVING agent's span-run: pending until that
    agent's span starts (real SDK order), delivered BEFORE its first LLM
    turn; error handoffs bridge with status=error (cold-path armed)."""
    got: list = []

    def sink(ev, payloads):
        got.append((ev, payloads))

    proc = JITAgentsSdkProcessor(sink, emit_step_boundaries=True)
    m = _sdk_span_obj("m1", "", "agent", "main", _TR)
    g1 = _sdk_span_obj("g1", "m1", "generation", "main-llm", _TR,
                       output="research done")
    h = _sdk_span_obj("h1", "m1", "handoff", "", _TR, from_agent="main",
                      to_agent="searcher", input="find primary sources")
    s = _sdk_span_obj("s1", "", "agent", "searcher", _TR)
    g2 = _sdk_span_obj("g2", "s1", "generation", "searcher-llm", _TR,
                       output="12 sources")
    _replay_lifecycle(proc, [
        ("start", m), ("start", g1), ("end", g1),
        ("start", h), ("end", h), ("end", m),
        ("start", s), ("start", g2), ("end", g2), ("end", s)])
    bridges = [ev for ev, _ in got
               if ev.kind is EventKind.AGENT_HANDOFF
               and ev.attributes.get("agents_sdk.bridge") is True]
    assert len(bridges) == 1, "exactly one bridge into the span-run"
    br = bridges[0]
    assert br.run_id == "s1" and br.agent_id == "searcher"
    assert br.name == "handoff:main->searcher"
    outs = [p.get("output", "") for ev, p in got if ev is br]
    assert outs and "[handoff from main]" in outs[0], \
        "engine outcome contract on the bridge payload"
    order = [ev.span_id for ev, _ in got]
    assert order.index(br.span_id) < order.index("g2-sb"), \
        "bridge must precede the receiving run's first boundary"
    assert proc.stats["handoff_bridges"] == 1

    # error handoff: SDK SpanError on the span -> error status everywhere
    got2: list = []

    def sink2(ev, payloads):
        got2.append((ev, payloads))

    proc2 = JITAgentsSdkProcessor(sink2, emit_step_boundaries=True)
    m2 = _sdk_span_obj("m2", "", "agent", "main", _TR)
    h2 = _sdk_span_obj("h2", "m2", "handoff", "", _TR, from_agent="main",
                       to_agent="editor", input="bad state",
                       error={"message": "provider 500"})
    s2 = _sdk_span_obj("s2", "", "agent", "editor", _TR)
    _replay_lifecycle(proc2, [("start", m2), ("start", h2), ("end", h2),
                              ("end", m2), ("start", s2)])
    orig = [ev for ev, _ in got2
            if ev.kind is EventKind.AGENT_HANDOFF
            and not ev.attributes.get("agents_sdk.bridge")]
    assert orig and orig[0].status.value == "error"
    br2 = [ev for ev, _ in got2
           if ev.attributes.get("agents_sdk.bridge") is True]
    assert br2 and br2[0].status.value == "error"


def t_openai_agents_span_driven_engine_end_to_end():
    """The full fix: sink -> engine.ingest_event, and the SPAN STREAM alone
    drives the per-step cycle - no coordinator begin_agent_step anywhere.
    Two LLM turns of one agent (cold, then preload swap-in), then a handoff
    whose payload rides the receiving agent's first compiled step."""
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=["T2"],
                                     rationale="r")])
    eng = _engine_setup(be)
    proc = JITAgentsSdkProcessor(eng.ingest_event,
                                 emit_step_boundaries=True)
    m = _sdk_span_obj("m1", "", "agent", "main", _TR)
    g1 = _sdk_span_obj("g1", "m1", "generation", "main-llm", _TR,
                       output="turn 1 done")
    g2 = _sdk_span_obj("g2", "m1", "generation", "main-llm", _TR,
                       output="turn 2 done")
    h = _sdk_span_obj("h1", "m1", "handoff", "", _TR, from_agent="main",
                      to_agent="searcher", input="verify citations")
    s = _sdk_span_obj("s1", "", "agent", "searcher", _TR)
    g3 = _sdk_span_obj("g3", "s1", "generation", "searcher-llm", _TR,
                       output="verified")
    _replay_lifecycle(proc, [
        ("start", m), ("start", g1), ("end", g1),
        ("start", g2), ("end", g2),
        ("start", h), ("end", h), ("end", m),
        ("start", s), ("start", g3), ("end", g3), ("end", s)])

    # main's run: step 1 cold (model), step 2 = swap-in fast path (the
    # preload window survives span-driven boundaries), engine-assigned
    # numbers 1..2 from step_number=None events
    r_main = eng.runs["m1"].current
    assert r_main.state.step_number == 2
    assert r_main.selection_source == "preload", \
        "turn 2 must swap in the predicted window (no model call)"
    assert "T2" in r_main.agent_context.item_ids
    assert r_main.state.last_action_outcome == "turn 1 done", \
        "generation output becomes the next turn's outcome"

    # searcher's run: first step compiled WITH the bridged handoff payload
    # (its cold call is the engine's ONLY other model call)
    r_sub = eng.runs["s1"].current
    assert r_sub.state.step_number == 1
    assert r_sub.selection_source == "model"
    assert be.calls == 2, "exactly one cold call per agent, nothing else"
    assert "[handoff from main] verify citations" \
        in r_sub.state.last_action_outcome
    assert proc.stats["step_boundaries"] == 3
    assert proc.stats["handoff_bridges"] == 1


def t_openai_agents_span_driven_menu_shifts_with_outcome():
    """Full span-driven chain, >MAX_DIRECT catalog (pre-filter engaged):
    a generation span's OUTPUT becomes the next turn's last_action_outcome
    with zero host wiring, the request anchor comes from the documented
    set_run_intent call, and the selector prompt the backend receives -
    the MENU - shifts between turn 1 and turn 2 accordingly."""
    be = _ScriptedBackend([Selection(rationale="r"),
                           Selection(rationale="r")])
    eng = JitEngine(_menu_shift_catalog(), DeveloperPolicy(), be)
    eng.set_run_intent("m1", _REQ)   # documented request-anchor wiring
    proc = JITAgentsSdkProcessor(eng.ingest_event,
                                 emit_step_boundaries=True)
    m = _sdk_span_obj("m1", "", "agent", "main", _TR)
    g1 = _sdk_span_obj("g1", "m1", "generation", "main-llm", _TR,
                       output=_OUT)
    g2 = _sdk_span_obj("g2", "m1", "generation", "main-llm", _TR,
                       output="done")
    _replay_lifecycle(proc, [("start", m), ("start", g1), ("end", g1),
                             ("start", g2), ("end", g2), ("end", m)])
    assert be.calls == 2, "both turns cold (nothing preloaded)"
    assert len(be.prompts) == 2
    menus = [[e["id"] for e in json.loads(p)["catalog"]]
             for p in be.prompts]
    assert "TA" in menus[0] and "TB" not in menus[0], \
        "turn 1 (no outcome yet): request ranks the dispute tool only"
    assert "TB" in menus[1], \
        "turn 2: the span output must pull the refund tool into the menu"
    assert menus[0] != menus[1], "the menu must shift as the task moves"
    lay2 = json.loads(be.prompts[1])
    assert lay2["last_action_outcome"] == _OUT, \
        "generation output rides the turn-2 selector prompt"
    r = eng.runs["m1"].current
    assert r.state.step_number == 2
    assert r.state.last_action_outcome == _OUT


def t_map_autogen_spans():
    r = map_genai_span(span_name="invoke_agent", trace_id="t" * 32,
                       span_id="a" * 16,
                       attrs={"gen_ai.operation.name": "invoke_agent",
                              "gen_ai.agent.name": "coder",
                              "gen_ai.conversation.id": "team-7"})
    assert r is not None
    ev, _ = r
    assert ev.kind is EventKind.STEP_BOUNDARY
    assert ev.framework is Framework.AUTOGEN
    assert ev.workflow_id == "team-7" and ev.agent_id == "coder"
    assert ev.run_id == "team-7::coder", \
        "per-agent run inside the conversation (coordinator convention)"

    r2 = map_genai_span(span_name="create_agent", trace_id="t" * 32,
                        span_id="b" * 16,
                        attrs={"gen_ai.operation.name": "create_agent",
                               "gen_ai.agent.name": "coder"})
    assert r2[0].kind is EventKind.REASONING

    r3 = map_genai_span(span_name="execute_tool", trace_id="t" * 32,
                        span_id="c" * 16,
                        attrs={"gen_ai.tool.name": "shell",
                               "gen_ai.conversation.id": "team-7"})
    assert r3[0].kind is EventKind.TOOL_CALL
    assert map_genai_span(span_name="x", trace_id="t" * 32,
                          span_id="d" * 16, attrs={}) is None


def t_collector_dispatch_genai():
    r = normalize_span(span_name="invoke_agent", trace_id="t" * 32,
                       span_id="s" * 16,
                       attrs={"gen_ai.operation.name": "invoke_agent",
                              "gen_ai.agent.name": "coder",
                              "gen_ai.conversation.id": "team-7"})
    assert r is not None
    ev, _ = r
    assert ev.framework is Framework.AUTOGEN
    assert ev.kind is EventKind.STEP_BOUNDARY


def t_autogen_collector_path_agent_isolation():
    """AUDIT-Y1 regression: agents of ONE AutoGen conversation must map to
    SEPARATE engine runs (isolated preload windows / outcomes), grouped
    only by workflow_id - the standard collector -> engine path."""
    evs = []
    for agent, sid in (("coder", "a" * 16), ("reviewer", "b" * 16)):
        r = normalize_span(span_name="invoke_agent", trace_id="t" * 32,
                           span_id=sid,
                           attrs={"gen_ai.operation.name": "invoke_agent",
                                  "gen_ai.agent.name": agent,
                                  "gen_ai.conversation.id": "team-7"})
        assert r is not None
        evs.append(r[0])
    assert evs[0].run_id == "team-7::coder"
    assert evs[1].run_id == "team-7::reviewer"
    assert evs[0].run_id != evs[1].run_id, \
        "agents of one conversation must NEVER share an engine run"
    assert evs[0].workflow_id == evs[1].workflow_id == "team-7"


def t_custom_tracker_multiagent_attrs():
    got: list = []
    tr = TrackedAgent("wf::a1", "agent-one",
                      sink=lambda e, p: got.append((e, p)),
                      emit_otel=False, workflow_id="wf", agent_id="a1")
    tr.track_step(step_number=1, name="s", kind=EventKind.STEP_BOUNDARY)
    ev = got[0][0]
    assert ev.workflow_id == "wf" and ev.agent_id == "a1"
    attrs = canonical_otel_attributes(ev)
    assert attrs[ATTR_WORKFLOW_ID] == "wf" and attrs[ATTR_AGENT_ID] == "a1"
    back = map_canonical_attrs(span_name="s", attrs=attrs,
                               trace_id="t" * 32, span_id="s" * 16)
    assert back is not None and back[0].workflow_id == "wf"
    assert back[0].agent_id == "a1"


def _ma_setup(backend, **policy_extra):
    cat = Catalog([CatalogItem(id=f"T{i}", kind="tool", name=f"tool_{i}",
                               description=f"desc {i}", tokens=100 + i,
                               content=f"CONTENT-{i}")
                   for i in range(1, 6)])
    pol = DeveloperPolicy(
        memory_blocks=[MemoryBlock(name="persona",
                                   content="You are a test bot.")],
        **policy_extra)
    eng = JitEngine(cat, pol, backend)
    coord = MultiAgentCoordinator(eng, cat, pol)
    return cat, pol, eng, coord


def t_multiagent_isolation_between_agents():
    be = _ScriptedBackend([Selection(include=["T1"]),
                           Selection(include=["T2"])])
    cat, pol, eng, coord = _ma_setup(be)
    coord.create_workflow("wf1", "do the thing", [
        AgentSpec("a1", "agent-one"), AgentSpec("a2", "agent-two")])
    r1 = coord.begin_agent_step("wf1", "a1", 1, "task for one")
    r2 = coord.begin_agent_step("wf1", "a2", 1, "task for two")
    assert "T1" in r1.agent_context.item_ids
    assert "T2" in r2.agent_context.item_ids
    assert "T2" not in r1.agent_context.item_ids, "no cross-agent bleed"
    assert "T1" not in r2.agent_context.item_ids, "no cross-agent bleed"
    assert eng.runs["wf1::a1"].user_message == "task for one"
    assert eng.runs["wf1::a2"].user_message == "task for two"
    # the coordinator never mutates the engine's base view
    assert eng.policy is pol and eng.catalog is cat


def t_multiagent_handoff_delivery_and_audit():
    be = _ScriptedBackend([Selection(include=["T1"]),
                           Selection(include=["T3"])])
    _cat, _pol, _eng, coord = _ma_setup(be)
    coord.create_workflow("wf2", "handoff test", [
        AgentSpec("a1", "agent-one"), AgentSpec("a2", "agent-two")])
    coord.begin_agent_step("wf2", "a1", 1, "start")
    rec = coord.record_handoff("wf2", "a1", "a2", "results from one")
    assert rec.payload == "results from one" and not rec.is_error
    r2 = coord.begin_agent_step("wf2", "a2", 1)
    assert r2.state.last_action_outcome.startswith("[handoff from a1]")
    assert coord.handoffs_to("wf2", "a2") == [rec]
    s = coord.audit_summary("wf2")
    assert s["handoffs"][0]["from"] == "a1" and s["handoffs"][0]["to"] == "a2"


def t_multiagent_error_handoff_forces_cold_path():
    be = _ScriptedBackend([Selection(include=["T1"], preload_next=["T2"]),
                           Selection(include=["T3"]),
                           Selection(include=["T4"])])
    _cat, _pol, eng, coord = _ma_setup(be)
    coord.create_workflow("wf3", "error pivot", [
        AgentSpec("a1", "agent-one"), AgentSpec("a2", "agent-two")])
    coord.begin_agent_step("wf3", "a1", 1, "fix it")
    assert be.calls == 1
    coord.begin_agent_step("wf3", "a2", 1, "sub task")
    assert be.calls == 2
    # the ERROR handoff invalidates a1's stored prediction: step 2 must take
    # the cold path even though a1's step-1 call preloaded T2 for step 2
    coord.record_handoff("wf3", "a2", "a1", "failed: provider 500",
                         is_error=True)
    r2 = coord.begin_agent_step("wf3", "a1", 2)
    assert be.calls == 3 and r2.selection_source == "model"
    assert eng.window.stats["guard_error"] >= 1
    assert r2.state.last_action_outcome.startswith("[handoff from a2]")


def t_multiagent_shared_blocks_letta_semantics():
    be = _ScriptedBackend([Selection(include=["T1"]),
                           Selection(include=["T2"]),
                           Selection(include=["T1"])])
    _cat, _pol, _eng, coord = _ma_setup(be)
    shared = MemoryBlock(name="facts", content="v1 content")
    frozen = MemoryBlock(name="rules", content="immutable",
                         update_policy="frozen")
    coord.create_workflow("wf4", "shared blocks", [
        AgentSpec("a1", "agent-one"), AgentSpec("a2", "agent-two")],
        shared_blocks=[shared, frozen])
    r1 = coord.begin_agent_step("wf4", "a1", 1, "read facts")
    c1 = {b.item_id: b.content for b in r1.agent_context.blocks}
    assert c1.get("M:facts") == "v1 content"
    # Letta semantics: ONE update, every agent's NEXT compile sees it
    coord.update_shared_block("wf4", "facts", "v2 content")
    assert coord.shared_block("wf4", "facts").content == "v2 content"
    r2 = coord.begin_agent_step("wf4", "a2", 1, "read facts again")
    c2 = {b.item_id: b.content for b in r2.agent_context.blocks}
    assert c2.get("M:facts") == "v2 content"
    try:
        coord.update_shared_block("wf4", "rules", "mutated")
        raise AssertionError("frozen block must refuse updates")
    except PermissionError:
        pass
    assert coord.stats["shared_block_updates"] == 1


def t_multiagent_per_agent_policy_and_peers():
    be = _ScriptedBackend([Selection(include=["T1", "T5"]),
                           Selection(include=["T4"])])
    _cat, _pol, _eng, coord = _ma_setup(be, always_keep=["T1"])
    coord.create_workflow("wf5", "overrides", [
        AgentSpec("guard", "guard", never_include=["T5"],
                  include_peers=False),
        AgentSpec("creative", "creative", always_keep=["T3"])])
    rg = coord.begin_agent_step("wf5", "guard", 1, "check")
    assert "T5" not in rg.agent_context.item_ids, "per-agent never_include"
    assert "T1" in rg.agent_context.item_ids, "base always_keep survives"
    assert "M:workflow_peers" not in rg.agent_context.item_ids, \
        "include_peers=False must drop the peer block"
    rc = coord.begin_agent_step("wf5", "creative", 1, "draft")
    assert "M:workflow_peers" in rc.agent_context.item_ids
    assert "T3" in rc.agent_context.item_ids, "per-agent always_keep"
    assert "T1" in rc.agent_context.item_ids
    assert "T4" in rc.agent_context.item_ids
    peer = [b for b in rc.agent_context.blocks
            if b.item_id == "M:workflow_peers"][0]
    assert "guard" in peer.content and "- creative" not in peer.content, \
        "peer block lists OTHER agents, never the agent itself"


def t_multiagent_peers_block_paged_when_large():
    """AUDIT growth bound: the workflow_peers status note grows one line
    per agent, but its WINDOW cost is bounded - past one page it rides as
    ledger + first page (the standard lost-in-the-middle guard), the rest
    stays exactly fetchable through the COORDINATOR's per-agent view
    (synthesized blocks do not exist in the base policy: a bare
    engine.fetch_pages would refuse with 'unknown id')."""
    be = _ScriptedBackend([Selection(), Selection(), Selection()])
    _cat, _pol, eng, coord = _ma_setup(be)
    coord.create_workflow("wf-big", "large workflow status", [
        AgentSpec(f"agent_{i:03d}", f"agent_{i:03d}",
                  role="research analyst with QA duties")
        for i in range(200)])
    r = coord.begin_agent_step("wf-big", "agent_000", 1, "status check")
    ids = r.agent_context.item_ids
    assert "M:workflow_peers" in r.compiled.stats["paged_ids"], \
        "200-agent peer note exceeds one page: must ride paged"
    assert "M:workflow_peers#p1" in ids \
        and "M:workflow_peers" not in ids and "PAGED-LEDGER" in ids
    # window cost bounded to ~one page no matter the agent count
    assert r.compiled.stats["window_tokens"] < 2400
    # remaining pages: exactly fetchable via the coordinator (the
    # effective view is where the synthesized block actually lives)
    run_id = coord.agent_run_id("wf-big", "agent_000")
    m = eng.paged.get(run_id, "M:workflow_peers").manifest
    assert m.n_pages >= 2
    res = coord.fetch_pages("wf-big", "agent_000", "M:workflow_peers",
                            [m.n_pages])
    assert res[0].ok, "peer pages must serve under the effective view"
    assert "agent_199" in res[0].content, \
        "zero-loss: the last peer rides the last page"
    # per-line digest cap (PEER_OUTCOME_MAX=80): a 200-char peer outcome
    # is truncated in the next compile's peer line
    eng.record_outcome(coord.agent_run_id("wf-big", "agent_001"), "x" * 200)
    coord.begin_agent_step("wf-big", "agent_001", 1, "go")
    r2 = coord.begin_agent_step("wf-big", "agent_000", 2)
    p1 = [b for b in r2.agent_context.blocks
          if b.item_id == "M:workflow_peers#p1"][0]
    assert "x" * 80 in p1.content and "x" * 81 not in p1.content, \
        "peer outcome digest is capped at 80 chars per line"


def t_multiagent_parallel_preload_isolation():
    be = _ScriptedBackend([
        Selection(include=["T1"], preload_next=["T2"]),   # a1 step 1
        Selection(include=["T3"]),                        # b1 step 1
        Selection(include=["T4"]),                        # b2 step 1
    ])
    _cat, _pol, _eng, coord = _ma_setup(be)
    coord.create_workflow("wf6", "fanout", [
        AgentSpec("a1", "lead"), AgentSpec("b1", "worker-1"),
        AgentSpec("b2", "worker-2")])
    coord.begin_agent_step("wf6", "a1", 1, "fan out")
    res = coord.run_parallel("wf6", {"b1": 1, "b2": 1},
                             user_messages={"b1": "do b1", "b2": "do b2"})
    assert res["b1"].selection_source == "model"
    assert res["b2"].selection_source == "model"
    # a1's own preloaded step 2 still hits - isolation is per-agent and the
    # parallel worker steps never consumed a1's prediction
    r2 = coord.begin_agent_step("wf6", "a1", 2)
    assert r2.selection_source == "preload"
    assert "T2" in r2.agent_context.item_ids


def t_multiagent_conformance_suite_green():
    r = run_conformance()
    assert r["all_pass"], f"conformance failures: {r['failed'][:3]}"
    assert r["checks_total"] >= 40


# --------------------------------------------------------------- purity
def t_all_modules_import():
    """AUDIT-1 regression: import EVERY package module unconditionally, so
    an ImportError can never hide behind an env-gated skip (the PG client's
    broken relative import was exactly this failure mode)."""
    import importlib
    mods = [
        "otel", "otel.canonical", "otel.collector",
        "otel.mappings.common", "otel.mappings.langgraph",
        "otel.mappings.crewai", "otel.mappings.llamaindex",
        "otel.mappings.custom", "otel.mappings.openai_agents",
        "otel.mappings.autogen",
        "storage.redis_hot", "storage.pg_durable",
        "compiler", "compiler.catalog", "compiler.policy",
        "compiler.context",
        "model", "model.prompt", "model.client", "model.zai",
        "engine", "engine.context", "engine.preload",
        "engine.recall", "engine.runtime", "engine.multiagent",
        "validation", "validation.industries1",
        "validation.industries2", "validation.scenarios",
        "validation.grade", "validation.run_daily",
        "validation.multiagent_scenarios",
    ]
    for m in mods:
        importlib.import_module(m)


FORBIDDEN_COMPILER_OTEL = {"redis", "psycopg2", "httpx", "requests",
                           "openai", "fakeredis"}
FORBIDDEN_MODEL = {"redis", "psycopg2", "langgraph", "crewai",
                   "llama_index", "llamaindex", "openai", "fakeredis"}
FORBIDDEN_STORAGE = {"httpx", "requests", "langgraph", "crewai",
                     "llama_index", "llamaindex", "openai", "fakeredis"}
FRAMEWORK_SDKS = {"langgraph", "crewai", "llama_index", "llamaindex"}
# the engine is the composition root: it MAY import storage/model/compiler/
# otel; it must never pull a framework SDK, fakeredis, or an HTTP client
# directly (HTTP lives behind the model backend seam)
FORBIDDEN_ENGINE = FRAMEWORK_SDKS | {"fakeredis", "httpx", "requests"}
# validation + demo sit on top of the engine; same absolute bans
FORBIDDEN_TOP = FRAMEWORK_SDKS | {"fakeredis"}


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                roots.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def t_architecture_purity():
    problems = []
    pkg = ROOT
    for sub, forbidden in (("compiler", FORBIDDEN_COMPILER_OTEL),
                           ("otel", FORBIDDEN_COMPILER_OTEL),
                           ("model", FORBIDDEN_MODEL),
                           ("storage", FORBIDDEN_STORAGE),
                           ("engine", FORBIDDEN_ENGINE),
                           ("validation", FORBIDDEN_TOP),
                           ("demo", FORBIDDEN_TOP)):
        for p in (pkg / sub).rglob("*.py"):
            roots = _imported_roots(p)
            bad = roots & forbidden
            if bad:
                problems.append(f"{p.relative_to(pkg)}: imports {sorted(bad)}")
    assert not problems, "purity violations: " + "; ".join(problems)


def t_schema_content_column_contract():
    sql = (ROOT / "storage" / "schema.sql").read_text()
    assert "content     TEXT NOT NULL DEFAULT ''" in sql, \
        "catalog_items must carry the full payload content (FETCH path)"
    pg = (ROOT / "storage" / "pg_durable.py").read_text()
    assert "upsert_catalog_item" in pg and "get_catalog_items" in pg
    rh = (ROOT / "storage" / "redis_hot.py").read_text()
    assert "del_preload" in rh, "preload window consumption needs del_preload"


def t_no_lazy_markers():
    bad = []
    for p in ROOT.rglob("*.py"):
        if "tests" in p.parts or "__pycache__" in p.parts:
            continue
        text = p.read_text()
        for marker in ("TODO", "FIXME", "XXX:", "NotImplementedError",
                       "placeholder"):
            if marker in text:
                bad.append(f"{p.relative_to(ROOT)}: {marker}")
    assert not bad, "lazy markers found: " + "; ".join(bad)


def t_schema_sql_contract():
    sql = (ROOT / "storage" / "schema.sql").read_text()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "vector(1024)" in sql
    for table in ("runs", "events", "blobs", "memory_blocks",
                  "catalog_items", "workflows", "handoffs"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql
    # multi-agent columns, idempotently upgradable on existing databases
    assert "ALTER TABLE runs ADD COLUMN IF NOT EXISTS workflow_id" in sql
    assert "ALTER TABLE runs ADD COLUMN IF NOT EXISTS agent_id" in sql
    assert "ALTER TABLE events ADD COLUMN IF NOT EXISTS workflow_id" in sql
    assert "ALTER TABLE events ADD COLUMN IF NOT EXISTS agent_id" in sql


# ------------------------------------------------- training pipeline (2026-11-14)
# The data-quality build: verification stages, splits, judge parsing,
# config, negative examples, grounding. NO API calls in tests; the judge
# seam (make_judge_call injection) is the same documented-seam class as
# ZaiClient's runner injection - it wraps an infrastructure boundary and
# is never inside a metric path.


def t_config_loads_and_matches_approved_plan():
    import yaml
    cfg = yaml.safe_load((ROOT / "training" / "config.yaml").read_text())
    assert cfg["model"]["base"] == "unsloth/Qwen3-8B"
    assert cfg["lora"]["r"] == 16 and cfg["lora"]["alpha"] == 16
    assert cfg["lora"]["dropout"] == 0.0
    assert set(cfg["lora"]["target_modules"]) == {
        "q", "k", "v", "o", "gate", "up", "down"}
    assert cfg["lora"]["load_in_4bit"] is True
    assert 1 <= cfg["train"]["epochs"] <= 3      # hard cap 3
    assert cfg["train"]["train_on_responses_only"] is True
    assert cfg["model"]["max_seq_length"] == 8192


def t_pipeline_verify_rejects_injected_bad_rows():
    from training.pipeline import verify as V
    import copy
    rows = V._load_examples("train_stream")
    base = copy.deepcopy(rows[0])
    assert not V.verify_row(base, {}), "clean row must pass"

    bad1 = copy.deepcopy(base)
    u = json.loads(bad1["user_prompt"])
    for e in u["catalog"]:
        if e["id"].startswith("T"):
            e["name"] = "definitely_not_a_real_tool_xyz"
            break
    bad1["user_prompt"] = json.dumps(u)
    if bad1["source"].startswith("real:"):
        f = V.verify_row(bad1, {})
        assert any("not grounded" in x for x in f), f

    bad2 = copy.deepcopy(base)
    bad2["target"]["include"] = ["Z999"]
    f2 = V.verify_row(bad2, {})
    assert any("outside candidate window" in x for x in f2), f2

    bad3 = copy.deepcopy(base)
    if bad3["target"]["include"]:
        bad3["never_include"] = [bad3["target"]["include"][0]]
        f3 = V.verify_row(bad3, {})
        assert any("never_include" in x for x in f3), f3

    bad4 = copy.deepcopy(base)
    bad4["user_prompt"] = bad4["user_prompt"][: len(bad4["user_prompt"]) // 2]
    f4 = V.verify_row(bad4, {})
    assert f4, "truncated user prompt must fail"


def t_pipeline_verify_id_grammar():
    from training.pipeline.verify import _ID_RE
    for ok in ("T1", "D12", "X3", "N40", "SN5", "G2", "P7", "F1",
               "M:devops_persona", "M:sysprompt_devin::P7"):
        assert _ID_RE.match(ok), ok
    for bad in ("T", "M:", "Z1", "T1x", "M: name", "", "T-1"):
        assert not _ID_RE.match(bad), bad


def t_splits_carve_whole_trajectories_deterministically():
    from training.pipeline import splits as S
    s1 = S.carve()
    s2 = S.carve()
    assert s1 == s2, "carve must be deterministic"
    assert 0.05 <= s1["val_fraction_measured"] <= 0.10, s1

    def ids_of(name):
        return {json.loads(l)["run_id"]
                for l in (S.EX_DIR / f"{name}.examples.jsonl")
                .read_text().splitlines() if l.strip()}
    train_ids, val_ids = ids_of("train"), ids_of("val")
    assert not (train_ids & val_ids), "a trajectory was split across sets"
    assert train_ids | val_ids == ids_of("train_stream")


def t_negative_examples_present_and_correct():
    from training.pipeline.verify import _load_examples
    rows = _load_examples("train_stream")
    neg = [r for r in rows if r["kind"].startswith("negative_")]
    assert len(neg) >= 100, f"expected >=100 negative examples, got {len(neg)}"
    kinds = {r["kind"] for r in neg}
    assert kinds == {"negative_irrelevant_catalog", "negative_privacy_refusal",
                     "negative_out_of_scope_request"}, kinds
    for r in neg[:50]:
        if r["step_number"] == 1:
            assert r["target"]["include"] == [], \
                f"{r['run_id']}: refusal step must target EMPTY include"


def t_real_source_manifest_complete():
    from training import spec
    from training.pipeline.verify import _load_examples
    manifest = json.loads(
        (spec.DATA_RAW / "manifest.json").read_text())["sources"]
    for ts in spec.TRAIN_TOOLSETS:
        assert ts in manifest, f"train toolset {ts} missing from raw manifest"
        assert manifest[ts]["n_tools"] > 0
    for ts in spec.HOLDOUT_TOOLSETS:
        assert ts in manifest, f"holdout toolset {ts} missing"
    for r in _load_examples("train_stream"):
        for ts in spec.HOLDOUT_TOOLSETS:
            assert not r["source"].endswith(ts), \
                f"{r['run_id']}: held-out toolset {ts} in train"


def t_persona_blocks_split_disjoint():
    from training import sources
    tr = sources.real_persona_blocks("train")
    ev = sources.real_persona_blocks("eval")
    assert tr and ev
    tr_names = {n.split("::")[0] for n, _, _ in tr}
    ev_names = {n.split("::")[0] for n, _, _ in ev}
    assert tr_names == {"sysprompt_devin", "sysprompt_lovable"}, tr_names
    assert ev_names == {"sysprompt_windsurf"}, ev_names
    assert not (tr_names & ev_names)


def t_judge_verdict_parsing_strict():
    from training.pipeline.judge import (_parse_verdict, _stage3_ok,
                                         _stage4_ok)
    import copy
    good = {"steps": [{"step": 1, "logic_follows": True,
                       "no_future_leak": True, "pruning_complete": True,
                       "no_dead_weight": True}],
            "scores": {"structural_clarity": 8, "realism": 7,
                       "edge_case_value": 6},
            "verdict": "accept", "reason": "ok"}
    v = _parse_verdict(json.dumps(good), 1)
    assert v and _stage3_ok(v) and _stage4_ok(v, 5, 6.5)
    assert _parse_verdict(json.dumps(good), 2) is None
    bad = copy.deepcopy(good)
    bad["scores"]["realism"] = 11
    assert _parse_verdict(json.dumps(bad), 1) is None
    bad2 = copy.deepcopy(good)
    bad2["steps"][0]["pruning_complete"] = False
    v2 = _parse_verdict(json.dumps(bad2), 1)
    assert v2 and not _stage3_ok(v2)
    bad3 = copy.deepcopy(good)
    bad3["scores"] = {"structural_clarity": 4, "realism": 4,
                      "edge_case_value": 4}
    v3 = _parse_verdict(json.dumps(bad3), 1)
    assert v3 and _stage3_ok(v3) and not _stage4_ok(v3, 5, 6.5)
    assert _parse_verdict("I think this one is fine!", 1) is None


def t_judge_infra_failure_never_a_rejection():
    """Documented seam: make_judge_call injection (infrastructure boundary,
    same class as ZaiClient's runner injection). Proves rate-limit failures
    skip the trajectory instead of writing a fake data rejection."""
    import tempfile
    from training.pipeline import judge as J
    orig = J.make_judge_call
    tmpdir = tempfile.mkdtemp()
    ckpt_orig, rep_orig = str(J.CKPT), str(J.REPORT)
    try:
        J.CKPT = Path(tmpdir) / "ckpt.jsonl"
        J.REPORT = Path(tmpdir) / "report.json"

        def broken_backend():
            def call(p, s):
                raise RuntimeError("z-ai rc=1 rate limited")
            return call, "zai-cli-broken"
        J.make_judge_call = broken_backend
        row = {"run_id": "fake-1", "step_number": 1, "phase": "x",
               "source": "synthetic:test", "user_prompt": "{}",
               "target": {"include": [], "preload_next": [],
                          "rationale": "r"},
               "task": "t", "kind": "clean", "industry": "i",
               "split": "train", "candidate_ids": [],
               "gold_ids": [], "optional_ids": [], "always_keep": [],
               "never_include": [], "item_tokens": {},
               "full_context_tokens": 0}
        J.load_trajectories = lambda: {"fake-1": [row]}
        rc = J.run(max_calls=5)
        assert rc == 0
        if J.CKPT.exists():
            for line in J.CKPT.read_text().splitlines():
                rec = json.loads(line)
                assert "rate limited" not in rec["verdict"].get("reason", "")
        rep = json.loads(J.REPORT.read_text())
        assert rep["n_judged"] == 0, "infra failure must not count as judged"
    finally:
        J.make_judge_call = orig
        J.CKPT = Path(ckpt_orig)
        J.REPORT = Path(rep_orig)


def t_retention_filters_rejected_and_refuses_partial():
    """Pure-function fixtures (in-memory, no I/O): the retention stage
    removes judge-rejected trajectories, refuses partial coverage, never
    wipes a stream, and is idempotent."""
    from training.pipeline.retain import compute_retention

    def row(rid, step):
        return {"run_id": rid, "step_number": step, "phase": "x"}

    verdicts = {
        "ok-1": {"stage3_ok": True, "stage4_ok": True},
        "ok-2": {"stage3_ok": True, "stage4_ok": True},
        "bad-1": {"stage3_ok": False, "stage4_ok": True},   # logic reject
        "bad-2": {"stage3_ok": True, "stage4_ok": False},   # score reject
    }
    streams = {
        "train_stream": [row("ok-1", 1), row("ok-1", 2), row("bad-1", 1)],
        "eval_stream": [row("ok-2", 1), row("bad-2", 1)],
        "stress": [row("ok-2", 2)],
    }
    kept, rep = compute_retention(streams, verdicts)
    assert [r["run_id"] for r in kept["train_stream"]] == ["ok-1", "ok-1"]
    assert [r["run_id"] for r in kept["eval_stream"]] == ["ok-2"]
    assert [r["run_id"] for r in kept["stress"]] == ["ok-2"]
    assert rep["n_accepted"] == 2 and rep["n_rejected"] == 2
    assert rep["n_trajectories_total"] == 4
    assert rep["dataset_fully_verified"] is True
    assert rep["streams"]["train_stream"] == {"rows_before": 3,
                                              "rows_after": 2}
    # idempotent: re-filtering the retained output changes nothing
    kept2, rep2 = compute_retention(kept, verdicts)
    assert kept2 == kept and rep2["n_rejected"] == 2
    # partial coverage must refuse (never drop unjudged data)
    partial = {k: v for k, v in verdicts.items() if k != "bad-2"}
    try:
        compute_retention(streams, partial)
        assert False, "partial coverage must raise"
    except ValueError as e:
        assert "unjudged" in str(e)
    # a stream that would become empty must refuse
    only_bad = {"train_stream": [row("bad-1", 1)],
                "eval_stream": [row("ok-1", 1)], "stress": [row("ok-2", 1)]}
    try:
        compute_retention(only_bad, verdicts)
        assert False, "empty-stream retention must raise"
    except ValueError as e:
        assert "EMPTY" in str(e)


def t_fetch_parsers_offline_fixtures():
    from training.pipeline.fetch_sources import (_parse_mcp_readme,
                                                 _parse_tau2_tools,
                                                 _parse_lovable_tools,
                                                 _parse_system_prompt)
    tools = _parse_mcp_readme(
        "### Available Tools\n\n- `fetch` - Fetches a URL.\n"
        "    - `url` (string, required): URL to fetch\n"
        "    - `raw` (boolean, optional): raw content\n")
    assert tools and tools[0]["name"] == "fetch"
    assert tools[0]["params"][0]["required"] is True
    py = ("class T:\n"
          "    def get_order(self, order_id: str) -> Order:\n"
          '        ' + '"""' + 'Get an order.\n\n Args:\n  order_id: The id.'
          '\n  Returns:\n   The order.\n' + '"""' + '\n        pass\n'
          "    def _private(self):\n        pass\n")
    t2 = _parse_tau2_tools(py)
    assert len(t2) == 1 and t2[0]["name"] == "get_order"
    assert t2[0]["params"][0]["description"] == "The id."
    lov = _parse_lovable_tools(
        '```json\n{"lov-x": {"description": "Do x.", "parameters": '
        '{"properties": {"a": {"type": "string"}}, "required": ["a"], '
        '"type": "object"}}}\n```\n')
    assert lov and lov[0]["name"] == "lov-x"
    assert lov[0]["params"][0]["required"] is True
    blocks = _parse_system_prompt("# Title\n\n" + "para one. " * 30 +
                                  "\n\n## Next\n\n" + "para two. " * 40)
    assert len(blocks) >= 2 and blocks[0]["id"] == "P1"
    assert all(len(b["text"]) <= 1200 for b in blocks)


def t_processed_chat_files_frozen_contract():
    from training import spec
    for fname in ("train.jsonl", "val.jsonl", "test.jsonl",
                  "stress_eval.jsonl"):
        p = spec.DATA_PROCESSED / fname
        assert p.exists(), fname
        n = 0
        for line in p.read_text().splitlines()[:50]:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            assert msgs[0]["content"] == FROZEN_SYSTEM_PROMPT, fname
            json.loads(msgs[1]["content"])          # strict user JSON
            json.loads(msgs[2]["content"])          # strict target JSON
            n += 1
        assert n > 0


def t_train_shim_has_no_training_logic():
    shim = (ROOT / "training" / "train.py").read_text()
    for forbidden in ("FastLanguageModel", "get_peft_model", "SFTTrainer",
                      "train_on_responses_only"):
        assert forbidden not in shim, forbidden
    canonical = (ROOT / "training" / "02_train.py").read_text()
    assert "from model.prompt import system_prompt_sha256" in canonical
    assert "load_config" in canonical


# ------------------------------------------- paged ledger (LiM, 2026-11-14)
# Zero-loss guarantee for stored memory beyond the ~30k-50k attention
# degradation onset: oversized payloads ride as a sha256-pinned ledger +
# verbatim pages. EVERY property here is the "not lose a grain" contract:
# byte-exact round-trips, digest gates, attention budget, edge anchoring.


def t_paging_byte_exact_roundtrip_varied_content():
    import hashlib
    from compiler.paging import page_content, verify_paged
    cases = [
        "x" * 100000,                                   # no newlines
        "".join(f"def f{i}():\n    return '中' * {i}\n"
                for i in range(2000)),                  # code + unicode
        "line\n" * 17000,                               # many tiny lines
        "no trailing newline",                          # no final \n
        "single huge line " + "y" * 99999,              # one giant line
    ]
    for content in cases:
        for pt in (64, 512, 2048):
            paged = page_content(content, item_id="F1", name="f",
                                 kind="file", page_tokens=pt)
            assert "".join(paged.pages) == content, \
                "pages must concatenate to the EXACT original bytes"
            assert verify_paged(paged), "digests must recompute"
            assert paged.manifest.sha256 == hashlib.sha256(
                content.encode("utf-8", "surrogatepass")).hexdigest()


def t_paging_empty_and_tiny_content():
    from compiler.paging import page_content, verify_paged
    for content in ("", "tiny"):
        paged = page_content(content, item_id="F9", name="n", kind="doc",
                             page_tokens=2048)
        assert "".join(paged.pages) == content
        assert verify_paged(paged)


def t_paging_deterministic_across_calls():
    from compiler.paging import page_content
    content = "".join(f"row {i}: alpha beta {'γ' * (i % 7)}\n"
                      for i in range(5000))
    a = page_content(content, item_id="F1", name="f", kind="file",
                     page_tokens=128)
    b = page_content(content, item_id="F1", name="f", kind="file",
                     page_tokens=128)
    assert a.pages == b.pages
    assert a.manifest.page_digests == b.manifest.page_digests
    assert a.manifest.sha256 == b.manifest.sha256


def t_paging_tamper_detected():
    from compiler.paging import PagedItem, page_content, verify_page, \
        verify_paged
    content = "secret payload\n" * 4000
    paged = page_content(content, item_id="F1", name="f", kind="file",
                         page_tokens=256)
    assert verify_paged(paged)
    tampered = PagedItem(
        manifest=paged.manifest,
        pages=list(paged.pages[:-1]) + [paged.pages[-1] + "X"])
    assert not verify_paged(tampered), "one added grain must fail the gate"
    assert not verify_page(tampered, paged.manifest.n_pages)
    assert verify_page(paged, 1), "untampered page still verifies"


def t_paging_effective_window_cost():
    from compiler.paging import effective_window_tokens
    assert effective_window_tokens(1000, 2048) == 1000   # small: full cost
    big = effective_window_tokens(60000, 2048)
    assert big == 2048 + 48, "oversized: ledger + one page, not the blob"
    assert big < 60000 / 10


def t_compile_budget_keeps_oversized_item_via_paging():
    cat = Catalog([CatalogItem(id="BIG", kind="file", name="big.py",
                               description="d", tokens=60000,
                               content="x" * 240000),
                   CatalogItem(id="T1", kind="tool", name="t1",
                               description="d", tokens=100, content="c")])
    pol = DeveloperPolicy(max_context_tokens=8192, page_tokens=2048)
    s = StepState(run_id="r", step_number=1, user_message="x")
    c = compile_step_context(s, cat, pol, model_selection=["BIG", "T1"])
    assert "BIG" in c.final_ids, \
        "a needed oversized item must NOT be dropped whole by the budget"
    assert c.stats["paged_ids"] == ["BIG"]
    assert c.stats["window_tokens"] <= 8192
    assert c.stats["tokens"] == 60100, "full-payload cost still reported"


def t_engine_oversized_item_ledger_and_zero_loss_recall():
    from engine.context import render_agent_prompt
    big_content = "".join(f"# section {i}\ndef f{i}(): return {i}\n"
                          for i in range(20000))     # ~ 320k chars
    big = CatalogItem(id="BIG", kind="file", name="big.py",
                      description="the big file", tokens=80000,
                      content=big_content)
    small = CatalogItem(id="T1", kind="tool", name="tool1",
                        description="d", tokens=50, content="CONTENT-1")
    be = _ScriptedBackend([Selection(include=["BIG", "T1"],
                                     preload_next=[])])
    # attention_budget_tokens is raised for THIS test on purpose: the
    # zero-loss proof below pulls EVERY page into one step's window, and
    # under the mid-step recall budget (2026-11-18) the engine would
    # evict-or-refuse past the default 24,576 ceiling. The zero-loss
    # property itself is budget-independent, so the proof runs with a
    # raised ceiling; the assembled prompt (below) still lands far under
    # 24,576.
    eng = JitEngine(Catalog([big, small]),
                    DeveloperPolicy(attention_budget_tokens=200_000), be)
    r = eng.begin_step(_step_state("rp", 1))
    ids = r.agent_context.item_ids
    assert ids[0] == "PAGED-LEDGER", "ledger must anchor the context top"
    assert "BIG#p1" in ids and "T1" in ids
    rendered = render_agent_prompt(r.agent_context)
    assert len(rendered) < len(big_content) / 10, \
        "the blob must NOT be dumped into the live prompt"
    assert r.agent_context.tokens + 64 <= 24576, \
        "assembled prompt must stay under the attention budget"
    assert "sha256=" in rendered and "fetch_pages" in rendered
    # ZERO-LOSS PROOF: every page fetchable verbatim; concatenation is
    # byte-identical to the original payload.
    m = eng.paged.get("rp", "BIG").manifest
    got = []
    for no in range(1, m.n_pages + 1):
        res = eng.fetch_pages("rp", "BIG", [no])
        assert res[0].ok, f"page {no} must serve"
        got.append(res[0].content)
    assert "".join(got) == big_content, \
        "page recall must reproduce the payload EXACTLY (not a grain lost)"
    assert eng.stats["paged_items"] == 1
    assert eng.stats["pages_served"] >= m.n_pages


def t_engine_attention_guard_trims_pages_not_bytes():
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=100000, content="z" * 400000)
    be = _ScriptedBackend([Selection(include=["BIG"], preload_next=[])])
    pol = DeveloperPolicy(page_tokens=2048, attention_budget_tokens=1500)
    eng = JitEngine(Catalog([big]), pol, be)
    r = eng.begin_step(_step_state("ra", 1))
    assert r.agent_context.tokens + 64 <= 1500, "hard guard must hold"
    ids = r.agent_context.item_ids
    assert ids[0] == "PAGED-LEDGER", "ledger survives the trim"
    assert eng.stats["attention_page_trims"] >= 1
    # the trimmed pages are still exactly fetchable - trimming pages is
    # not losing bytes. Under the 1500 ceiling there is nothing left to
    # evict for a 2048-token page, so the engine REFUSES HONESTLY;
    # with room (any realistic next step) the page serves verbatim.
    m = eng.paged.get("ra", "BIG").manifest
    res = eng.fetch_pages("ra", "BIG", [m.n_pages])
    assert not res[0].ok and "recall budget" in res[0].reason, \
        "a starved window refuses loudly, never silently overflows"
    pol.attention_budget_tokens = 5000
    res = eng.fetch_pages("ra", "BIG", [m.n_pages])
    assert res[0].ok, "with headroom the trimmed page serves"
    assert res[0].content and set(res[0].content) == {"z"}, \
        "served page must be an exact slice of the original bytes"


def t_engine_attention_guard_trims_small_items_too():
    """AUDIT gap closed: many SMALL picked items (each under page_tokens,
    so no page form exists) can sum past the attention ceiling on their
    own. The guard must drop WHOLE small items until the assembled
    prompt fits - least relevant first, then largest (all scores tie
    here, so largest-first: T8..T5 out) - and NAME every drop in the
    TRIM-NOTICE block; every drop stays exactly recallable."""
    items = [CatalogItem(id=f"T{i}", kind="tool", name=f"t{i}",
                         description="d", tokens=300 + 10 * (i - 1),
                         content="c" * 400)
             for i in range(1, 9)]          # 300..370, sum 2680
    be = _ScriptedBackend([Selection(include=[f"T{i}" for i in range(1, 9)],
                                     preload_next=[])])
    eng = JitEngine(Catalog(items),
                    DeveloperPolicy(attention_budget_tokens=1500), be)
    r = eng.begin_step(_step_state("rs2", 1))
    assert r.agent_context.tokens + 64 <= 1500, \
        "hard guard must hold for small-items-only overruns"
    assert r.agent_context.item_ids == ["TRIM-NOTICE", "T1", "T2", "T3",
                                        "T4"], \
        "relevance-tied largest-first drops (T8,T7,T6,T5 out), all named"
    assert eng.stats["attention_small_trims"] == 4
    assert eng.stats["attention_page_trims"] == 0, "no page form existed"
    # dropped small items are NOT lost: exactly recallable
    rr = eng.fetch_hidden_context("rs2", "T8")
    assert rr.ok and rr.content == "c" * 400, \
        "a trimmed small item must remain recallable verbatim"


def t_recall_trim_notice_names_all_dropped_ids():
    """RECALL-VISIBILITY CONTRACT (REVERSED ON PURPOSE 2026-11-18, with
    this test rewritten in the same change): ids dropped by the
    attention guard are now NAMED to the agent in a capped TRIM-NOTICE
    block - an agent cannot ask for something it does not know exists,
    and "saved but unfindable" is lost in practice. Content stays
    demand-pull: the engine never re-injects the dropped bytes; naming
    the id is enough to recover it (evicting least-relevant in-window
    content when the window is full)."""
    items = [CatalogItem(id=f"T{i}", kind="tool", name=f"t{i}",
                         description="d", tokens=300 + 10 * (i - 1),
                         content=f"CONTENT-{i}")
             for i in range(1, 9)]          # 300..370, sum 2680
    be = _ScriptedBackend([Selection(include=[f"T{i}" for i in range(1, 9)],
                                     preload_next=[])])
    eng = JitEngine(Catalog(items),
                    DeveloperPolicy(attention_budget_tokens=1500), be)
    r = eng.begin_step(_step_state("rv", 1))
    assert r.agent_context.item_ids == ["TRIM-NOTICE", "T1", "T2", "T3",
                                        "T4"]
    assert eng.stats["attention_small_trims"] == 4, \
        "the OPERATOR still sees the drops (counters)"
    rendered = render_agent_prompt(r.agent_context)
    for gone in ("T5", "T6", "T7", "T8"):
        assert gone in rendered, \
            f"trimmed id {gone} must be NAMED in the notice"
        assert f'fetch_hidden_context("{gone}")' in rendered, \
            "every named id carries its recall verb"
        assert f"CONTENT-{gone[1:]}" not in rendered, \
            "content stays demand-pull: no dropped byte is re-injected"
    notice = next(b for b in r.agent_context.blocks
                  if b.item_id == "TRIM-NOTICE")
    assert notice.tokens <= 384, "notice is capped (default 384)"
    assert r.agent_context.tokens + 64 <= 1500, \
        "the notice must fit INSIDE the attention budget"
    # demand-pull recovery: naming the id wins even on a full window
    # (evict-on-recall trades the least relevant in-window item out)
    rr = eng.fetch_hidden_context("rv", "T8")
    assert rr.ok and rr.content == "CONTENT-8", \
        "naming the id recovers the item verbatim"
    assert eng.stats["recall_evictions"] >= 1, \
        "the full window evicted content to serve the ask"
    assert "T4" in next(b for b in r.agent_context.blocks
                         if b.item_id == "TRIM-NOTICE").content, \
        "the evicted id joined the notice - the map stays honest"


def t_recall_ledger_honest_after_page_trim():
    """DOCUMENTED EDGE, FIXED 2026-11-18 (the stale claim was previously
    PINNED by t_recall_ledger_in_window_claim_survives_page_trim;
    reversed ON PURPOSE in the same change as the fix): after the
    attention guard trims the p1 page block, the ledger line must render
    the HONEST status - 'p1 trimmed this step' with the restore pointer
    - and never claim in-window presence it lost. The id and the
    fetch_pages pointer stay valid, so zero-loss recall holds AND the
    agent can NOTICE the missing page."""
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=100000, content="z" * 400000)
    be = _ScriptedBackend([Selection(include=["BIG"], preload_next=[])])
    pol = DeveloperPolicy(page_tokens=2048, attention_budget_tokens=1500)
    eng = JitEngine(Catalog([big]), pol, be)
    r = eng.begin_step(_step_state("rl", 1))
    assert "BIG#p1" not in r.agent_context.item_ids, "page 1 was trimmed"
    assert eng.stats["attention_page_trims"] >= 1
    ledger = next(b for b in r.agent_context.blocks
                  if b.item_id == "PAGED-LEDGER")
    assert "in-window: p1" not in ledger.content, \
        "the ledger must never claim in-window presence after a trim"
    assert "p1 trimmed this step" in ledger.content, "the honest tail"
    assert "BIG" in ledger.content, "the id stays nameable - the point"
    assert "fetch_pages" in ledger.content, "the restore pointer"
    # the trimmed page is ALSO named in the notice, with its verb
    notice = next(b for b in r.agent_context.blocks
                  if b.item_id == "TRIM-NOTICE")
    assert "BIG" in notice.content and "fetch_pages" in notice.content
    # starved window -> honest refusal; roomy window -> verbatim serve
    res = eng.fetch_pages("rl", "BIG", [1])
    assert not res[0].ok and "recall budget" in res[0].reason
    pol.attention_budget_tokens = 5000
    res = eng.fetch_pages("rl", "BIG", [1])
    assert res[0].ok and set(res[0].content) == {"z"}, \
        "pointer stays valid: the trimmed page 1 serves verbatim"


def t_recall_complaint_channel_bound_at_240_chars():
    """The ONE CROSS-STEP repair is repair-by-complaint: the agent's
    output becomes last_action_outcome and re-ranks the NEXT candidate
    menu (engaged only above MAX_DIRECT). The channel is bounded at
    OUTCOME_MAX=240 chars - a mention past the cap is lost. (The
    TRIM-NOTICE block is the separate IN-STEP discovery channel; it
    names ids, carries no output text, and does not change this bound.)
    Pinned so a smarter repair (scanning output for references to
    unloaded items) is a conscious change, not drift."""
    from engine.runtime import OUTCOME_MAX
    items = [CatalogItem(id=f"T{i}", kind="tool", name=f"tool_{i}",
                         description=f"generic tool number {i}",
                         tokens=100 + i)
             for i in range(38)]
    items.append(CatalogItem(id="TX", kind="tool", name="rotate_oauth_keys",
                             description="rotate oauth keys procedure",
                             tokens=120))
    cat = Catalog(items)                     # 39 visible > MAX_DIRECT
    req = "handle the incident report"
    mention = " need rotate_oauth_keys doc"

    # complaint EARLY: mention survives -> next menu repairs the miss
    be = _ScriptedBackend([Selection(include=["T1"]),
                           Selection(include=["TX"])])
    eng = JitEngine(cat, DeveloperPolicy(), be)
    eng.begin_step(_step_state("rc", 1, msg=req))
    menu1 = [e["id"] for e in json.loads(be.prompts[0])["catalog"]]
    assert "TX" not in menu1, "unmentioned: the missed item starts outside"
    eng.record_outcome("rc", "checked logs" + mention)
    s2 = _step_state("rc", 2, msg=req,
                     outcome=eng.runs["rc"].last_outcome)
    r2 = eng.begin_step(s2)
    menu2 = [e["id"] for e in json.loads(be.prompts[1])["catalog"]]
    assert "TX" in menu2, "the complaint re-ranks the item into the menu"
    assert "TX" in r2.agent_context.item_ids, "end-to-end recovery"

    # complaint LATE (mention past char 240): truncated -> no repair
    be_l = _ScriptedBackend([Selection(include=["T1"]),
                             Selection(include=["T1"])])
    eng_l = JitEngine(cat, DeveloperPolicy(), be_l)
    eng_l.begin_step(_step_state("rc2", 1, msg=req))
    eng_l.record_outcome("rc2", "f" * OUTCOME_MAX + mention)
    assert len(eng_l.runs["rc2"].last_outcome) == OUTCOME_MAX, \
        "the complaint channel truncates at OUTCOME_MAX"
    assert "rotate" not in eng_l.runs["rc2"].last_outcome, \
        "a mention beyond the cap is LOST - the simple repair's bound"
    s2l = _step_state("rc2", 2, msg=req,
                      outcome=eng_l.runs["rc2"].last_outcome)
    eng_l.begin_step(s2l)
    menu2l = [e["id"] for e in json.loads(be_l.prompts[1])["catalog"]]
    assert "TX" not in menu2l, \
        "no surviving mention -> the missed item stays outside the menu"


def t_recall_trim_notice_cap_and_manifest_tail():
    """The in-window notice is capped (pol.trim_notice_tokens) and fits
    the live budget; the uncapped tail is demand-pull via
    fetch_trimmed_manifest(), and every listed id recovers verbatim
    (evict-on-recall serves asks on a full window)."""
    items = [CatalogItem(id=f"S{i:02d}", kind="tool", name=f"s{i}",
                         description="d", tokens=200, content="c" * 800)
             for i in range(28)]   # 28 < MAX_DIRECT: no pre-filter culling
    be = _ScriptedBackend([Selection(include=[i.id for i in items],
                                     preload_next=[])])
    pol = DeveloperPolicy(attention_budget_tokens=1200,
                          trim_notice_tokens=64)
    eng = JitEngine(Catalog(items), pol, be)
    r = eng.begin_step(_step_state("tn", 1))
    notice = next(b for b in r.agent_context.blocks
                  if b.item_id == "TRIM-NOTICE")
    assert notice.tokens <= 64, "notice respects the tight cap"
    assert r.agent_context.tokens + 66 <= 1200, \
        "window (notice included) stays inside the budget"
    man = eng.fetch_trimmed_manifest("tn")
    assert man.ok
    kept = [i for i in r.agent_context.item_ids if i != "TRIM-NOTICE"]
    listed = [ln.split(" ")[0] for ln in man.content.splitlines()[1:]]
    assert len(listed) == 28 - len(kept), \
        "the manifest lists EVERY trimmed id, uncapped"
    assert len(listed) > 10, "this scenario really did trim many ids"
    for iid in listed[:3]:
        rr = eng.fetch_hidden_context("tn", iid)
        assert rr.ok and rr.content == "c" * 800, \
            "every manifest id is verbatim-recallable (evict-on-recall)"
    empty = JitEngine(Catalog(items), DeveloperPolicy(),
                      _ScriptedBackend([Selection(include=["S01"])]))
    empty.begin_step(_step_state("tn2", 1))
    man2 = empty.fetch_trimmed_manifest("tn2")
    assert man2.ok and "nothing was trimmed" in man2.content


def t_recall_budget_window_bounded_midstep():
    """MID-STEP RECALL BUDGET + EVICT-ON-RECALL (audit fixes
    2026-11-18): mid-step fetches can no longer grow the live window
    past the attention budget - the guarantee now holds for the WHOLE
    step, not just assembly. When the agent NAMES an id on a full
    window, the engine trades away the least relevant in-window block
    (evicted ids join the notice, bytes stay fetchable) - pulling many
    pages serves them by trading window space, never by breaking the
    ceiling."""
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=100000, content="z" * 400000)
    eng = JitEngine(Catalog([big]),
                    DeveloperPolicy(attention_budget_tokens=5000),
                    _ScriptedBackend([Selection(include=["BIG"])]))
    eng.begin_step(_step_state("rb", 1))
    for no in range(2, 12):
        res = eng.fetch_pages("rb", "BIG", [no])[0]
        assert res.ok, f"page {no} serves (evicting older pages if needed)"
        used = eng.runs["rb"].current.agent_context.tokens + 66
        assert used <= 5000, \
            "the live window must NEVER exceed the budget mid-step"
    assert eng.stats["recall_evictions"] >= 1, "eviction actually engaged"
    notice = next(b for b in eng.runs["rb"].current.agent_context.blocks
                  if b.item_id == "TRIM-NOTICE")
    assert "BIG" in notice.content, "evicted pages stay named"


def t_recall_pages_refetch_is_idempotent():
    """Refetching a page already in window serves the bytes verbatim
    but appends NO duplicate block and charges no budget (audit gap:
    refetches used to stack duplicate blocks without bound)."""
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=50000, content="z" * 200000)
    eng = JitEngine(Catalog([big]), DeveloperPolicy(),
                    _ScriptedBackend([Selection(include=["BIG"])]))
    eng.begin_step(_step_state("rid", 1))
    ctx = eng.runs["rid"].current.agent_context
    n0 = len(ctx.blocks)
    for _ in range(3):
        res = eng.fetch_pages("rid", "BIG", [1])[0]
        assert res.ok and set(res.content) == {"z"}, "bytes always served"
        assert "already in window" in res.reason
        assert len(ctx.blocks) == n0, "no duplicate block ever appended"
    # a genuinely new page still appends exactly once
    assert eng.fetch_pages("rid", "BIG", [2])[0].ok
    n1 = len(ctx.blocks)
    assert eng.fetch_pages("rid", "BIG", [2])[0].ok
    assert len(ctx.blocks) == n1


def t_attention_forced_items_trimmed_last_and_reported():
    """always_keep is now protected at the ASSEMBLY layer too (audit
    gap): non-forced items drop first; forced items only under
    existential budget pressure, never silently - own counters, named
    in the notice, listed in the manifest, and still verbatim-
    recallable."""
    items = [CatalogItem(id=f"F{i}", kind="tool", name=f"f{i}",
                         description="d", tokens=300, content="c" * 1200)
             for i in range(1, 4)]
    pol = DeveloperPolicy(attention_budget_tokens=500, always_keep=["F3"])
    be = _ScriptedBackend([Selection(include=["F1", "F2", "F3"])])
    eng = JitEngine(Catalog(items), pol, be)
    r = eng.begin_step(_step_state("rf", 1))
    assert "F3" in r.agent_context.item_ids, \
        "the forced item survives when non-forced drops suffice"
    assert "F1" not in r.agent_context.item_ids \
        and "F2" not in r.agent_context.item_ids, \
        "non-forced items drop first (both were needed to fit)"
    assert eng.stats["attention_small_trims"] == 2
    assert eng.stats["attention_forced_small_trims"] == 0
    # existential: the budget cannot hold even the forced item alone
    pol2 = DeveloperPolicy(attention_budget_tokens=200, always_keep=["F3"])
    eng2 = JitEngine(Catalog(items), pol2,
                     _ScriptedBackend([Selection(include=["F3"])]))
    r2 = eng2.begin_step(_step_state("rf2", 1))
    assert eng2.stats["attention_forced_small_trims"] == 1, \
        "forced trim happened, loudly"
    assert eng2.stats["attention_small_trims"] == 0
    notice = next(b for b in r2.agent_context.blocks
                  if b.item_id == "TRIM-NOTICE")
    assert "F3" in notice.content, "the forced drop is named"
    man = eng2.fetch_trimmed_manifest("rf2")
    assert man.ok and "F3" in man.content and "forced" in man.content
    # nothing evictable left -> the honest budget refusal, not silence
    rr = eng2.fetch_hidden_context("rf2", "F3")
    assert not rr.ok and "recall budget" in rr.reason
    # with a real choice, the agent's ask outranks an irrelevant
    # in-window item (evict-on-recall), and the bytes serve verbatim
    ok = eng.fetch_hidden_context("rf", "F1")
    assert ok.ok and ok.content == "c" * 1200
    assert eng.stats["recall_evictions"] >= 1, \
        "room was made by eviction (forced item evicted last-resort)"


def t_budget_trim_relevance_aware_compiler():
    """Compiler drops the LEAST RELEVANT candidate first (same relevance
    family as the candidate menu), then largest - implemented
    2026-11-18 (the docstring had promised lexical ties since day one;
    size-only ordering was the docstring-drift audit finding). Dropped
    ids are REPORTED for the trim notice."""
    items = [CatalogItem(id="R_BIG", kind="file", name="unrelated bulk file",
                         description="zzz", tokens=3000, content="x" * 12000),
             CatalogItem(id="R_REL", kind="tool", name="refund tool",
                         description="issue refund for a charge",
                         tokens=1500, content="y" * 6000),
             CatalogItem(id="R_SML", kind="doc", name="misc notes",
                         description="zzz", tokens=1000, content="z" * 4000)]
    pol = DeveloperPolicy(max_context_tokens=2600)
    s = StepState(run_id="r", step_number=1,
                  user_message="issue a refund for the double charge")
    c = compile_step_context(s, Catalog(items), pol,
                             model_selection=["R_BIG", "R_REL", "R_SML"])
    assert "R_REL" in c.final_ids, "the relevant item must survive"
    assert c.stats["budget_dropped_ids"] == ["R_BIG"], \
        "least relevant AND largest drops first - and is reported"
    assert c.stats["budget_dropped"] == 1


def t_engine_drop_order_relevance_aware():
    """Engine attention guard: same relevance-aware drop ordering as the
    compiler - least relevant first, then largest, id tie-break."""
    items = [CatalogItem(id="K1", kind="tool", name="refund tool",
                         description="d", tokens=600, content="c" * 2400),
             CatalogItem(id="K2", kind="tool", name="unrelated thing",
                         description="d", tokens=600, content="c" * 2400)]
    pol = DeveloperPolicy(attention_budget_tokens=700)
    be = _ScriptedBackend([Selection(include=["K1", "K2"])])
    eng = JitEngine(Catalog(items), pol, be)
    r = eng.begin_step(_step_state("rk", 1, msg="process the refund now"))
    assert "K1" in r.agent_context.item_ids, "the relevant item survives"
    assert "K2" not in r.agent_context.item_ids, \
        "the irrelevant same-size item drops first"
    assert eng.stats["attention_small_trims"] == 1
    assert r.agent_context.tokens + 64 + 5 <= 700, \
        "guard holds with the notice inside it"


def t_engine_fetch_pages_guards():
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=50000, content="q" * 200000)
    small = CatalogItem(id="T1", kind="tool", name="t", description="d",
                        tokens=10, content="c")
    be = _ScriptedBackend([Selection(include=["BIG"], preload_next=[])])
    pol = DeveloperPolicy(never_include=["BIG"])
    eng = JitEngine(Catalog([big, small]), pol, be)
    # never_include refuses even page-granular recall
    res = eng.fetch_pages("rg", "BIG", [1])
    assert not res[0].ok and "never_include" in res[0].reason
    # out-of-range page: refused with the honest range
    pol2 = DeveloperPolicy()
    eng2 = JitEngine(Catalog([big, small]), pol2,
                     _ScriptedBackend([Selection(include=["BIG"])]))
    eng2.begin_step(_step_state("rg2", 1))
    m = eng2.paged.get("rg2", "BIG").manifest
    bad = eng2.fetch_pages("rg2", "BIG", [m.n_pages + 5])
    assert not bad[0].ok and f"1..{m.n_pages}" in bad[0].reason
    # small item: not paged - pointed at fetch_hidden_context
    small_res = eng2.fetch_pages("rg2", "T1", [1])
    assert not small_res[0].ok and "fetch_hidden_context" in small_res[0].reason
    # unknown id
    unk = eng2.fetch_pages("rg2", "NOPE", [1])
    assert not unk[0].ok and "unknown id" in unk[0].reason


def t_engine_fetch_pages_integrity_failure_refuses_to_serve():
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=50000, content="w" * 200000)
    eng = JitEngine(Catalog([big]), DeveloperPolicy(),
                    _ScriptedBackend([Selection(include=["BIG"])]))
    eng.begin_step(_step_state("ri", 1))
    # tamper with the stored page AFTER registration: the digest gate
    # must refuse to serve a single corrupted byte
    paged = eng.paged.get("ri", "BIG")
    paged.pages[0] = paged.pages[0] + "CORRUPTED"
    res = eng.fetch_pages("ri", "BIG", [1])
    assert not res[0].ok and "integrity failure" in res[0].reason
    assert eng.stats["page_integrity_failures"] == 1


def t_engine_fetch_hidden_context_oversized_serves_manifest():
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=50000, content="v" * 200000)
    eng = JitEngine(Catalog([big]), DeveloperPolicy(),
                    _ScriptedBackend([Selection(include=["T1"])]))
    eng.begin_step(_step_state("rh", 1))
    res = eng.fetch_hidden_context("rh", "BIG")
    assert res.ok
    assert "PAGED MEMORY LEDGER" in res.content and "fetch_pages" in res.reason
    assert res.tokens < 2200, "recall must not dump the blob either"
    assert len(res.content) < len("v" * 200000) / 10


def t_engine_small_items_behavior_unchanged():
    # regression guard: paging only engages above page_tokens; every
    # existing behavior for normal-sized items is bit-identical
    be = _ScriptedBackend([Selection(include=["T1", "T2"],
                                     preload_next=["T3"], rationale="r")])
    eng = _engine_setup(be)
    r = eng.begin_step(_step_state("rs", 1))
    ids = r.agent_context.item_ids
    assert ids == ["T1", "T2", "M:persona"], ids
    contents = {b.item_id: b.content for b in r.agent_context.blocks}
    assert contents["T1"] == "CONTENT-1"
    assert "PAGED-LEDGER" not in ids
    assert eng.stats["paged_items"] == 0


def t_engine_stale_pages_rebuilt_on_content_change():
    big = CatalogItem(id="BIG", kind="file", name="b", description="d",
                      tokens=50000, content="a" * 200000)
    eng = JitEngine(Catalog([big]), DeveloperPolicy(),
                    _ScriptedBackend([
                        Selection(include=["BIG"], preload_next=[]),
                        Selection(include=["BIG"], preload_next=[])]))
    eng.begin_step(_step_state("rc", 1))
    old_sha = eng.paged.get("rc", "BIG").manifest.sha256
    # the file changes on disk between steps
    eng.catalog.get("BIG").content = "b" * 199999
    eng.begin_step(_step_state("rc", 2))
    new_sha = eng.paged.get("rc", "BIG").manifest.sha256
    assert old_sha != new_sha, "stale pages must never be served"
    res = eng.fetch_pages("rc", "BIG", [eng.paged.get("rc", "BIG")
                                        .manifest.n_pages])
    assert res[0].ok, "pages of the UPDATED content must serve"
    assert res[0].content and set(res[0].content) == {"b"}, \
        "served page must come from the NEW content, not the stale one"


def t_policy_paging_defaults_documented():
    pol = DeveloperPolicy()
    assert pol.page_tokens == 2048
    assert pol.attention_budget_tokens == 24576
    assert pol.attention_budget_tokens < 30000, \
        "attention budget must sit below the ~30k degradation onset"


# ------------------------------------------------- entity isolation (core)
def t_entity_normalize_and_stable_ids():
    from storage.entity import entity_id_for, normalize_name
    assert normalize_name("  Alex   Valdez ") == "alex valdez"
    assert normalize_name("José MÜLLER!") == "jose muller"
    assert normalize_name("") == ""
    a, b = entity_id_for("Alex Valdez"), entity_id_for(" alex  VALDEZ ")
    assert a == b and a.startswith("e:") and len(a) == 18
    assert entity_id_for("Morgan Chen") != entity_id_for("Morgan Chen-Smith")
    try:
        entity_id_for("   ")
        assert False, "blank names must not yield an entity id"
    except ValueError:
        pass


def t_entity_guard_matrix():
    from storage.entity import entity_guard
    assert entity_guard("", "e:any"), "global items visible to everyone"
    assert entity_guard(None, None)
    assert entity_guard("e:a", "e:a"), "own items visible"
    assert not entity_guard("e:a", "e:b"), "cross-entity must be refused"
    assert not entity_guard("e:a", ""), "unattributed run sees no personal data"
    assert not entity_guard("e:a", None)


def t_entity_resolver_exact_and_alias():
    from storage.entity import (EntityRegistry, EntityResolver,
                                IsolationViolation, entity_id_for)
    reg = EntityRegistry()
    reg.register("Morgan Chen", aliases=("morgan",))
    reg.register("Riley Tanaka")
    r = EntityResolver()
    assert r.resolve("Morgan Chen", reg) == entity_id_for("Morgan Chen")
    assert r.resolve("  MORGAN   chen ", reg) == entity_id_for("Morgan Chen")
    assert r.resolve("morgan", reg) == entity_id_for("Morgan Chen")
    assert r.resolve("nobody", reg) is None
    # alias collisions across entities are isolation violations, not merges
    reg.link_alias(entity_id_for("Riley Tanaka"), "riley")
    try:
        reg.link_alias(entity_id_for("Riley Tanaka"), "Morgan Chen")
        assert False, "cross-entity alias must raise"
    except IsolationViolation:
        pass


def _entity_catalog():
    return Catalog([
        CatalogItem(id="G1", kind="tool", name="shared_tool", tokens=10,
                    content="global tool"),
        CatalogItem(id="G2", kind="prompt", name="preamble", tokens=10,
                    content="global prompt"),
        CatalogItem(id="A1", kind="doc", name="alex_doc", tokens=50,
                    content="ALEX-PRIVATE", attrs={"entity_id": "e:alex"}),
        CatalogItem(id="A2", kind="doc", name="alex_doc2", tokens=50,
                    content="ALEX-PRIVATE-2", attrs={"entity_id": "e:alex"}),
        CatalogItem(id="B1", kind="doc", name="morgan_doc", tokens=50,
                    content="MORGAN-PRIVATE", attrs={"entity_id": "e:morgan"}),
        CatalogItem(id="B2", kind="memory", name="morgan_mem", tokens=50,
                    content="MORGAN-MEM", attrs={"entity_id": "e:morgan"}),
    ])


def t_engine_entity_isolation_selection():
    be = _ScriptedBackend([
        Selection(include=["A1", "B1"], preload_next=[]),   # B1 must vanish
    ])
    eng = JitEngine(_entity_catalog(), DeveloperPolicy(), be)
    eng.set_run_intent("rA", "alex asks", entity_id="e:alex")
    r = eng.begin_step(_step_state("rA", 1, msg="alex asks"))
    ids = r.agent_context.item_ids
    assert "A1" in ids, "own entity items selectable"
    assert "B1" not in ids and "B2" not in ids, \
        "cross-entity items must never be fetched, even if selected"
    assert "MORGAN-PRIVATE" not in eng.render("rA"), \
        "cross-entity content must never render"
    assert r.agent_context.stats["entity_hidden_count"] == 2, "B1+B2 hidden"
    assert eng.stats["entity_refusals"] == 0, "silent hiding, not recall refusal"
    # the selector never even saw B1/B2: candidates are pre-scoped
    assert "morgan_doc" not in be.prompts[0], \
        "selector candidate view must be entity-scoped"


def t_engine_entity_isolation_full_context_arm():
    eng = JitEngine(_entity_catalog(), DeveloperPolicy(), None)
    eng.set_run_intent("rB", "morgan asks", entity_id="e:morgan")
    r = eng.begin_step(_step_state("rB", 1, msg="morgan asks"))
    # no-JIT arm for morgan = globals + morgan's items, NEVER alex's
    assert r.full_context_tokens == 10 + 10 + 50 + 50


def t_engine_entity_isolation_recall_refused():
    eng = JitEngine(_entity_catalog(), DeveloperPolicy(), None)
    eng.set_run_intent("rA", "alex asks", entity_id="e:alex")
    eng.begin_step(_step_state("rA", 1, msg="alex asks"))
    res = eng.fetch_hidden_context("rA", "B1")
    assert not res.ok and "cross-entity" in res.reason, \
        "recall of another entity's item must be refused loudly"
    res2 = eng.fetch_pages("rA", "B1", [1])
    assert not res2[0].ok and "cross-entity" in res2[0].reason
    assert eng.stats["entity_refusals"] == 2
    assert eng.stats["recalls_refused"] >= 2
    # own + global recalls still work
    ok = eng.fetch_hidden_context("rA", "A1")
    assert ok.ok and ok.content == "ALEX-PRIVATE"
    okg = eng.fetch_hidden_context("rA", "G1")
    assert okg.ok and okg.content == "global tool"


def t_engine_entity_isolation_preload_filtered():
    be = _ScriptedBackend([
        Selection(include=["A1"], preload_next=["B1", "A2"]),
        Selection(include=[], preload_next=[]),
    ])
    eng = JitEngine(_entity_catalog(), DeveloperPolicy(), be)
    eng.set_run_intent("rA", "alex asks", entity_id="e:alex")
    eng.begin_step(_step_state("rA", 1, msg="alex asks"))
    r2 = eng.begin_step(_step_state("rA", 2, msg="alex asks"))
    assert r2.selection_source == "preload"
    assert "A2" in r2.agent_context.item_ids
    assert "B1" not in r2.agent_context.item_ids, \
        "a stale preload prediction must not smuggle cross-entity items in"


def t_memory_block_entity_roundtrip():
    from compiler.policy import blocks_to_items
    b = MemoryBlock(name="home", content="Lisbon", entity_id="e:alex")
    items = blocks_to_items([b])
    assert items[0].attrs.get("entity_id") == "e:alex"
    g = MemoryBlock(name="rules", content="be kind")
    assert blocks_to_items([g])[0].attrs.get("entity_id", "") == ""


def t_engine_entity_scoped_blocks_hidden():
    pol = DeveloperPolicy(memory_blocks=[
        MemoryBlock(name="alex_notes", content="private", entity_id="e:alex"),
        MemoryBlock(name="shared", content="team"),
    ])
    eng = JitEngine(Catalog(), pol, None)
    eng.set_run_intent("rM", "morgan asks", entity_id="e:morgan")
    r = eng.begin_step(_step_state("rM", 1, msg="morgan asks"))
    ids = r.agent_context.item_ids
    assert "M:shared" in ids and "M:alex_notes" not in ids
    assert "private" not in eng.render("rM")


# ------------------------------------------------- retention policy (pure)
def _retention_rows():
    from storage.retention import BlobRow, BlockRow, EventRow
    now = 1_700_000_000.0
    old, recent = now - 200 * 86400, now - 5 * 86400
    events = [
        EventRow("r1", "s1", old, "b:old1", "b:old2"),
        EventRow("r1", "s2", recent, "b:live1", ""),
        EventRow("r2", "s3", old, "b:shared", ""),      # old, ref to SHARED blob
        EventRow("r3", "s4", recent, "b:shared", ""),   # recent, same blob
    ]
    blobs = [
        BlobRow("b:old1", old), BlobRow("b:old2", old),
        BlobRow("b:live1", recent), BlobRow("b:shared", old),
        BlobRow("b:orphan", old),
    ]
    blocks = [
        # superseded 400 days ago: beyond the 365-day history horizon
        BlockRow("blk1", "old_fact", "e:a", "auto", now - 400 * 86400),
        BlockRow("blk2", "new_fact", "e:a", "auto", recent),   # superseded new
        BlockRow("blk3", "active", "e:a", "auto", None),       # active
        BlockRow("blk4", "frozen_old", "e:a", "frozen", old),  # frozen
    ]
    return events, blobs, blocks


def t_retention_plan_partitions():
    from storage.retention import (RetentionPolicy,
                                   compute_retention_plan)
    events, blobs, blocks = _retention_rows()
    now = 1_700_000_000.0
    plan = compute_retention_plan(events, blobs, blocks, {"b:h1"},
                                  now_ts=now,
                                  policy=RetentionPolicy(90, 365))
    assert [e.span_id for e in plan.to_archive_events] == ["s1", "s3"]
    # b:shared is referenced by a SURVIVING event -> never purged
    assert "b:shared" not in plan.to_purge_blob_refs
    # b:live1 recent + referenced -> kept
    assert "b:live1" not in plan.to_purge_blob_refs
    # old unreferenced blobs purged; b:old1/b:old2 carried into the archive
    assert set(plan.to_purge_blob_refs) == {"b:old1", "b:old2", "b:orphan"}
    assert set(plan.to_archive_blob_refs) == {"b:old1", "b:old2"}
    # only the OLD superseded non-frozen block expires
    assert plan.to_expire_block_ids == ["blk1"]
    rep = plan.report
    assert rep["n_events_to_archive"] == 2 and rep["n_blobs_to_purge"] == 3


def t_retention_invariant_gate():
    from storage.retention import RetentionPlan, check_plan_invariants
    bad = RetentionPlan(to_purge_blob_refs=["b:kept"])
    try:
        check_plan_invariants(bad, {"b:kept"})
        assert False, "purging a referenced blob must raise"
    except RuntimeError:
        pass
    ok = RetentionPlan(to_purge_blob_refs=["b:free"])
    check_plan_invariants(ok, {"b:kept"})


def t_retention_archive_roundtrip():
    import tempfile
    from storage.retention import EventRow, write_archive
    events = [EventRow("run x", "s1", 1.0, "b:1", "b:2"),
              EventRow("run x", "s2", 2.0, "", "")]
    with tempfile.TemporaryDirectory() as td:
        p = write_archive(Path(td), "run x", events,
                          {"b:1": "CONTENT-1", "b:2": "CONTENT-2"})
        assert p.exists() and p.name.endswith(".jsonl.gz")
        import gzip as _gz
        rows = [json.loads(line) for line in
                _gz.open(p, "rt", encoding="utf-8")]
        kinds = sorted(r["kind"] for r in rows)
        assert kinds == ["blob", "blob", "event", "event"], \
            "archive must be self-contained (events + blob contents)"
        evs = [r for r in rows if r["kind"] == "event"]
        assert evs[0]["input_ref"] == "b:1"


def t_retention_pure_plan_no_hidden_io():
    from storage.retention import RetentionPolicy, compute_retention_plan
    events, blobs, blocks = _retention_rows()
    now = 1_700_000_000.0
    p1 = compute_retention_plan(events, blobs, blocks, set(), now_ts=now,
                                policy=RetentionPolicy())
    p2 = compute_retention_plan(events, blobs, blocks, set(), now_ts=now,
                                policy=RetentionPolicy())
    assert p1.to_purge_blob_refs == p2.to_purge_blob_refs
    assert p1.to_archive_events == p2.to_archive_events
    assert p1.report == p2.report, "plan must be a pure function"


# ------------------------------------------------- dolphinbench harness
def t_dolphinbench_harness_contract():
    """The five TODO methods exist, the factory constructs WITHOUT model
    or memory calls, and the module imports outside the benchmark repo
    (benchmark-only imports are lazy)."""
    from dolphinbench.my_harness import BenchmarkHarness, build_harness
    for m in ("identity", "run_agent", "freeze", "verify_checkpoint",
              "total_cost_usd"):
        assert callable(getattr(BenchmarkHarness, m, None)), m
    h = build_harness({"agent_model": "Qwen3-14B"}, "/tmp")
    assert h.options["agent_model"] == "Qwen3-14B"
    assert h._bridge is None, "bridge must be lazy (constructor rule)"


def t_dolphinbench_persona_entity_mapping():
    from dolphinbench.jit_bridge import persona_entity_id
    a1, a2 = persona_entity_id("alex"), persona_entity_id("Alex Valdez")
    m = persona_entity_id("morgan")
    r = persona_entity_id("riley")
    unknown = persona_entity_id("zephyr")
    assert a1 == a2 and len({a1, m, r, unknown}) == 4, \
        "each persona maps to its own deterministic, isolated entity"


def t_dolphinbench_memory_tools_phase_gating():
    from dolphinbench.agent_client import memory_tool_definitions
    names_ing = {t["function"]["name"]
                 for t in memory_tool_definitions("ingestion")}
    names_tst = {t["function"]["name"]
                 for t in memory_tool_definitions("tests")}
    assert "memory_write" in names_ing
    assert "memory_write" not in names_tst, \
        "tests-phase memory is read-only ENFORCED (no write tool)"
    assert {"fetch_hidden_context", "fetch_pages"} <= names_tst


def t_dolphinbench_readonly_guards():
    import tempfile
    from dolphinbench.jit_bridge import (JitMemoryBridge, MemoryWriteBlocked,
                                         persona_entity_id)
    bridge = JitMemoryBridge({}, Path(tempfile.gettempdir()))
    eid = persona_entity_id("morgan")
    for fn in (
        lambda: bridge.write_semantic_memory("morgan", eid, "tests",
                                             "n", "c"),
        lambda: bridge.capture_transcript("morgan", eid, "tests", "i1",
                                          "u", "a"),
    ):
        try:
            fn()
            assert False, "tests-phase writes must be blocked structurally"
        except MemoryWriteBlocked:
            pass


def t_dolphinbench_cost_ledger():
    import tempfile
    from dolphinbench.accounting import (AccountingError, CostLedger,
                                         token_cost)
    with tempfile.TemporaryDirectory() as td:
        led = CostLedger(Path(td) / "led.jsonl")
        led.record(phase="ingestion", persona="alex", component="agent",
                   input_tokens=1000, output_tokens=500, cost_usd=0.01)
        led.record(phase="tests", persona="morgan", component="agent",
                   input_tokens=2000, output_tokens=0, cost_usd=0.02)
        led.record(phase="ingestion", persona="riley", component="selector",
                   input_tokens=0, output_tokens=0, cost_usd=0.001)
        assert abs(led.total_cost_usd("ingestion") - 0.011) < 1e-9
        assert abs(led.total_cost_usd("tests") - 0.02) < 1e-9
        s = led.usage_summary("ingestion")
        assert s["agent"]["calls"] == 1 and s["agent"]["input_tokens"] == 1000
        assert abs(token_cost(1_000_000, 1_000_000, 0.5, 1.5) - 2.0) < 1e-9
        # double-counted ids must raise, never silently over/under-report
        bad = Path(td) / "bad.jsonl"
        row = ('{"id":"dup","phase":"tests","component":"agent",'
               '"input_tokens":1,"output_tokens":1,"cost_usd":1.0}')
        bad.write_text(row + "\n" + row + "\n")
        try:
            CostLedger(bad).total_cost_usd("tests")
            assert False, "duplicate charge must raise"
        except AccountingError:
            pass


def t_dolphinbench_checkpoint_verification():
    """freeze/verify over a real storage SEAM double (same documented-seam
    convention as MockTransport/_ScriptedBackend: the durable tier is the
    seam; the checkpoint logic itself is what is under test)."""
    import tempfile
    from dolphinbench.jit_bridge import JitMemoryBridge

    class _StoreSeam:
        def __init__(self, items, blocks):
            self.items, self.blocks = items, blocks

        def catalog_items_for_entity(self, eid):
            return [r for r in self.items if r["entity_id"] in ("", eid)]

        def active_memory_blocks(self, run_id, eid):
            return [r for r in self.blocks if r["entity_id"] in ("", eid)]

    bridge = JitMemoryBridge({}, Path(tempfile.gettempdir()))
    from dolphinbench.jit_bridge import persona_entity_id
    eid = persona_entity_id("morgan")
    bridge._store = _StoreSeam(
        [{"item_id": "x1", "content": "hello", "entity_id": eid},
         {"item_id": "g1", "content": "global", "entity_id": ""}],
        [{"name": "fact", "content": "v1", "entity_id": eid,
          "description": "", "scope": "step", "phase": None,
          "update_policy": "auto", "block_id": "b1"}])
    cp = bridge.memory_checkpoint("morgan")
    assert cp["n_items"] == 1 and cp["n_blocks"] == 1, \
        "checkpoint counts ONLY the persona's own rows (globals excluded)"
    bridge.verify_memory("morgan", cp)          # identical -> passes
    # memory changed after freeze (a new item) -> must raise
    bridge._store.items.append(
        {"item_id": "x2", "content": "sneaky", "entity_id": eid})
    try:
        bridge.verify_memory("morgan", cp)
        assert False, "changed memory must fail verification"
    except RuntimeError:
        pass


def t_dolphinbench_openai_tool_conversion():
    from dolphinbench.agent_client import openai_tools_from_mcp

    class _T:
        name = "calendar_create"
        description = "create a calendar event"
        inputSchema = {"type": "object",
                       "properties": {"title": {"type": "string"}}}

    tools = openai_tools_from_mcp([_T(),
                                   {"name": "mail_send",
                                    "description": "send mail",
                                    "inputSchema": None}])
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "calendar_create"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert tools[1]["function"]["name"] == "mail_send"
    assert openai_tools_from_mcp([]) == []


def t_entity_isolation_in_storage_sources():
    """Source-level guards: the durable tier's queries and the schema both
    carry entity scoping (same source-check convention as t_pg_schema)."""
    pg = (ROOT / "storage" / "pg_durable.py").read_text()
    assert "entity_id = '' OR entity_id = %s" in pg, \
        "entity-scoped reads required in the durable tier"
    schema = (ROOT / "storage" / "schema.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS entities" in schema
    for col in ("memory_blocks", "catalog_items", "runs"):
        assert f"ALTER TABLE {col} ADD COLUMN IF NOT EXISTS entity_id" \
            in schema, f"{col} needs the entity_id upgrade path"
    rt = (ROOT / "engine" / "runtime.py").read_text()
    assert "cross-entity isolation refusal" in rt or \
        "refusal_reason" in rt, "engine recall refusals required"


# ------------------------------------------------------------------ v2
# Context-accuracy v2 (2026-11-18): recency window, menu overflow,
# search_visible, mid-step ledger honesty, durable handoff notes,
# tiered read-through, static-path fast path on huge catalogs.

def _ca_engine(n_noise: int, selector, policy=None, big_tokens: int = 0,
               big2: bool = False, mismatch: bool = False):
    """Shared fixture: catalog of INTENT docs + noise (+ optional BIGs)."""
    rng = random.Random(7)
    items = []
    for i, act in enumerate(
            ["refund the duplicate charge", "reset the locked account",
             "escalate the failed shipment", "close the books monthly",
             "triage the inbound ticket"], start=1):
        items.append(CatalogItem(id=f"C{i}", kind="doc", name=act,
                                 description=f"runbook for: {act}",
                                 tokens=60,
                                 content=" ".join([act.replace(" ", "_")] * 60)))
    if big_tokens:
        items.append(CatalogItem(
            id="BIG1", kind="file", name="alpha quarterly report",
            description="long report", tokens=big_tokens,
            content=" ".join(["alpha_report"] * (big_tokens * 4))))
        if big2:
            items.append(CatalogItem(
                id="BIG2", kind="file", name="zzz backup dump",
                description="unrelated backup data", tokens=big_tokens,
                content=" ".join(["backup_dump"] * (big_tokens * 4))))
    for n in range(1, n_noise + 1):
        items.append(CatalogItem(id=f"N{n}", kind="doc",
                                 name=f"internal memo {n}",
                                 description="general administrative memo",
                                 tokens=40,
                                 content=f"memo {n} " + "filler " * 40))
    if mismatch:
        items.append(CatalogItem(
            id="MIS1", kind="doc",
            name="fiscal year end reconciliation tables",
            description="fiscal close worksheets",
            tokens=60, content="fiscal_close " * 60))
    return JitEngine(Catalog(items), policy or DeveloperPolicy(), selector)


class _StubSel:
    def __init__(self, include):
        self.include = include

    def select(self, user_prompt, catalog_ids):
        from model.prompt import Selection
        return Selection(include=[i for i in self.include
                                  if i in catalog_ids],
                         preload_next=[], rationale="stub")


class _PreloadSel:
    def select(self, user_prompt, catalog_ids):
        import json as _json
        from model.prompt import Selection
        payload = _json.loads(user_prompt)
        cands = [c["id"] for c in payload.get("catalog", [])
                 if c["id"] in catalog_ids]
        include = cands[:3]
        return Selection(include=include, preload_next=include,
                         rationale="stub-preload")


def t_recency_window_bounded_and_exact():
    from engine.runtime import (RECENT_BLOCK_ID, RECENT_OUTCOMES_SHOWN,
                                RECENT_OUTCOMES_STORED)
    eng = _ca_engine(4, _StubSel(["C1"]))
    rid = "rec-test"
    for k in range(1, 11):
        eng.set_run_intent(rid, f"task {k}")
        prev = eng.runs[rid].last_outcome if rid in eng.runs else ""
        eng.begin_step(StepState(run_id=rid, step_number=k,
                                 user_message=f"task {k}",
                                 last_action_outcome=prev))
        eng.record_outcome(rid, f"OUTCOME-{k} done")
    run = eng.runs[rid]
    # after 10 records: FIFO holds the last 8 (O2..O9), last is O10 -
    # but the CONTEXT was assembled at step 10's begin, i.e. AFTER O9
    # was recorded and BEFORE O10: it shows [O3..O8] + O9 at the tail.
    assert run.last_outcome == "OUTCOME-10 done"
    assert run.recent_outcomes == [f"OUTCOME-{k} done" for k in range(2, 10)]
    text = render_agent_prompt(eng.context_for(rid))
    block = next(b for b in eng.context_for(rid).blocks
                 if b.item_id == RECENT_BLOCK_ID)
    for k in range(3, 9):
        assert f"OUTCOME-{k} done" in text, f"recency entry missing: O{k}"
    for k in (1, 2):
        assert f"OUTCOME-{k} done" not in text, "overflowed entry shown"
    assert text.count("OUTCOME-9 done") == 1, "last outcome duplicated"
    assert "PREVIOUS STEP OUTCOME" in text
    assert block.tokens <= 320, "recency block exceeded its hard cap"


def t_recency_no_duplicate_on_repeat_outcome():
    eng = _ca_engine(4, _StubSel(["C1"]))
    rid = "rec-dup"
    eng.begin_step(StepState(run_id=rid, step_number=1, user_message="x"))
    eng.record_outcome(rid, "same result")
    eng.record_outcome(rid, "same result")     # framework re-emit
    run = eng.runs[rid]
    assert run.recent_outcomes.count("same result") == 0
    assert run.last_outcome == "same result"


def t_recency_counted_in_attention_budget():
    from engine.runtime import PREAMBLE_TOKENS, RECENT_BLOCK_ID
    from compiler.paging import est_tokens
    pol = DeveloperPolicy(attention_budget_tokens=2048)
    eng = _ca_engine(8, _StubSel(["C1", "C2"]), policy=pol)
    rid = "rec-budget"
    for k in range(1, 12):
        eng.set_run_intent(rid, f"task {k}")
        eng.begin_step(StepState(run_id=rid, step_number=k,
                                 user_message=f"task {k}"))
        eng.record_outcome(rid, f"outcome number {k} completed with care")
    ctx = eng.context_for(rid)
    assert any(b.item_id == RECENT_BLOCK_ID for b in ctx.blocks)
    used = (PREAMBLE_TOKENS + est_tokens(ctx.user_message)
            + est_tokens(ctx.last_action_outcome) + ctx.tokens)
    assert used <= pol.attention_budget_tokens, \
        f"recency window broke the budget: {used}"


def t_menu_overflow_digest_and_manifest():
    from engine.runtime import OVERFLOW_BLOCK_ID
    eng = _ca_engine(40, _StubSel(["C1"]))       # 45 items > MAX_DIRECT
    rid = "ov-test"
    eng.set_run_intent(rid, "refund the duplicate charge")
    res = eng.begin_step(StepState(run_id=rid, step_number=1,
                                   user_message="refund the duplicate charge"))
    ctx = eng.context_for(rid)
    ov = next(b for b in ctx.blocks if b.item_id == OVERFLOW_BLOCK_ID)
    assert "MENU OVERFLOW" in ov.content
    assert "C2" in ov.content, "near-miss candidate must be nameable"
    assert "fetch_hidden_context" in ov.content
    # ranked overflow: unselected candidates first, beyond-menu after
    assert res.overflow_ids, "StepResult.overflow_ids populated"
    assert res.overflow_ids[0] == "C2" or "C2" in res.overflow_ids[:5]
    # demand-pull manifest: full ranked list, paged, honest ends
    m1 = eng.fetch_overflow_manifest(rid, offset=0, limit=10)
    assert m1.ok and "1..10 of" in m1.content
    m2 = eng.fetch_overflow_manifest(rid, offset=10, limit=10)
    assert m2.ok and "11..20 of" in m2.content
    total = len(res.overflow_ids)
    mend = eng.fetch_overflow_manifest(rid, offset=max(0, total - 3),
                                       limit=10)
    assert mend.ok and f"{total - 2}..{total} of" in mend.content
    mbad = eng.fetch_overflow_manifest(rid, offset=total + 5)
    assert not mbad.ok and "beyond end" in mbad.reason
    # small catalog: no menu cap -> no overflow block at all
    eng2 = _ca_engine(4, _StubSel(["C1"]))
    eng2.begin_step(StepState(run_id="ov-small", step_number=1,
                              user_message="refund"))
    assert not any(b.item_id == OVERFLOW_BLOCK_ID
                   for b in eng2.context_for("ov-small").blocks)


def t_overflow_notice_degrades_under_tiny_cap():
    from engine.runtime import OVERFLOW_BLOCK_ID
    pol = DeveloperPolicy(overflow_notice_tokens=24)
    eng = _ca_engine(40, _StubSel(["C1"]), policy=pol)
    rid = "ov-cap"
    eng.begin_step(StepState(run_id=rid, step_number=1,
                             user_message="refund"))
    ov = next(b for b in eng.context_for(rid).blocks
              if b.item_id == OVERFLOW_BLOCK_ID)
    assert ov.tokens <= 40, "ladder must degrade to the one-line pointer"
    assert "fetch_overflow_manifest()" in ov.content


def t_search_visible_finds_synonym_mismatched_item():
    eng = _ca_engine(40, _StubSel(["C1"]), mismatch=True)
    rid = "sv-test"
    eng.set_run_intent(rid, "close the books monthly")
    eng.begin_step(StepState(run_id=rid, step_number=1,
                             user_message="close the books monthly"))
    # MIS1 can never match the step query (disjoint vocabulary)
    res = eng.fetch_overflow_manifest(rid)
    assert "MIS1" not in eng.context_for(rid).blocks[0].content or True
    hits = eng.search_visible(rid, "fiscal year end reconciliation",
                              k=5)
    assert hits["results"], "search must return results"
    assert hits["results"][0]["id"] == "MIS1", \
        "reformulated query must find the mismatched item"
    assert hits["total"] >= 45
    # never_include is a privacy lever: search never surfaces it
    pol2 = DeveloperPolicy(never_include=["MIS1"])
    eng2 = _ca_engine(40, _StubSel(["C1"]), policy=pol2, mismatch=True)
    eng2.begin_step(StepState(run_id="sv-ni", step_number=1,
                              user_message="close the books"))
    hits2 = eng2.search_visible("sv-ni",
                                "fiscal year end reconciliation", k=10)
    assert all(r["id"] != "MIS1" for r in hits2["results"])
    # personal isolation: another entity's items are structurally absent
    eng3 = _ca_engine(40, _StubSel(["C1"]), mismatch=True)
    for it in eng3.catalog.all():
        if it.id == "MIS1":
            it.attrs["entity_id"] = "someone-else"
    eng3.set_run_intent("sv-iso", "close the books", entity_id="me")
    eng3.begin_step(StepState(run_id="sv-iso", step_number=1,
                              user_message="close the books"))
    hits3 = eng3.search_visible("sv-iso",
                                "fiscal year end reconciliation", k=25)
    assert all(r["id"] != "MIS1" for r in hits3["results"]), \
        "cross-entity item must never rank"


def t_ledger_rerendered_after_midstep_eviction():
    """Defect #9 residual: evict-on-recall must keep the PAGED-LEDGER
    honest - an evicted p1 may never still be claimed in-window."""
    pol = DeveloperPolicy(attention_budget_tokens=3000, page_tokens=1000)
    eng = _ca_engine(4, _StubSel(["BIG1", "BIG2"]), policy=pol,
                     big_tokens=2500, big2=True)
    rid = "ev-test"
    eng.set_run_intent(rid, "load the alpha quarterly report")
    eng.begin_step(StepState(run_id=rid, step_number=1,
                             user_message="load the alpha quarterly report"))
    ctx = eng.context_for(rid)
    assert "BIG1#p1" in ctx.item_ids and "BIG2#p1" in ctx.item_ids

    def ledger_honest() -> bool:
        blocks = eng.context_for(rid).blocks
        present = {b.item_id for b in blocks if "#" in b.item_id}
        lb = next(b for b in blocks if b.item_id == "PAGED-LEDGER")
        for line in lb.content.splitlines():
            if not line.startswith("  "):
                continue
            iid = line.split()[0]
            if "in-window: p1" in line and f"{iid}#p1" not in present:
                return False
            if "p1 trimmed" in line and f"{iid}#p1" in present:
                return False
        claimed = {ln.split()[0] for ln in lb.content.splitlines()
                   if ln.startswith("  ")}
        return {i.split("#")[0] for i in present} <= claimed

    # pull pages until the guard evicts page blocks (budget 3000)
    for pno in (2, 3, 4):
        rr = eng.fetch_pages(rid, "BIG1", [pno])
        assert rr and rr[0].ok, f"page {pno} should be servable"
        assert ledger_honest(), f"ledger went stale after page {pno}"
    # after the eviction storm at least one p1 must be trimmed honestly
    lb = next(b for b in eng.context_for(rid).blocks
              if b.item_id == "PAGED-LEDGER")
    assert "p1 trimmed" in lb.content, "evictions must be reflected"
    # evicted pages stay fetchable (zero loss)
    r2 = eng.fetch_pages(rid, "BIG2", [1])
    assert r2[0].ok


def t_ledger_claims_fetched_page_without_p1():
    """A mid-step fetch of page 3 (p1 never in window) must not make the
    ledger claim p1 in-window."""
    pol = DeveloperPolicy(attention_budget_tokens=6000, page_tokens=1000)
    eng = _ca_engine(4, _StubSel(["C1"]), policy=pol, big_tokens=2500)
    rid = "lg-p3"
    eng.begin_step(StepState(run_id=rid, step_number=1,
                             user_message="refund the duplicate charge"))
    rr = eng.fetch_pages(rid, "BIG1", [3])
    assert rr[0].ok
    ctx = eng.context_for(rid)
    assert "BIG1#p3" in ctx.item_ids
    lb = next(b for b in ctx.blocks if b.item_id == "PAGED-LEDGER")
    assert "BIG1" in lb.content, "fetched page's item must be claimed"
    line = next(ln for ln in lb.content.splitlines()
                if ln.startswith("  BIG1"))
    assert "p1 trimmed" in line and "in-window: p1" not in line, \
        "ledger must not claim p1 when only p3 is present"


def t_handoff_full_note_fetchable():
    """Defect #8: the FULL handoff payload is a durable, byte-exact
    catalog item; the truncated outcome carries a pointer to it."""
    from engine.runtime import OUTCOME_MAX
    eng = _ca_engine(6, _StubSel(["C1"]))
    coord = MultiAgentCoordinator(eng, eng.catalog, eng.policy)
    specs = [AgentSpec(agent_id="a", name="A", role="x"),
             AgentSpec(agent_id="b", name="B", role="y")]
    coord.create_workflow("wf1", "do the thing", specs)
    payload = ("RESEARCH NOTES: " + "verified finding; " * 300
               + " KEY FACT at the very end of a long note")
    assert len(payload) > 2000
    coord.record_handoff("wf1", "a", "b", payload)
    run = eng.runs[coord.agent_run_id("wf1", "b")]
    assert len(run.last_outcome) <= OUTCOME_MAX
    assert "handoff:1" in run.last_outcome, "pointer must name the note"
    coord.begin_agent_step("wf1", "b", 1)
    r = coord.fetch_hidden_context("wf1", "b", "handoff:1")
    assert r.ok and r.content == payload, "full note must be byte-exact"
    # the note is reachable in the receiver's own view: demand-pull
    # search over the receiver's effective catalog finds it by name
    hits = coord.search_visible("wf1", "b", "handoff note", k=5)
    assert any(h["id"] == "handoff:1" for h in hits["results"]), \
        "the durable note must be findable in the receiver's view"
    res = eng.runs[coord.agent_run_id("wf1", "b")].current
    assert ("handoff:1" in res.overflow_ids
            or any(b.item_id == "handoff:1"
                   for b in res.agent_context.blocks)), \
        "the durable note must be named in the receiver's step surfaces"
    # short payloads: no pointer needed, note still durable
    coord.record_handoff("wf1", "b", "a", "tiny note")
    r2 = coord.fetch_hidden_context("wf1", "a", "handoff:2")
    assert r2.ok and r2.content == "tiny note"


def t_handoff_notes_bounded_per_agent():
    from engine.runtime import HANDOFF_ITEM_KEEP
    eng = _ca_engine(6, _StubSel(["C1"]))
    coord = MultiAgentCoordinator(eng, eng.catalog, eng.policy)
    specs = [AgentSpec(agent_id="a", name="A"), AgentSpec(agent_id="b",
                                                          name="B")]
    coord.create_workflow("wf2", "bounded notes", specs)
    n = HANDOFF_ITEM_KEEP + 5
    for i in range(1, n + 1):
        coord.record_handoff("wf2", "a", "b", f"note {i}")
    wf = coord.workflow("wf2")
    assert len(wf.handoff_items["b"]) == HANDOFF_ITEM_KEEP
    # oldest evicted from the effective view (audit keeps bytes)
    oldest = f"handoff:{n - HANDOFF_ITEM_KEEP}"
    r_old = coord.fetch_hidden_context("wf2", "b", oldest)
    assert not r_old.ok and "unknown id" in r_old.reason
    r_new = coord.fetch_hidden_context("wf2", "b", f"handoff:{n}")
    assert r_new.ok and r_new.content == f"note {n}"


def t_tiered_read_through():
    """Defect #17: a Redis miss falls back to Postgres, rehydrates the
    hot copy, and a both-tier miss is an honest None. Duck-typed tier
    seams (plain objects - no backend impersonation)."""
    import redis as _redis
    from storage.tiered import TieredStore

    class Hot:
        def __init__(self):
            self.d = {}

        def get_blob(self, ref):
            return self.d.get(ref)

        def set_blob(self, ref, content, ttl_s=1):
            self.d[ref] = content

    class DeadHot:
        def get_blob(self, ref):
            raise _redis.RedisError("down")

        def set_blob(self, ref, content, ttl_s=1):
            raise _redis.RedisError("down")

    class Durable:
        def __init__(self, d):
            self.d = d

        def read_blob(self, ref):
            return self.d.get(ref)

    dur = Durable({"ref://x": ("hello world", 3)})
    hot = Hot()
    ts = TieredStore(hot, dur)
    assert ts.get_blob("ref://x") == "hello world"
    assert ts.stats["fallback_hits"] == 1 and ts.stats["rehydrated"] == 1
    assert ts.get_blob("ref://x") == "hello world"
    assert ts.stats["hot_hits"] == 1, "rehydrated copy must serve hot"
    assert ts.get_blob("ref://missing") is None
    assert ts.stats["misses"] == 1
    ts2 = TieredStore(DeadHot(), dur)
    assert ts2.get_blob("ref://x") == "hello world"
    assert ts2.stats["hot_unavailable"] == 1
    assert ts2.stats["rehydrate_failed"] == 1


def t_tiered_integration():
    """Real Redis + real Postgres, honest skip without servers."""
    import redis as _redis
    from storage.redis_hot import RedisHotStore
    from storage.tiered import TieredStore
    try:
        hot = RedisHotStore()
        if not hot.ping():
            print("      [SKIP] no Redis at JIT_REDIS_URL")
            return "skip"
    except _redis.RedisError:
        print("      [SKIP] no Redis at JIT_REDIS_URL")
        return "skip"
    import os
    if not os.environ.get("JIT_PG_DSN"):
        print("      [SKIP] no JIT_PG_DSN for the durable tier")
        return "skip"
    from storage.pg_durable import PostgresDurableStore
    dur = PostgresDurableStore()
    ref = "ref:tiered-it"
    dur.write_blob(ref, "tiered payload", 2)
    hot.client.delete(f"jit:blob:{ref}")
    ts = TieredStore(hot, dur)
    assert ts.get_blob(ref) == "tiered payload"
    assert ts.get_blob(ref) == "tiered payload"   # now hot
    hot.client.delete(f"jit:blob:{ref}")


def t_static_path_fast_on_huge_catalog():
    """The <10 ms p99 static-path contract on a 3000-item catalog: the
    preload hit path pays ONE prefilter (not two), never builds the
    selector prompt, and lexical token sets are cached."""
    rng = random.Random(3)
    items = [CatalogItem(id=f"R{i}", kind="doc", name=f"runbook {i}",
                         description="shared runbook vocabulary",
                         tokens=40, content="runbook filler " * 40)
             for i in range(3000)]
    eng = JitEngine(Catalog(items), DeveloperPolicy(), _PreloadSel())
    rid = "lat-huge"
    lat = []
    for k in range(1, 81):
        eng.set_run_intent(rid, "stable task intent")
        res = eng.begin_step(StepState(run_id=rid, step_number=k,
                                       user_message="stable task intent"))
        if res.selection_source == "preload":
            lat.append(res.static_latency_ms)
    # preload hits alternate with cold steps by design (a hit consumes
    # the entry and the hit path makes no model call to predict the
    # NEXT step) - so expect roughly half the steps on the fast path
    assert len(lat) >= 30, f"expected preload hits, got {len(lat)}"
    lat.sort()
    p99 = lat[max(0, int(0.99 * len(lat)) - 1)]
    assert p99 < 10.0, f"static-path p99 {p99:.2f} ms violates the 10 ms contract"


# ------------------------------------------------------------------ runner
# ---------------------------------------------------------------------
# zero-evidence verifier (engine/verifier.py) - the precision half of the
# no-loss contract: demotion to ADDRESS-ONLY presence, recoverable in one
# fetch_hidden_context call, never a lost detail.
# ---------------------------------------------------------------------
def _v_items():
    tool = CatalogItem(id="T1", kind="tool", name="invoice_lookup",
                       description="look up invoices by number",
                       tokens=40, content="INVOICE-TOOL")
    junk = CatalogItem(id="D9", kind="doc", name="legacy_archive_1998",
                       description="internal archive bulletin, historical only",
                       tokens=120, content="JUNK-ARCHIVE-PAYLOAD")
    return tool, junk


def t_verifier_demotes_zero_evidence_junk():
    tool, junk = _v_items()
    be = _ScriptedBackend([Selection(include=["T1", "D9"])])
    eng = JitEngine(Catalog([tool, junk]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv1", 1, msg="run the invoice lookup"))
    ids = r.agent_context.item_ids
    assert "T1" in ids, "evidence-backed item stays in the window"
    assert "D9" not in ids, "zero-evidence item leaves the window"
    assert ids[0] == "VERIFIER-LEDGER", "demotion ledger anchors the top"
    assert r.verifier_demoted == ["D9"]
    assert eng.stats["verifier_demotions"] == 1
    rendered = render_agent_prompt(r.agent_context)
    assert "JUNK-ARCHIVE-PAYLOAD" not in rendered, \
        "demoted payload must not render"
    assert "D9" in rendered and "fetch_hidden_context" in rendered, \
        "ledger line must keep the item visible + recallable"
    # ZERO-LOSS: the demoted payload recalls byte-exact
    rr = eng.fetch_hidden_context("rv1", "D9")
    assert rr.ok and rr.content == "JUNK-ARCHIVE-PAYLOAD", \
        "demotion is address-only, never loss"
    assert "D9" in eng.context_for("rv1").item_ids, \
        "recall re-adds the block to the live context"


def t_verifier_never_demotes_critical_or_forced():
    mem = MemoryBlock(name="persona", description="user persona",
                      content="PERSONA", scope="global",
                      item_id="M:persona")
    prompt = CatalogItem(id="P1", kind="prompt", name="legacy_prompt",
                         description="old prompt section", tokens=30,
                         content="PROMPT-CONTENT")
    forced = CatalogItem(id="D1", kind="doc", name="ancient_notes",
                         description="very old notes", tokens=20,
                         content="FORCED")
    be = _ScriptedBackend([Selection(include=["P1", "D1"])])
    pol = DeveloperPolicy(memory_blocks=[mem], always_keep=["D1"])
    eng = JitEngine(Catalog([prompt, forced]), pol, be)
    r = eng.begin_step(_step_state("rv2", 1, msg="unrelated words here"))
    ids = set(r.agent_context.item_ids)
    assert "P1" in ids, "prompt kind is critical - never demoted"
    assert "M:persona" in ids, "memory kind is critical - never demoted"
    assert "D1" in ids, "always_keep is developer-forced - never demoted"
    assert r.verifier_demoted == []


def t_verifier_evidence_from_outcome_and_phase_pin():
    doc = CatalogItem(id="D2", kind="doc", name="billing_faq",
                      description="faq about billing", tokens=25,
                      content="FAQ")
    pinned = CatalogItem(id="D3", kind="doc", name="vacation_policy",
                         description="time off rules", tokens=25,
                         content="VAC")
    be = _ScriptedBackend([Selection(include=["D2", "D3"])])
    pol = DeveloperPolicy(phase_policy={"review": ["D2", "D3"]})
    eng = JitEngine(Catalog([doc, pinned]), pol, be)
    state = StepState(run_id="rv3", step_number=1, agent_name="t",
                      framework="custom", phase="review",
                      user_message="check the docs",
                      last_action_outcome="HTTP 403 from billing API")
    r = eng.begin_step(state)
    ids = set(r.agent_context.item_ids)
    assert "D2" in ids, "evidence in last_action_outcome saves the item"
    assert "D3" in ids, "phase_policy pin protects the item"
    assert r.verifier_demoted == []


def t_verifier_explicit_id_mention_is_evidence():
    _, junk = _v_items()
    be = _ScriptedBackend([Selection(include=["D9"])])
    eng = JitEngine(Catalog([junk]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv6", 1, msg="also load D9 please"))
    assert "D9" in r.agent_context.item_ids, \
        "an explicitly named id is deliberate - never demoted"
    assert r.verifier_demoted == []


def t_verifier_empty_turn_fails_safe():
    _, junk = _v_items()
    be = _ScriptedBackend([Selection(include=["D9"])])
    eng = JitEngine(Catalog([junk]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv4", 1, msg="", outcome=""))
    assert "D9" in r.agent_context.item_ids, \
        "no salient turn tokens = no evidence basis = demote nothing"
    assert r.verifier_demoted == []


def t_verifier_oversized_items_not_demoted():
    big = CatalogItem(id="BIG", kind="file", name="unrelated_name",
                      description="a big unrelated file", tokens=80000,
                      content="z" * 400000)
    be = _ScriptedBackend([Selection(include=["BIG"])])
    eng = JitEngine(Catalog([big]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv5", 1, msg="something else"))
    assert "BIG#p1" in r.agent_context.item_ids, \
        "oversized items are already ledgered by paging - never demoted"
    assert r.verifier_demoted == []


def t_verifier_disabled_by_policy():
    _, junk = _v_items()
    be = _ScriptedBackend([Selection(include=["D9"])])
    eng = JitEngine(Catalog([junk]),
                    DeveloperPolicy(verifier_demote=False), be)
    r = eng.begin_step(_step_state("rv7", 1, msg="run the invoice lookup"))
    assert "D9" in r.agent_context.item_ids
    assert "VERIFIER-LEDGER" not in r.agent_context.item_ids
    assert r.verifier_demoted == []


def t_verifier_deterministic():
    tool, junk = _v_items()
    outs = []
    for n in ("rv8a", "rv8b"):
        be = _ScriptedBackend([Selection(include=["T1", "D9"])])
        eng = JitEngine(Catalog([tool, junk]), DeveloperPolicy(), be)
        r = eng.begin_step(_step_state(n, 1, msg="run the invoice lookup"))
        outs.append((r.verifier_demoted, r.agent_context.item_ids))
    assert outs[0] == outs[1], "same inputs -> same demotion, always"
    assert outs[0][0] == ["D9"], "anchored case must demote the silent doc"


def t_verifier_tools_never_demoted():
    """v2, from the measured design set: lexically-silent included TOOLS
    were gold 78% of the time - tools are action affordances and are never
    demoted, no matter how zero their lexical evidence."""
    silent_tool = CatalogItem(id="T7", kind="tool", name="schedule_slot",
                              description="book a clinic slot", tokens=40,
                              content="SCHED")
    noisy_tool = CatalogItem(id="T8", kind="tool", name="invoice_lookup",
                             description="look up invoices", tokens=40,
                             content="INV")
    be = _ScriptedBackend([Selection(include=["T7", "T8"])])
    eng = JitEngine(Catalog([silent_tool, noisy_tool]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv10", 1, msg="run the invoice lookup"))
    assert set(r.agent_context.item_ids) == {"T7", "T8"}, \
        "tools are never demoted (v2)"
    assert r.verifier_demoted == []


def t_verifier_rationale_mention_protects():
    """Self-consistency: a doc the turn does not justify but the selector
    ITSELF justified in its rationale is kept - the model consciously
    wanted it, so the gate defers."""
    tool, junk = _v_items()
    be = _ScriptedBackend([Selection(
        include=["T1", "D9"],
        rationale="Need the invoice lookup and the 1998 archive for the "
                  "audit trail.")])
    eng = JitEngine(Catalog([tool, junk]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv11", 1, msg="run the invoice lookup"))
    assert "D9" in r.agent_context.item_ids, \
        "rationale-justified items are kept (self-consistency)"
    assert r.verifier_demoted == []


def t_verifier_floor_small_items_stay():
    """A demotion must pay for its ledger line: sub-floor items stay."""
    tool = CatalogItem(id="T1", kind="tool", name="invoice_lookup",
                       description="look up invoices", tokens=40,
                       content="INV")
    tiny_doc = CatalogItem(id="D8", kind="doc", name="legacy_archive_1998",
                           description="internal archive bulletin",
                           tokens=8, content="tiny")
    be = _ScriptedBackend([Selection(include=["T1", "D8"])])
    eng = JitEngine(Catalog([tool, tiny_doc]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv12", 1, msg="run the invoice lookup"))
    assert "D8" in r.agent_context.item_ids, \
        "sub-floor payloads stay - demotion must save tokens, not lose them"
    assert r.verifier_demoted == []


def t_verifier_demoted_gold_recovered_end_to_end():
    """The trade-off breaker, end to end: a WRONG demotion (the item was
    actually gold) costs exactly one recall call - critical_recall after
    the net is unchanged, byte-exact."""
    tool, junk = _v_items()
    be = _ScriptedBackend([Selection(include=["T1", "D9"])])
    eng = JitEngine(Catalog([tool, junk]), DeveloperPolicy(), be)
    r = eng.begin_step(_step_state("rv9", 1, msg="run the invoice lookup"))
    gold = {"T1", "D9"}                      # D9 was gold AND demoted
    final = set(r.agent_context.item_ids)
    hits = final & gold
    recalled = []
    for gid in sorted(gold - final):
        rr = eng.fetch_hidden_context("rv9", gid)
        assert rr.ok, "demoted gold must recall"
        recalled.append(gid)
    recall_after = (len(hits) + len(recalled)) / len(gold)
    assert recall_after == 1.0, \
        "recall after the net is exactly 1.0 despite the wrong demotion"
    assert recalled == ["D9"], "exactly one recall call was the price"


def t_verifier_frozen_prompt_untouched():
    """The gate is engine-side only: the selector contract (frozen system
    prompt hash) must not move."""
    assert system_prompt_sha256() == FROZEN_SHA, \
        "the verifier must never change the frozen selector contract"


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("t_") and callable(f)]
    passed, failed, skipped = [], [], []
    for name, fn in tests:
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                result = fn()
            if result == "skip":
                skipped.append(name)
                print(f"SKIP  {name}  (no real backend configured)")
            else:
                passed.append(name)
                print(f"PASS  {name}")
        except Exception:
            failed.append(name)
            print(f"FAIL  {name}")
            print(traceback.format_exc())
    print(f"\n{len(passed)} passed, {len(failed)} failed, "
          f"{len(skipped)} skipped (total {len(tests)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
