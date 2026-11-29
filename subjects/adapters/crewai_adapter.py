"""CrewAI adapter — REAL Crew/Agent/Task objects → engine AppGraphs.

EXECUTED path: real `crewai.Agent` / `crewai.Task` / `crewai.Crew` objects
are constructed (real Tool objects from the crewai.tools @tool decorator,
real agents with role/goal/backstory, real task lists, real process enum) —
definition-level execution. CrewAI task EXECUTION (kickoff) requires a live
LLM API and is NOT run (rate-limited API — labeled honestly). Conversion
reads the live object model: `crew.tasks` real order (sequential process =
real execution order), `task.tools` real Tool objects -> tool assets,
`task.agent` real agent backreferences -> per-agent persona prompt sections
(the per-section system-prompt model maps naturally onto CrewAI agent
personas), process enum -> topology (sequential=chain,
hierarchical=supervisor with manager fan-out/fan-in). Declared per-task
resource maps (db/file/api/doc/mem) are the adapter contract for resources
CrewAI has no first-class object for (task descriptions mention them in
prose only).

FORMAT-TESTED path: CrewAI's NATIVE YAML crew-definition format (agents:
{name: {role, goal, backstory}}, tasks: {name: {description,
expected_output, agent}}) — `crew_yaml_to_appgraph` parses realistic YAML
crew files and applies the same mapping rules.
"""
from __future__ import annotations

import yaml

from subjects.adapters.common import (AdapterSample, derive_behavior,
                                      full_sysprompt, make_app_graph)

INDUSTRIES = {
    "legal": {"slug": "legal", "label": "Legal & Compliance",
              "tool_ms": (300, 4000)},
    "prof": {"slug": "prof", "label": "Professional Services & Consulting",
             "tool_ms": (200, 2500)},
    "realest": {"slug": "realest", "label": "Real Estate & Property "
                                            "Management",
                "tool_ms": (100, 1100)},
}

_SPEC_PREFIX = {"db": "db", "db_write": "db", "file": "file",
                "file_write": "file", "tool": "tool", "api": "api",
                "doc": "doc", "mem": "memory_block", "sys": "prompt"}
_WRITE_KEYS = {"db_write", "file_write"}


def _assets_for(task_name: str, task_assets: dict, persona_sections: dict,
                agent_of: dict) -> tuple[set, set]:
    assets, writes = set(), set()
    for key, names in (task_assets.get(task_name, {})).items():
        for nm in names:
            aid = f"{_SPEC_PREFIX[key]}:{nm}"
            assets.add(aid)
            if key in _WRITE_KEYS:
                writes.add(aid)
    # persona sections the task's agent needs (per-section prompts)
    ag = agent_of.get(task_name)
    for sec in persona_sections.get(ag, ()):
        assets.add(f"prompt:{sec}")
    return assets, writes


def _build(name: str, entry: str, task_order: list[str],
           task_assets: dict, persona_sections: dict, agent_of: dict,
           tools_of: dict, atomic: tuple, topology: str,
           manager_sections: tuple = ()) -> object:
    """Shared conversion: task order + process topology -> AppGraph.
    topology: 'chain' (sequential) or 'supervisor' (hierarchical: manager
    fans out to worker tasks and synthesizes)."""
    node_specs = {}
    if topology == "supervisor":
        # real Process.hierarchical: the crew's manager agent assigns every
        # task and synthesizes outputs — modeled as the manager node with a
        # delegation fan-out to each task and a synthesis close.
        mgr_assets = {f"prompt:{s}" for s in manager_sections}
        node_specs["manager"] = {
            "assets": mgr_assets, "writes": set(), "next": [],
            "branch": {"delegate": [f"task:{t}" for t in task_order],
                       "synthesize": ["synthesize"]},
            "atomic": False, "fn": "fn_manager"}
        for t in task_order:
            assets, writes = _assets_for(t, task_assets, persona_sections,
                                         agent_of)
            assets |= {f"tool:{x}" for x in tools_of.get(t, ())}
            node_specs[f"task:{t}"] = {
                "assets": assets, "writes": writes, "next": ["manager"],
                "branch": {}, "atomic": t in atomic, "fn": f"fn_{t}"}
        syn_assets = {f"prompt:{s}" for s in manager_sections} | {"doc:crew_output_standards"}
        node_specs["synthesize"] = {
            "assets": syn_assets, "writes": set(), "next": [], "branch": {},
            "atomic": False, "fn": "fn_synthesize"}
        g = make_app_graph(name, "manager", node_specs,
                           source=f"crewai:{name}",
                           extra_assets=full_sysprompt())
        return g
    # sequential chain: crew.tasks real order
    for i, t in enumerate(task_order):
        assets, writes = _assets_for(t, task_assets, persona_sections,
                                     agent_of)
        assets |= {f"tool:{x}" for x in tools_of.get(t, ())}
        nxt = task_order[i + 1:i + 2]
        node_specs[t] = {"assets": assets, "writes": writes, "next": nxt,
                         "branch": {}, "atomic": t in atomic,
                         "fn": f"fn_{t}"}
    g = make_app_graph(name, entry, node_specs, source=f"crewai:{name}",
                       extra_assets=full_sysprompt())
    return g


def crew_to_appgraph(crew, name: str, task_assets: dict,
                     persona_sections: dict, atomic: tuple = ()) -> object:
    """Live-object conversion. crew is a real crewai.Crew.
    task_assets: {task_description[:40]: {...}} keyed by the real task
    description; persona_sections: {agent_role: [section names]}; tool
    assets come from the real Task.tools Tool objects."""
    agent_of, tools_of, order = {}, {}, []
    for t in crew.tasks:                       # real task list, real order
        key = t.description[:40]
        order.append(key)
        agent_of[key] = t.agent.role if t.agent else None
        tools_of[key] = [x.name for x in (t.tools or [])]
    topology = "supervisor" if "hierarchical" in str(crew.process) \
        else "chain"
    entry = "manager" if topology == "supervisor" else order[0]
    manager_sections = tuple(persona_sections.get("manager", ()))
    g = _build(name, entry, order, task_assets, persona_sections, agent_of,
               tools_of, atomic, topology,
               manager_sections=manager_sections)
    g._executed_note = ("crewai Crew/Agent/Task/Tool objects really "
                        "constructed + introspected; kickoff() NOT run "
                        "(needs live LLM API)")
    return g


def crew_yaml_to_appgraph(yaml_text: str, name: str, task_assets: dict,
                          persona_sections: dict, atomic: tuple = ()) -> object:
    """FORMAT-TESTED: parse CrewAI's native YAML crew-definition format."""
    doc = yaml.safe_load(yaml_text)
    agents = doc.get("agents", {})
    tasks = doc.get("tasks", {})
    # tool names may be listed in YAML task entries (crewai allows tool
    # references); accepted as declared tool assets.
    agent_role = {nm: (spec.get("role") or nm) for nm, spec in agents.items()}
    order, agent_of, tools_of = [], {}, {}
    for tname, tspec in tasks.items():
        order.append(tname)
        ag = tspec.get("agent")
        agent_of[tname] = agent_role.get(ag, ag)
        tools_of[tname] = list(tspec.get("tools", ()))
    topology = doc.get("process", "sequential")
    if str(topology) == "hierarchical":
        manager_sections = tuple(persona_sections.get("manager", ()))
        return _build(name, "manager", order, task_assets, persona_sections,
                      agent_of, tools_of, atomic, "supervisor",
                      manager_sections=manager_sections)
    return _build(name, order[0], order, task_assets, persona_sections,
                  agent_of, tools_of, atomic, "chain")


# ---------------------------------------------------------------------------
# Sample 1 — Legal & Compliance: contract review crew (sequential).
# ---------------------------------------------------------------------------

def _legal_tools():
    from crewai.tools import tool

    @tool("clause_extract")
    def clause_extract(contract_text: str) -> str:
        """Extract structured clauses from a contract."""
        return "clauses"

    @tool("cite_check")
    def cite_check(clause: str) -> str:
        """Cite-check a clause against precedent."""
        return "cites"

    @tool("redline_diff")
    def redline_diff(a: str, b: str) -> str:
        """Produce a redline diff between versions."""
        return "diff"

    @tool("compliance_flag")
    def compliance_flag(clause: str) -> str:
        """Flag compliance issues in a clause."""
        return "flags"

    return {"clause_extract": clause_extract, "cite_check": cite_check,
            "redline_diff": redline_diff, "compliance_flag": compliance_flag}


LEGAL_TASK_ASSETS = {
    "Intake the counterparty contract and prepare the review file.":
        {"file": ["uploads/contract.docx"], "db": ["matters"],
         "mem": ["matter_context"]},
    "Extract and classify every clause from the contract.":
        {"doc": ["clause_library"], "db": ["clauses"]},
    "Check each clause against the playbook positions and precedent.":
        {"doc": ["playbook_positions", "precedent_msa"],
         "mem": ["matter_context"]},
    "Flag compliance and jurisdiction risks in the draft.":
        {"doc": ["jurisdiction_notes", "gdpr_checklist"],
         "api": ["court_efiling_api"]},
    "Assemble the redline and file the opinion memo.":
        {"tool": ["redline_diff"], "db_write": ["legal_opinions"],
         "file_write": ["drafts/redline.docx"]},
}
LEGAL_PERSONAS = {
    "Intake Analyst": ("role", "scope", "data_handling"),
    "Clause Specialist": ("role", "tools_policy", "examples"),
    "Compliance Counsel": ("role", "compliance", "escalation"),
    "Partner Reviewer": ("role", "output_format", "guardrails"),
}
LEGAL_ATOMIC = ("Assemble the redline and file the opinion memo.",)


def build_legal_crew():
    from crewai import Agent, Task, Crew, Process, LLM
    tools = _legal_tools()
    llm = LLM(model="gpt-4o-mini", api_key="sk-unused")   # never called
    intake = Agent(role="Intake Analyst", goal="prepare the review file",
                   backstory="paralegal", llm=llm)
    clause = Agent(role="Clause Specialist", goal="classify clauses",
                   backstory="contracts lawyer", llm=llm)
    comp = Agent(role="Compliance Counsel", goal="flag risks",
                 backstory="compliance counsel", llm=llm)
    partner = Agent(role="Partner Reviewer", goal="final sign-off",
                    backstory="equity partner", llm=llm)
    t1 = Task(description="Intake the counterparty contract and prepare "
                          "the review file.",
              expected_output="review file", agent=intake)
    t2 = Task(description="Extract and classify every clause from the "
                          "contract.",
              expected_output="clause inventory", agent=clause,
              tools=[tools["clause_extract"]])
    t3 = Task(description="Check each clause against the playbook positions "
                          "and precedent.",
              expected_output="playbook variance memo", agent=clause,
              tools=[tools["cite_check"]])
    t4 = Task(description="Flag compliance and jurisdiction risks in the "
                          "draft.",
              expected_output="risk register", agent=comp,
              tools=[tools["compliance_flag"]])
    t5 = Task(description="Assemble the redline and file the opinion memo.",
              expected_output="redline + memo", agent=partner,
              tools=[tools["redline_diff"]])
    crew = Crew(agents=[intake, clause, comp, partner],
                tasks=[t1, t2, t3, t4, t5], process=Process.sequential,
                verbose=False)
    return crew


LEGAL_YAML = """
agents:
  intake:
    role: Intake Analyst
    goal: prepare the review file
    backstory: paralegal
  clause:
    role: Clause Specialist
    goal: classify clauses
    backstory: contracts lawyer
  compliance:
    role: Compliance Counsel
    goal: flag risks
    backstory: compliance counsel
  partner:
    role: Partner Reviewer
    goal: final sign-off
    backstory: equity partner
tasks:
  contract_intake:
    description: Intake the counterparty contract and prepare the review file.
    expected_output: review file
    agent: intake
  clause_extract:
    description: Extract and classify every clause from the contract.
    expected_output: clause inventory
    agent: clause
    tools: [clause_extract]
  playbook_check:
    description: Check each clause against the playbook positions and precedent.
    expected_output: playbook variance memo
    agent: clause
    tools: [cite_check]
  compliance_flag:
    description: Flag compliance and jurisdiction risks in the draft.
    expected_output: risk register
    agent: compliance
    tools: [compliance_flag]
  redline_file:
    description: Assemble the redline and file the opinion memo.
    expected_output: redline + memo
    agent: partner
    tools: [redline_diff]
process: sequential
"""


LEGAL_YAML_TASK_ASSETS = {
    "contract_intake": {"file": ["uploads/contract.docx"],
                        "db": ["matters"], "mem": ["matter_context"]},
    "clause_extract": {"doc": ["clause_library"], "db": ["clauses"]},
    "playbook_check": {"doc": ["playbook_positions", "precedent_msa"],
                       "mem": ["matter_context"]},
    "compliance_flag": {"doc": ["jurisdiction_notes", "gdpr_checklist"],
                        "api": ["court_efiling_api"]},
    "redline_file": {"tool": ["redline_diff"],
                     "db_write": ["legal_opinions"],
                     "file_write": ["drafts/redline.docx"]},
}


# ---------------------------------------------------------------------------
# Sample 2 — Professional Services: due-diligence crew (hierarchical, real
# Process.hierarchical with manager fan-out/fan-in).
# ---------------------------------------------------------------------------

def _dd_tools():
    from crewai.tools import tool

    @tool("data_profile")
    def data_profile(table: str) -> str:
        """Profile a data table for the diligence model."""
        return "profile"

    @tool("financial_model")
    def financial_model(inputs: str) -> str:
        """Run the diligence financial model."""
        return "model"

    @tool("chart_render")
    def chart_render(series: str) -> str:
        """Render a chart for the report."""
        return "chart"

    return {"data_profile": data_profile, "financial_model": financial_model,
            "chart_render": chart_render}


DD_TASK_ASSETS = {
    "Profile the target's financial and operational data.":
        {"file": ["uploads/client_data.xlsx"], "db": ["engagements"]},
    "Build the diligence financial model and sensitivities.":
        {"tool": ["financial_model"], "db": ["timesheets", "expenses"]},
    "Draft the findings deck with benchmark comparisons.":
        {"doc": ["benchmark_data"], "file_write": ["drafts/findings.pptx"],
         "mem": ["client_style"]},
    "QA the deliverable against the methodology standards.":
        {"doc": ["methodology_playbook", "qa_standards"],
         "api": ["crm_api"]},
}
DD_PERSONAS = {
    "manager": ("role", "escalation", "output_format"),
    "Data Specialist": ("role", "tools_policy", "data_handling"),
    "Modeling Analyst": ("role", "tools_policy", "examples"),
    "Drafting Consultant": ("role", "output_format", "state_rules"),
    "QA Reviewer": ("role", "compliance", "escalation"),
}
DD_ATOMIC = ("Draft the findings deck with benchmark comparisons.",)


def build_dd_crew():
    from crewai import Agent, Task, Crew, Process, LLM
    tools = _dd_tools()
    llm = LLM(model="gpt-4o-mini", api_key="sk-unused")
    data = Agent(role="Data Specialist", goal="profile target data",
                 backstory="data consultant", llm=llm)
    model = Agent(role="Modeling Analyst", goal="build the model",
                  backstory="valuation analyst", llm=llm)
    draft = Agent(role="Drafting Consultant", goal="draft findings",
                  backstory="senior consultant", llm=llm)
    qa = Agent(role="QA Reviewer", goal="quality gate",
               backstory="engagement manager", llm=llm)
    t1 = Task(description="Profile the target's financial and operational "
                          "data.", expected_output="data profile",
              agent=data, tools=[tools["data_profile"]])
    t2 = Task(description="Build the diligence financial model and "
                          "sensitivities.", expected_output="model workbook",
              agent=model, tools=[tools["financial_model"]])
    t3 = Task(description="Draft the findings deck with benchmark "
                          "comparisons.", expected_output="findings deck",
              agent=draft, tools=[tools["chart_render"]])
    t4 = Task(description="QA the deliverable against the methodology "
                          "standards.", expected_output="QA memo", agent=qa)
    crew = Crew(agents=[data, model, draft, qa], tasks=[t1, t2, t3, t4],
                process=Process.hierarchical, manager_llm=llm,
                verbose=False)
    return crew


DD_YAML = """
agents:
  data:
    role: Data Specialist
    goal: profile target data
    backstory: data consultant
  model:
    role: Modeling Analyst
    goal: build the model
    backstory: valuation analyst
  draft:
    role: Drafting Consultant
    goal: draft findings
    backstory: senior consultant
  qa:
    role: QA Reviewer
    goal: quality gate
    backstory: engagement manager
tasks:
  profile:
    description: Profile the target's financial and operational data.
    expected_output: data profile
    agent: data
    tools: [data_profile]
  model:
    description: Build the diligence financial model and sensitivities.
    expected_output: model workbook
    agent: model
    tools: [financial_model]
  findings:
    description: Draft the findings deck with benchmark comparisons.
    expected_output: findings deck
    agent: draft
    tools: [chart_render]
  qa:
    description: QA the deliverable against the methodology standards.
    expected_output: QA memo
    agent: qa
process: hierarchical
"""


# ---------------------------------------------------------------------------
# Sample 3 — Real Estate & Property Management: listing/lease crew
# (sequential, YAML FORMAT instance).
# ---------------------------------------------------------------------------

RE_TASK_ASSETS = {
    "Intake the property listing and verify ownership records.":
        {"db": ["properties", "owners"], "file": ["uploads/listing.pdf"]},
    "Schedule and process the appraisal inspection.":
        {"db": ["appraisals"], "api": ["inspection_portal_api"],
         "mem": ["owner_prefs"]},
    "Draft the listing description and disclosure pack.":
        {"doc": ["disclosure_rules"], "file_write": ["drafts/description.md"]},
    "Publish the listing and notify matched tenants.":
        {"db_write": ["listings"], "api": ["mls_gateway_api"],
         "mem": ["tenant_match_prefs"]},
}
RE_PERSONAS = {
    "Property Intake": ("role", "scope", "data_handling"),
    "Appraisal Coordinator": ("role", "tools_policy", "state_rules"),
    "Listing Draftsman": ("role", "output_format", "examples"),
    "Publishing Agent": ("role", "compliance", "escalation"),
}
RE_ATOMIC = ("Publish the listing and notify matched tenants.",)


def _re_tools():
    from crewai.tools import tool

    @tool("schedule_inspection")
    def schedule_inspection(property_id: str) -> str:
        """Book an appraisal inspection slot."""
        return "slot"

    @tool("mls_publish")
    def mls_publish(listing: str) -> str:
        """Publish a listing to the MLS gateway."""
        return "listing_id"

    return {"schedule_inspection": schedule_inspection,
            "mls_publish": mls_publish}


def build_re_crew():
    from crewai import Agent, Task, Crew, Process, LLM
    tools = _re_tools()
    llm = LLM(model="gpt-4o-mini", api_key="sk-unused")
    intake = Agent(role="Property Intake", goal="verify listing",
                   backstory="property manager", llm=llm)
    app = Agent(role="Appraisal Coordinator", goal="appraise",
                backstory="appraiser", llm=llm)
    draft = Agent(role="Listing Draftsman", goal="draft listing",
                  backstory="copywriter", llm=llm)
    pub = Agent(role="Publishing Agent", goal="publish",
                backstory="leasing agent", llm=llm)
    t1 = Task(description="Intake the property listing and verify ownership "
                          "records.", expected_output="verified listing",
              agent=intake)
    t2 = Task(description="Schedule and process the appraisal inspection.",
              expected_output="appraisal", agent=app,
              tools=[tools["schedule_inspection"]])
    t3 = Task(description="Draft the listing description and disclosure "
                          "pack.", expected_output="description pack",
              agent=draft)
    t4 = Task(description="Publish the listing and notify matched tenants.",
              expected_output="published listing", agent=pub,
              tools=[tools["mls_publish"]])
    crew = Crew(agents=[intake, app, draft, pub], tasks=[t1, t2, t3, t4],
                process=Process.sequential, verbose=False)
    return crew


RE_YAML = """
agents:
  intake:
    role: Property Intake
    goal: verify listing
    backstory: property manager
  appraisal:
    role: Appraisal Coordinator
    goal: appraise
    backstory: appraiser
  draft:
    role: Listing Draftsman
    goal: draft listing
    backstory: copywriter
  publish:
    role: Publishing Agent
    goal: publish
    backstory: leasing agent
tasks:
  listing_intake:
    description: Intake the property listing and verify ownership records.
    expected_output: verified listing
    agent: intake
  appraisal:
    description: Schedule and process the appraisal inspection.
    expected_output: appraisal
    agent: appraisal
    tools: [schedule_inspection]
  draft_pack:
    description: Draft the listing description and disclosure pack.
    expected_output: description pack
    agent: draft
  publish:
    description: Publish the listing and notify matched tenants.
    expected_output: published listing
    agent: publish
    tools: [mls_publish]
process: sequential
"""


RE_YAML_TASK_ASSETS = {
    "listing_intake": {"db": ["properties", "owners"],
                       "file": ["uploads/listing.pdf"]},
    "appraisal": {"db": ["appraisals"],
                  "api": ["inspection_portal_api"],
                  "mem": ["owner_prefs"]},
    "draft_pack": {"doc": ["disclosure_rules"],
                   "file_write": ["drafts/description.md"]},
    "publish": {"db_write": ["listings"], "api": ["mls_gateway_api"],
                "mem": ["tenant_match_prefs"]},
}


def samples(seed: int = 20261111) -> list[AdapterSample]:
    """5 CrewAI samples: 2 EXECUTED crews (legal sequential, prof
    hierarchical — real object construction + introspection), 1 EXECUTED
    realest crew, plus 2 FORMAT-TESTED YAML rebuilds (legal, realest) using
    CrewAI's native YAML crew format. kickoff() is NOT executed anywhere
    (needs a live LLM API) — labeled in executed_note."""
    import random as _random
    rng = _random.Random(seed)
    out = []

    def key_tasks(ta: dict) -> dict:
        return {k[:40]: v for k, v in ta.items()}

    # --- EXECUTED: legal sequential ---
    crew = build_legal_crew()
    g = crew_to_appgraph(crew, "crew_legal_contract",
                         key_tasks(LEGAL_TASK_ASSETS), LEGAL_PERSONAS,
                         atomic=tuple(k[:40] for k in LEGAL_ATOMIC))
    out.append(AdapterSample(
        framework="crewai", kind="EXECUTED", name="crew_legal_contract",
        industry="legal", industry_label=INDUSTRIES["legal"]["label"],
        graph=g, beh=derive_behavior(g, rng, INDUSTRIES["legal"]),
        executed_note="real Crew/Agent/Task/@tool objects constructed and "
                      "introspected (crew.tasks order, task.tools Tool "
                      "objects, task.agent backrefs); kickoff() NOT run "
                      "(live LLM API)",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))

    # --- EXECUTED: prof hierarchical (supervisor topology) ---
    crew = build_dd_crew()
    g = crew_to_appgraph(crew, "crew_prof_dd", key_tasks(DD_TASK_ASSETS),
                         DD_PERSONAS,
                         atomic=tuple(k[:40] for k in DD_ATOMIC))
    out.append(AdapterSample(
        framework="crewai", kind="EXECUTED", name="crew_prof_dd",
        industry="prof", industry_label=INDUSTRIES["prof"]["label"],
        graph=g, beh=derive_behavior(g, rng, INDUSTRIES["prof"]),
        executed_note="real hierarchical Crew constructed (Process."
                      "hierarchical + manager_llm); task list and agent "
                      "backrefs introspected; kickoff() NOT run (live LLM)",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))

    # --- EXECUTED: realest sequential ---
    crew = build_re_crew()
    g = crew_to_appgraph(crew, "crew_realest_listing",
                         key_tasks(RE_TASK_ASSETS), RE_PERSONAS,
                         atomic=tuple(k[:40] for k in RE_ATOMIC))
    out.append(AdapterSample(
        framework="crewai", kind="EXECUTED", name="crew_realest_listing",
        industry="realest", industry_label=INDUSTRIES["realest"]["label"],
        graph=g, beh=derive_behavior(g, rng, INDUSTRIES["realest"]),
        executed_note="real sequential Crew constructed + introspected; "
                      "kickoff() NOT run (live LLM API)",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))

    # --- FORMAT-TESTED: native YAML crew definitions ---
    g = crew_yaml_to_appgraph(LEGAL_YAML, "crew_legal_contract_yaml",
                              LEGAL_YAML_TASK_ASSETS, LEGAL_PERSONAS,
                              atomic=("redline_file",))
    out.append(AdapterSample(
        framework="crewai", kind="FORMAT-TESTED",
        name="crew_legal_contract_yaml", industry="legal",
        industry_label=INDUSTRIES["legal"]["label"], graph=g,
        beh=derive_behavior(g, _random.Random(seed + 2),
                            INDUSTRIES["legal"]),
        executed_note="CrewAI native YAML crew definition parsed (agents/"
                      "tasks/process keys); same mapping rules as the live "
                      "path",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))
    g = crew_yaml_to_appgraph(RE_YAML, "crew_realest_listing_yaml",
                              RE_YAML_TASK_ASSETS, RE_PERSONAS,
                              atomic=("publish",))
    out.append(AdapterSample(
        framework="crewai", kind="FORMAT-TESTED",
        name="crew_realest_listing_yaml", industry="realest",
        industry_label=INDUSTRIES["realest"]["label"], graph=g,
        beh=derive_behavior(g, _random.Random(seed + 3),
                            INDUSTRIES["realest"]),
        executed_note="CrewAI native YAML crew definition parsed (agents/"
                      "tasks/process keys)",
        meta={"nodes": len(g.nodes), "assets": len(g.assets)}))
    return out
