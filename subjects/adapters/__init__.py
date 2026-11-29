"""Framework adapters — real framework workflows → engine AppGraphs.

Each adapter converts a workflow DEFINED IN A REAL FRAMEWORK (LangGraph,
CrewAI, LlamaIndex) or in RAW PYTHON (node/edge dicts) into the engine's
AppGraph contract (nodes, successors, per-node assets incl. per-section
system prompts, atomic flags, writes). Labels are honest and hard:

  EXECUTED        the framework object was really constructed AND really
                  ran in this sandbox (LangGraph compiled.invoke(), LlamaIndex
                  await workflow.run(), CrewAI crew/task/tool objects really
                  constructed + introspected; raw-python fn bodies really
                  executed). Conversion reads the LIVE object model (real
                  edges, real task order, real event-flow DAG).
  FORMAT-TESTED   the adapter parses the framework's NATIVE definition or
                  serialization format (LangGraph compiled.get_graph().
                  to_json(), CrewAI YAML crew files, raw serialized specs)
                  and is tested on realistic instances of that format. The
                  engine metrics measured on the resulting graphs are real
                  engine executions; only the object-construction step is
                  replaced by the format parse.

Trajectories for engine evaluation are the repo's labeled synthetic dice
(subjects.scripted.gen_trajectory) derived from each converted graph's REAL
topology — agent behavior is simulated and labeled as such, exactly like the
rest of this repo; all runtime/predictor/store numbers are real engine
executions.
"""
from subjects.adapters.common import (AdapterSample, derive_behavior,
                                      make_app_graph, ast_assets_from_fn)
from subjects.adapters.langgraph_adapter import (
    langgraph_to_appgraph, langgraph_json_to_appgraph, samples as lg_samples)
from subjects.adapters.crewai_adapter import (
    crew_to_appgraph, crew_yaml_to_appgraph, samples as crew_samples)
from subjects.adapters.llamaindex_adapter import (
    workflow_to_appgraph, samples as li_samples)
from subjects.adapters.raw_adapter import (
    raw_spec_to_appgraph, raw_dict_to_appgraph, samples as raw_samples)


def all_samples() -> list[AdapterSample]:
    """Every adapter sample: real industry workflows per framework, each
    carrying its graph + derived Behavior + execution-kind label."""
    return (lg_samples() + crew_samples() + li_samples() + raw_samples())


__all__ = [
    "AdapterSample", "derive_behavior", "make_app_graph", "ast_assets_from_fn",
    "langgraph_to_appgraph", "langgraph_json_to_appgraph", "crew_to_appgraph",
    "crew_yaml_to_appgraph", "workflow_to_appgraph", "raw_spec_to_appgraph",
    "raw_dict_to_appgraph", "all_samples",
]
