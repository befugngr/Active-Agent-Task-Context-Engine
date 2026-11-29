"""Shared adapter machinery: AppGraph construction, AST asset extraction,
realistic Behavior derivation from a converted graph's REAL topology.

No engine imports beyond engine.graph/engine.types (subjects/ may import
engine — the dependency arrow the architecture test enforces points one way).
"""
from __future__ import annotations

import ast
import inspect
import random
import re
from dataclasses import dataclass, field

from engine.graph import AppGraph, Asset, Node, asset_tokens, DSL, SHORT_ID
from engine.types import Step
from subjects.scripted import Behavior

# AST call-name -> asset kind, shared with the production crawler (engine.graph
# DSL is the single source of truth; adapters scan REAL function objects with
# the same table so extracted assets are crawler-compatible).
DSL_NAMES = {name: (kind, rel) for name, (kind, rel) in DSL.items()}
WRITE_RELS = {"writes"}

POSITIVE_OUTCOMES = {"ok", "done", "approve", "pass", "recovered", "fixed",
                     "auto_ok", "matched", "resolved", "in_stock", "received",
                     "clean", "unlocked", "fresh", "delegate"}


@dataclass
class AdapterSample:
    """One real industry workflow sample from one framework."""
    framework: str          # langgraph / crewai / llamaindex / raw-python
    kind: str               # EXECUTED / FORMAT-TESTED (hard label)
    name: str               # AppGraph name
    industry: str           # vertical slug (fin, health, ...)
    industry_label: str
    graph: object           # AppGraph (built by the adapter)
    beh: object             # derived Behavior (labeled synthetic dice)
    executed_note: str      # exactly what was really executed / parsed
    meta: dict = field(default_factory=dict)


def ast_assets_from_fn(fn) -> tuple[set, set]:
    """Scan a REAL Python function object's source with the engine's DSL table.
    Returns (asset_ids, write_asset_ids). The function source must be plain
    DSL calls (db_query/open_file/...); import-bearing bodies raise. Handles
    class-nested (indented, decorated) functions by dedenting the source."""
    import textwrap
    src = textwrap.dedent(inspect.getsource(fn))
    if re.search(r"^\s*(import|from)\s", src, re.M):
        raise ValueError(f"fn {fn.__name__}: adapters accept DSL-only bodies")
    tree = ast.parse(src)
    found, writes = set(), set()
    for nd in ast.walk(tree):
        if (isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)
                and nd.func.id in DSL_NAMES and nd.args
                and isinstance(nd.args[0], ast.Constant)
                and isinstance(nd.args[0].value, str)):
            kind, rel = DSL_NAMES[nd.func.id]
            aid = f"{SHORT_ID[kind]}:{nd.args[0].value}"
            found.add(aid)
            if rel in WRITE_RELS:
                writes.add(aid)
    return found, writes


# ----------------------------------------------------------------------------
# DSL STUBS — real in-sandbox functions the framework REALLY calls when a
# compiled graph / workflow is executed. Labeled fixture layer (same class as
# subjects/scripted dice): the framework execution is real, the external
# systems behind the DSL names are sandbox stubs returning minimal dicts.
# ----------------------------------------------------------------------------
def db_query(table):      return {"rows": [], "table": table, "ok": True}
def db_write(table):      return {"written": table, "ok": True}
def open_file(path):      return {"bytes": 0, "path": path, "ok": True}
def write_file(path):     return {"written": path, "ok": True}
def api_call(endpoint):   return {"status": 200, "endpoint": endpoint}
def call_tool(tool):      return {"tool": tool, "result": "stub", "ok": True}
def use_doc(doc):         return {"doc": doc, "ok": True}
def mem_block(name):      return {"mem": name, "ok": True}


def kind_of(asset_id: str) -> str:
    return asset_id.split(":", 1)[0] if ":" in asset_id else "db_table"


def asset_kind_full(asset_id: str) -> str:
    """short prefix -> structural kind (engine namespace)."""
    short = asset_id.split(":", 1)[0]
    for kind, sk in SHORT_ID.items():
        if sk == short:
            return kind
    raise ValueError(f"unknown asset prefix: {asset_id}")


def make_app_graph(name: str, entry: str, node_specs: dict,
                   source: str = "", extra_assets: dict | None = None) -> AppGraph:
    """Build an AppGraph directly from framework-native structures.

    node_specs: {node_id: {"assets": {asset_id}, "writes": {asset_id},
                          "next": [ids], "branch": {outcome: [ids]},
                          "atomic": bool, "fn": <label str>}}
    extra_assets: {asset_id: kind} — assets the agent SHIPS but no node
    references at runtime (the full system prompt travels with the agent;
    individual steps slice only the sections they need — the same model as
    subjects.gen_unseen). All asset ids use the engine's short-prefix
    namespace (db:, file:, tool:, api:, prompt:, doc:, memory_block:)."""
    import hashlib as _hashlib
    nodes, edges, asset_kinds = {}, [], {}
    for nid, spec in node_specs.items():
        assets = set(spec.get("assets", ()))
        # writes are assets too (crawler semantics: db_write both uses+writes)
        assets |= set(spec.get("writes", ()))
        for a in assets:
            asset_kinds.setdefault(a, asset_kind_full(a))
        nxt = list(spec.get("next", ()))
        branch = dict(spec.get("branch", {}))
        for t in nxt + [x for lst in branch.values() for x in lst]:
            edges.append((nid, t))
        nodes[nid] = Node(
            id=nid, fn=spec.get("fn", f"fn_{nid}"), nxt=nxt, branch=branch,
            assets=assets, atomic=bool(spec.get("atomic", False)),
            struct=tuple(sorted({asset_kinds[a] for a in assets})),
            writes=set(spec.get("writes", ())),
        )
    for aid, kind in (extra_assets or {}).items():
        asset_kinds.setdefault(aid, kind)
    assets = {aid: Asset(aid, k, asset_tokens(aid, k))
              for aid, k in asset_kinds.items()}
    g = AppGraph(
        name=name, entry=entry, nodes=nodes, assets=assets, edges=edges,
        source_hash=_hashlib.sha256(
            (source or name + repr(sorted(node_specs))).encode()
        ).hexdigest()[:16])
    issues = g.lint()
    if issues:
        raise AssertionError(f"adapter graph '{name}' failed lint: {issues}")
    return g


def derive_behavior(g: AppGraph, rng: random.Random, industry: dict,
                    min_len: int = 22, max_len: int = 44,
                    undeclared_cap: float = 0.09,
                    sticky_p: float = 0.8) -> Behavior:
    """Realistic Behavior from a converted graph's REAL topology (same priors
    as subjects.gen_unseen._behavior: positive outcomes dominate; sticky
    carriers on memory/doc/prompt; writes on declared write assets; ad-hoc
    pool from adhoc-kind assets actually present)."""
    probs = {}
    for nid, nd in g.nodes.items():
        if nd.branch:
            keys = list(nd.branch.keys())
            if all(k in POSITIVE_OUTCOMES or len(k) <= 2 for k in keys) \
                    and len(keys) > 2:
                w = [rng.random() + 0.05 for _ in keys]
            else:
                w = [((0.75 + 0.1 * rng.random()) if k in POSITIVE_OUTCOMES
                      else (0.15 + 0.1 * rng.random())) for k in keys]
            tot = sum(w)
            probs[nid] = {k: x / tot for k, x in zip(keys, w)}
    sticky = {}
    for nid, nd in g.nodes.items():
        # sticky carriers model WORKING-SET memory (a conversation/context
        # memory block carried across steps) — never static per-node system-
        # prompt sections (closure resources each step pulls fresh) and never
        # multi-kilobyte docs (a 4.6k-token doc sticky-carried for 2 steps
        # inflates the REQUIRED set itself: measured, one framework sample's
        # savings fell to 52.8% with 93.2% of it honest core — the subject
        # demanded the doc everywhere, not the engine holding waste).
        pool = [a for a in nd.assets if asset_kind_full(a) == "memory_block"]
        if pool and rng.random() < sticky_p:
            sticky[nid] = [(rng.choice(pool), 2)]
    write_assets = {nid: sorted(nd.writes) for nid, nd in g.nodes.items()
                    if nd.writes}
    writes = {nid: [(a, rng.uniform(0.7, 1.0)) for a in assets_]
              for nid, assets_ in write_assets.items()}
    pool = [a for a, aset in g.assets.items()
            if aset.kind in ("doc", "api", "memory_block")]
    hub_like = g.entry == "hub"
    undeclared_p = (rng.uniform(0.10, 0.18) if hub_like
                    else rng.uniform(0.03, undeclared_cap))
    shapes = tuple(rng.sample(("id", "query", "batch", "text", "none"),
                              rng.randint(2, 4)))
    return Behavior(
        entry=g.entry, probs=probs, arg_shapes=shapes,
        undeclared_p=undeclared_p if pool else 0.0,
        undeclared_pool=tuple(rng.sample(pool, min(len(pool), 3)))
        if pool else (),
        sticky=sticky, writes=writes, tool_ms=industry["tool_ms"],
        min_len=min_len, max_len=max_len,
        restart_p=rng.uniform(0.5, 0.7),
    )


def sys_prompt_assets(name: str, sections: dict[str, list[str]]) -> dict:
    """Per-section system-prompt asset ids + per-node assignment.
    sections: {section_name: [node_ids that need it]} — role/universal
    sections list every node; conditional ones list only their consumers."""
    return {f"sys:{name}:{s}": list(nodes) for s, nodes in sections.items()}


# The full system prompt an enterprise agent SHIPS (same 10-section model as
# subjects.gen_unseen): the whole prompt travels with the agent; each step
# slices only the sections it needs. Sections no node references stay
# resident-in-prompt and are never injected — real slicing headroom.
SYS_SECTIONS_FULL = ["role", "scope", "tools_policy", "compliance",
                     "escalation", "data_handling", "output_format",
                     "examples", "guardrails", "state_rules"]


def full_sysprompt() -> dict:
    """extra_assets map carrying the whole shipped system prompt."""
    return {f"prompt:{s}": "prompt" for s in SYS_SECTIONS_FULL}
