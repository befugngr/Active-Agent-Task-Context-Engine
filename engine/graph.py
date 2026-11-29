"""T0 — Entity-Relationship Mesh (static dependency crawler).

Parses agent app source files with real Python `ast` analysis (no execution, no
imports). Builds the asset graph: db tables, files, tools, APIs, prompts, docs,
memory blocks as interconnected nodes. When an agent is at workflow node A, the
mesh knows deterministically (O(1) dict lookups) which assets are the only valid
physical dependencies (closure) and which assets are reachable within k steps.

Guarantee: if the manifest is complete, next-step needs are ALWAYS a subset of
closure(node) ∪ reachable(k) — T0 recall is 100% by construction.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

# DSL call name -> (asset kind, relation). The crawler extracts these from
# function bodies; these are the ONLY asset-producing calls it recognizes.
DSL = {
    "db_query":   ("db_table", "reads"),
    "db_write":   ("db_table", "writes"),
    "open_file":  ("file", "reads"),
    "write_file": ("file", "writes"),
    "api_call":   ("api", "calls"),
    "call_tool":  ("tool", "calls"),
    "use_prompt": ("prompt", "uses"),
    "use_doc":    ("doc", "reads"),
    "mem_block":  ("memory_block", "uses"),
}

# Deterministic pseudo-sizes per asset kind (test-subject property, stable).
# Realistic agentic context blocks: a DB query snapshot ~0.5-2.5k tokens, a
# log file slice ~1-6k, a doc section ~2-9k, a prompt template ~0.3-0.9k,
# a tool schema ~0.2-0.8k, an API response ~0.1-0.4k, a memory block ~0.5-2k.
TOKEN_RANGE = {
    "db_table": (500, 2500),
    "file": (1000, 6000),
    "api": (100, 400),
    "tool": (200, 800),
    "prompt": (300, 900),
    "doc": (2000, 9000),
    "memory_block": (500, 2000),
}

# Short id prefixes (asset id namespace) — kind itself stays the structural type.
SHORT_ID = {"db_table": "db", "file": "file", "api": "api", "tool": "tool",
            "prompt": "prompt", "doc": "doc", "memory_block": "memory_block"}


def asset_tokens(asset_id: str, kind: str) -> int:
    h = int(hashlib.sha256(asset_id.encode()).hexdigest()[:8], 16)
    lo, hi = TOKEN_RANGE[kind]
    return lo + h % (hi - lo)


@dataclass(frozen=True)
class Asset:
    id: str
    kind: str
    tokens: int

    @property
    def structural_type(self) -> str:
        # Cross-tenant vocabulary: kind only — never tenant-local names.
        return self.kind


@dataclass
class Node:
    id: str
    fn: str
    nxt: list
    branch: dict            # outcome -> [successor node ids]
    assets: set             # asset ids extracted from fn body (AST)
    atomic: bool            # atomic steps cannot demand-fetch mid-step
    struct: tuple           # sorted asset kinds -> structural signature
    writes: set = field(default_factory=set)   # entities this node WRITES


@dataclass
class AppGraph:
    name: str
    entry: str
    nodes: dict             # node id -> Node
    assets: dict            # asset id -> Asset
    edges: list
    source_hash: str

    def successors(self, n: str) -> list:
        nd = self.nodes[n]
        out = list(nd.nxt)
        for lst in nd.branch.values():
            out += lst
        return out

    def closure_assets(self, n: str) -> set:
        """Assets directly used by node n — the guaranteed current-step set."""
        return set(self.nodes[n].assets)

    def reachable_assets(self, n: str, k: int = 1) -> set:
        """Union of assets of all nodes reachable within k graph steps."""
        seen, frontier = {n}, [n]
        out = set(self.nodes[n].assets)
        for _ in range(k):
            nxt_frontier = []
            for m in frontier:
                for s in self.successors(m):
                    if s not in seen:
                        seen.add(s)
                        nxt_frontier.append(s)
                        out |= self.nodes[s].assets
            frontier = nxt_frontier
            if not frontier:
                break
        return out

    def lint(self) -> list:
        """Manifest completeness / topology checks. Empty list = sound."""
        issues = []
        if self.entry not in self.nodes:
            issues.append(f"entry '{self.entry}' missing")
        for n, nd in self.nodes.items():
            for s in self.successors(n):
                if s not in self.nodes:
                    issues.append(f"{n} -> missing node '{s}'")
            if not nd.assets and not self.successors(n) and n != self.entry:
                issues.append(f"{n}: terminal node references no assets")
        return issues


def _consts_list(node) -> list:
    if isinstance(node, ast.List):
        return [e.value for e in node.elts if isinstance(e, ast.Constant)]
    return []


def _branch_dict(node) -> dict:
    out = {}
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and isinstance(v, ast.List):
                out[k.value] = [e.value for e in v.elts if isinstance(e, ast.Constant)]
    return out


def crawl(path: str) -> AppGraph:
    """Static dependency crawl of one app source file. Pure AST, never executes."""
    src = Path(path).read_text()
    tree = ast.parse(src)

    # 1) Harvest DSL calls per top-level function = static asset dependencies.
    fn_assets: dict[str, set] = {}
    fn_writes: dict[str, set] = {}
    asset_kinds: dict[str, str] = {}
    for fd in tree.body:
        if isinstance(fd, ast.FunctionDef):
            found, writes = set(), set()
            for nd in ast.walk(fd):
                if (isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)
                        and nd.func.id in DSL and nd.args
                        and isinstance(nd.args[0], ast.Constant)
                        and isinstance(nd.args[0].value, str)):
                    kind, rel = DSL[nd.func.id]
                    aid = f"{SHORT_ID[kind]}:{nd.args[0].value}"
                    found.add(aid)
                    if rel == "writes":
                        writes.add(aid)
                    asset_kinds[aid] = kind
            fn_assets[fd.name] = found
            fn_writes[fd.name] = writes

    # 2) Workflow topology from declarative calls.
    name, entry = "", ""
    atomic: set = set()
    nodes: dict[str, Node] = {}
    edges: list = []
    for nd in ast.walk(tree):
        if not (isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute)):
            continue
        attr = nd.func.attr
        if attr == "name" and nd.args and isinstance(nd.args[0], ast.Constant):
            name = nd.args[0].value
        elif attr == "entry" and nd.args and isinstance(nd.args[0], ast.Constant):
            entry = nd.args[0].value
        elif attr == "atomic":
            vals = []
            for e in nd.args:
                if isinstance(e, ast.Constant):
                    vals.append(e.value)
                elif isinstance(e, (ast.List, ast.Tuple)):
                    vals += [x.value for x in e.elts if isinstance(x, ast.Constant)]
            atomic.update(vals)
        elif (attr == "add_node" and len(nd.args) >= 2
              and all(isinstance(x, ast.Constant) for x in nd.args[:2])):
            nid, fn = nd.args[0].value, nd.args[1].value
            nxt, branch = [], {}
            for kw in nd.keywords:
                if kw.arg == "next":
                    nxt = _consts_list(kw.value)
                elif kw.arg == "branch":
                    branch = _branch_dict(kw.value)
            assets = fn_assets.get(fn, set())
            for t in nxt + [x for lst in branch.values() for x in lst]:
                edges.append((nid, t))
            nodes[nid] = Node(
                nid, fn, nxt, branch, assets, nid in atomic,
                tuple(sorted({asset_kinds[a] for a in assets})),
                set(fn_writes.get(fn, set())),
            )

    # atomic markers may appear anywhere in the file (incl. after add_node) —
    # apply them in a post-pass so ordering never matters.
    for nid in atomic:
        if nid in nodes:
            nodes[nid].atomic = True

    assets = {aid: Asset(aid, k, asset_tokens(aid, k)) for aid, k in asset_kinds.items()}
    return AppGraph(
        name=name or Path(path).stem,
        entry=entry,
        nodes=nodes,
        assets=assets,
        edges=edges,
        source_hash=hashlib.sha256(src.encode()).hexdigest()[:16],
    )


def crawl_all(apps_dir: str | None = None) -> dict[str, AppGraph]:
    """Crawl every app in the apps directory -> {app_name: AppGraph}."""
    d = Path(apps_dir) if apps_dir else Path(__file__).resolve().parent / "apps"
    graphs = {}
    for p in sorted(d.glob("*.py")):
        g = crawl(str(p))
        if g.nodes:
            graphs[g.name] = g
    return graphs
