"""T2 routing prompt contract — versioned, shared by every backend.

The SAME prompt must be used by (a) the live hosted fallback
(model/backends.py), (b) the user's future fine-tuned 3B model, and (c) the
training data farm (model/train/) — so the fine-tune optimizes exactly what
serving sends. Any prompt change bumps PROMPT_VERSION and regenerates the
farm corpus.
"""
from __future__ import annotations

import json

PROMPT_VERSION = 1

ROUTER_SYSTEM = (
    "You are the context router of a JIT (just-in-time) memory system for an "
    "AI agent runtime. The agent has just executed a workflow step. Given the "
    "agent's recent steps and the CANDIDATE next steps (each with the asset "
    "kinds it would need), predict which step the agent will take next. "
    "Return ONLY a JSON array of candidate ids ordered best-first, e.g. "
    '["verify","escalate"]. '
    "Use only the provided candidate ids. Prefer a short list (1-3 ids) with "
    "the most likely first. No prose, no explanation."
)


def build_router_messages(ctx: dict, candidate_meta: dict | None = None) -> list:
    """ctx: engine.ports.T2Router ctx (tenant, n1, n0, shape, outcome,
    candidates). candidate_meta: optional {node: {"kinds": [...], "atomic":
    bool, "assets": [ids]}} — richer per-candidate info when the caller has
    the graph (asset NAMES are tenant-local; kinds are privacy-safe)."""
    meta_all = candidate_meta or ctx.get("candidate_meta") or {}
    cands = []
    for cid in ctx.get("candidates", []):
        meta = meta_all.get(cid, {})
        c = {"id": cid}
        if meta.get("kinds"):
            c["needs_kinds"] = meta["kinds"]
        if meta.get("assets"):
            c["needs_assets"] = meta["assets"]
        if meta.get("atomic"):
            c["atomic"] = True
        cands.append(c)
    prev = []
    if ctx.get("n1"):
        prev.append({"node": ctx["n1"]})
    if ctx.get("n0"):
        prev.append({"node": ctx["n0"],
                     "arg_shape": ctx.get("shape"),
                     "outcome": ctx.get("outcome")})
    user = json.dumps({"previous_steps": prev, "candidates": cands})
    return [
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user", "content": user},
    ]


def parse_ranking(text: str, valid_ids, k: int = 3) -> list | None:
    """Robustly extract a best-first ranking from model output.
    Returns [(id, p)] with p descending in (0, 1], or None on any failure
    (fail-safe abstain). Hard-validated against valid_ids — the router can
    never inject an off-graph node."""
    if not text:
        return None
    try:
        i, j = text.find("["), text.rfind("]")
        if i < 0 or j <= i:
            return None
        arr = json.loads(text[i:j + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(arr, list) or not arr:
        return None
    valid = set(valid_ids)
    seen, picks = set(), []
    for x in arr:
        cid = x[0] if isinstance(x, list) and x else x
        if isinstance(cid, str) and cid in valid and cid not in seen:
            seen.add(cid)
            picks.append(cid)
        if len(picks) >= k:
            break
    if not picks:
        return None
    n = len(picks)
    return [(cid, round((n - i) / n, 3)) for i, cid in enumerate(picks)]
