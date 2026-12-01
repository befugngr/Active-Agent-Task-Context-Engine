"""Real scraped material -> engine catalog items + error pools + personas.

Loads real material with provenance:
  - training/data/raw/*.json   (fetched 2026-11-14 by pipeline/fetch_sources.py:
     mcp fetch/memory, tau2 retail/airline/telecom, lovable tools,
     devin/lovable/windsurf system-prompt [P] blocks)
  - training/sources_real/*.json (fetched 2026-11-13: mcp filesystem/git,
     error reports)

Exposes:
  - real_tool_items(toolset, split) -> CatalogItem list (real names,
    descriptions, schemas as content — exactly what FETCH would deliver)
  - real_error_pool(split)        -> (repo, id, title) tuples, split by repo
  - real_persona_blocks(split)    -> (name, description, content) tuples
    from real system-prompt [P] blocks (split-disjoint by source file)

The holdout rules (spec.HOLDOUT_TOOLSETS, spec.PERSONA_SOURCES,
spec.TRAIN_TOOLSETS) are enforced HERE at the loader boundary: a held-out
source cannot even be loaded for a train-context call.
"""
from __future__ import annotations

import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compiler import CatalogItem  # noqa: E402
from . import spec  # noqa: E402

REAL_DIR = Path(__file__).resolve().parent / "sources_real"
RAW_DIR = spec.DATA_RAW


def _load(name: str) -> dict:
    """Load a real source from raw/ (new) or sources_real/ (legacy)."""
    raw = RAW_DIR / f"{name}.json"
    if raw.exists():
        return json.loads(raw.read_text())
    return json.loads((REAL_DIR / f"{name}.json").read_text())


def _schema_text(params: list[dict]) -> str:
    if not params:
        return "no parameters"
    lines = []
    for p in params:
        req = "required" if p.get("required") else "optional"
        lines.append(f"  - {p['name']} ({p['type']}, {req}): "
                     f"{p.get('description', '')}")
    return "parameters:\n" + "\n".join(lines)


def real_tool_items(toolset: str, split: str) -> list[CatalogItem]:
    """Real tool schemas as catalog items. Enforces the toolset holdouts:
    held-out toolsets are eval-only; unknown-to-train toolsets never load
    for train even if someone edits the caller."""
    if split == "train":
        if toolset in spec.HOLDOUT_TOOLSETS:
            raise ValueError(
                f"toolset {toolset!r} is held out for eval — never in train")
        if toolset not in spec.TRAIN_TOOLSETS:
            raise ValueError(
                f"toolset {toolset!r} is not in spec.TRAIN_TOOLSETS — "
                f"train may only use whitelisted real sources")
    elif toolset not in (spec.HOLDOUT_TOOLSETS + spec.TRAIN_TOOLSETS):
        raise ValueError(f"unknown toolset {toolset!r}")
    data = _load(toolset)
    items = []
    for i, t in enumerate(data["tools"], start=1):
        content = (f"# tool: {t['name']}\n{t['description']}\n"
                   f"{_schema_text(t['params'])}\nsource: {data['source']} "
                   f"({data['license']})")
        items.append(CatalogItem(
            id=f"T{i}", kind="tool", name=t["name"],
            description=t["description"],
            tokens=max(1, len(content) // 4), content=content))
    return items


def real_persona_blocks(split: str) -> list[tuple[str, str, str]]:
    """Real system-prompt [P] blocks as (name, description, content) for
    use as developer memory blocks. Split-disjoint by source file."""
    names = spec.PERSONA_SOURCES.get(split, [])
    out: list[tuple[str, str, str]] = []
    for src in names:
        data = _load(src)
        for b in data.get("blocks", []):
            if len(b["text"]) < 80:
                continue
            out.append((
                f"{src}::{b['id']}",
                f"{src} section: {b['title'][:80]}",
                b["text"]))
    return out


def real_error_pool(split: str) -> list[tuple[str, str, str]]:
    """(repo, report_id, title) tuples for the split's repos only."""
    repos = spec.ERROR_REPORT_SPLIT[split]
    data = _load("error_reports")
    out = []
    for r in data["reports"]:
        if r["repo"] in repos:
            out.append((r["repo"], str(r["id"]), r["title"]))
    return out


def real_error_doc_items(split: str, k: int) -> list[CatalogItem]:
    """Real bug reports as D (doc) items describing known failure modes."""
    pool = real_error_pool(split)
    items = []
    for i, (repo, rid, title) in enumerate(pool[:k], start=1):
        content = (f"# known issue {rid} ({repo})\n{title}\n"
                   f"Tracked publicly in the {repo} issue tracker. Use when "
                   f"diagnosing {repo.split('/')[-1]} failures matching this "
                   f"signature.")
        items.append(CatalogItem(
            id=f"D{i}", kind="doc", name=f"known_issue_{rid}",
            description=f"known {repo} failure mode: {title[:120]}",
            tokens=max(1, len(content) // 4), content=content))
    return items


def source_registry() -> dict:
    """Provenance summary for the dataset card (measured, from files)."""
    out = {}
    manifest = RAW_DIR / "manifest.json"
    if manifest.exists():
        reg = json.loads(manifest.read_text()).get("sources", {})
        out.update(reg)
    # legacy sources if the manifest has not been built yet
    for name in ("mcp_filesystem", "mcp_git", "error_reports"):
        if name in out:
            continue
        d = _load(name)
        if "tools" in d:
            out[name] = {"source": d["source"], "url": d["url"],
                         "license": d["license"], "fetched": d["fetched"],
                         "n_tools": len(d["tools"])}
        else:
            fetched = ", ".join(s["fetched"] for s in d["sources"])
            out[name] = {"sources": d["sources"], "fetched": fetched,
                         "n_reports": len(d["reports"])}
    return out
