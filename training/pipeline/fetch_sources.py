"""Fetch REAL scraped material into training/data/raw/ with provenance.

Every source below was probed 2026-11-14 (HTTP 200, format inspected) before
this parser was written. Nothing is invented: if a fetch fails or a parser
finds zero tools, the script FAILS LOUDLY for that source — it never writes
an empty file that would later pose as real material.

Sources (license recorded per file):
  mcp_fetch       modelcontextprotocol/servers src/fetch README   (MIT)
  mcp_memory      modelcontextprotocol/servers src/memory README  (MIT)
  tau2_retail     sierra-research/tau2-bench retail tools.py      (MIT)
  tau2_airline    sierra-research/tau2-bench airline tools.py     (MIT)
  tau2_telecom    sierra-research/tau2-bench telecom tools.py     (MIT)
  lovable_tools   x1xhlol collection Lovable/Agent Tools.json     (GPLv3
                  collection; real published tool schemas)
  sysprompt_devin     x1xhlol collection Devin AI/Prompt.txt      (GPLv3)
  sysprompt_lovable   x1xhlol collection Lovable/Agent Prompt.txt (GPLv3)
  sysprompt_windsurf  x1xhlol collection Windsurf/Prompt Wave 11 (GPLv3)

mcp_everything was evaluated and SKIPPED on purpose: its own README calls it
a protocol test server ("not intended to be a useful server") — low-signal
tool schemas would dilute the real mix.

Legacy sources (mcp_filesystem, mcp_git, error_reports) stay in
training/sources_real/ — they are imported into the raw registry as-is so
ONE registry (data/raw/manifest.json) describes every real source.
"""
from __future__ import annotations

import ast
import datetime
import json
import re
import sys
from pathlib import Path

import httpx

TRAINING = Path(__file__).resolve().parent.parent
RAW_DIR = TRAINING / "data" / "raw"
LEGACY_DIR = TRAINING / "sources_real"

TODAY = datetime.date.today().isoformat()

MCP_BASE = ("https://raw.githubusercontent.com/modelcontextprotocol/"
            "servers/main/src")
TAU2_BASE = ("https://raw.githubusercontent.com/sierra-research/tau2-bench/"
             "main/src/tau2/domains")
X1 = ("https://raw.githubusercontent.com/x1xhlol/"
      "system-prompts-and-models-of-ai-tools/main")

SOURCES: list[dict] = [
    {"name": "mcp_fetch", "kind": "mcp_readme",
     "url": f"{MCP_BASE}/fetch/README.md",
     "source": "modelcontextprotocol/servers — src/fetch", "license": "MIT"},
    {"name": "mcp_memory", "kind": "mcp_memory_readme",
     "url": f"{MCP_BASE}/memory/README.md",
     "source": "modelcontextprotocol/servers — src/memory",
     "license": "MIT"},
    {"name": "tau2_retail", "kind": "tau2_tools",
     "url": f"{TAU2_BASE}/retail/tools.py",
     "source": "sierra-research/tau2-bench — retail domain toolkit",
     "license": "MIT"},
    {"name": "tau2_airline", "kind": "tau2_tools",
     "url": f"{TAU2_BASE}/airline/tools.py",
     "source": "sierra-research/tau2-bench — airline domain toolkit",
     "license": "MIT"},
    {"name": "tau2_telecom", "kind": "tau2_tools",
     "url": f"{TAU2_BASE}/telecom/tools.py",
     "source": "sierra-research/tau2-bench — telecom domain toolkit",
     "license": "MIT"},
    {"name": "lovable_tools", "kind": "lovable_tools",
     "url": f"{X1}/Lovable/Agent%20Tools.json",
     "source": "x1xhlol/system-prompts-and-models-of-ai-tools — Lovable",
     "license": "GPLv3 (collection); real published tool schemas"},
    {"name": "sysprompt_devin", "kind": "system_prompt",
     "url": f"{X1}/Devin%20AI/Prompt.txt",
     "source": "x1xhlol/system-prompts-and-models-of-ai-tools — Devin AI",
     "license": "GPLv3 (collection); real published prompt"},
    {"name": "sysprompt_lovable", "kind": "system_prompt",
     "url": f"{X1}/Lovable/Agent%20Prompt.txt",
     "source": "x1xhlol/system-prompts-and-models-of-ai-tools — Lovable",
     "license": "GPLv3 (collection); real published prompt"},
    {"name": "sysprompt_windsurf", "kind": "system_prompt",
     "url": f"{X1}/Windsurf/Prompt%20Wave%2011.txt",
     "source": "x1xhlol/system-prompts-and-models-of-ai-tools — Windsurf",
     "license": "GPLv3 (collection); real published prompt"},
]


def _get(url: str) -> str:
    r = httpx.get(url, timeout=30.0, follow_redirects=True,
                  headers={"User-Agent": "jit-training-fetch/1.0"})
    r.raise_for_status()
    return r.text


# ------------------------------------------------------------ parsers
def _parse_mcp_readme(text: str) -> list[dict]:
    """`- `name` - description` + indented `- `param` (type, req): desc`."""
    tools: list[dict] = []
    cur: dict | None = None
    for line in text.splitlines():
        m = re.match(r"^- `([A-Za-z0-9_]+)` - (.+)$", line.strip()) \
            if line.startswith("- ") else None
        if m:
            if cur:
                tools.append(cur)
            cur = {"name": m.group(1), "description": m.group(2).strip(),
                   "params": []}
            continue
        if cur is not None and line.startswith("    - "):
            pm = re.match(
                r"^\s+- `([A-Za-z0-9_]+)` \(([a-z]+), "
                r"(required|optional)\): (.+)$", line)
            if pm:
                cur["params"].append({
                    "name": pm.group(1), "type": pm.group(2),
                    "required": pm.group(3) == "required",
                    "description": pm.group(4).strip()})
    if cur:
        tools.append(cur)
    return tools


def _parse_mcp_memory_readme(text: str) -> list[dict]:
    """`- **name**` + `  - description` + `  - Input: ...` nested bullets."""
    tools: list[dict] = []
    cur: dict | None = None
    depth_desc: list[str] = []
    for line in text.splitlines():
        tm = re.match(r"^- \*\*([A-Za-z0-9_]+)\*\*$", line)
        if tm:
            if cur:
                cur["description"] = " ".join(depth_desc).strip()
                tools.append(cur)
            cur = {"name": tm.group(1), "description": "", "params": []}
            depth_desc = []
            continue
        if cur is not None:
            dm = re.match(r"^  - (.+)$", line)
            if dm and not dm.group(1).startswith("Input:"):
                depth_desc.append(dm.group(1).strip())
            pm = re.match(r"^      - `([A-Za-z0-9_]+)` "
                          r"\(([^)]+)\): (.+)$", line)
            if pm:
                ptype = pm.group(2)
                cur["params"].append({
                    "name": pm.group(1), "type": ptype,
                    "required": True,
                    "description": pm.group(3).strip()})
    if cur:
        cur["description"] = " ".join(depth_desc).strip()
        tools.append(cur)
    return tools


def _parse_tau2_tools(text: str) -> list[dict]:
    """tau2 domain toolkit: public methods, docstring + Args:, via ast."""
    tree = ast.parse(text)
    tools: list[dict] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if item.name.startswith("_") or item.name in (
                    "__init__", "get_tools"):
                continue
            doc = ast.get_docstring(item) or ""
            desc = doc.split("\n\nArgs:")[0].split("\n\nReturns:")[0]
            desc = re.sub(r"\s+", " ", desc).strip()
            params = []
            args = item.args
            names = [a.arg for a in args.args]
            # drop self/cls
            for a, name in zip(args.args, names):
                if name in ("self", "cls") or a.annotation is None:
                    continue
                params.append({
                    "name": name,
                    "type": ast.unparse(a.annotation).replace(" | ", " or ")
                            .strip(),
                    "required": True,
                    "description": ""})
            # fill descriptions from the Args: section
            m = re.search(r"\n\s*Args:\n(.*?)(\n\s*(Returns|Raises):|\Z)",
                          doc, re.S)
            if m:
                for am in re.finditer(
                        r"^(\w+): (.+?)(?=\n\s+\w+: |\Z)", m.group(1).strip(),
                        re.S | re.M):
                    for p in params:
                        if p["name"] == am.group(1):
                            p["description"] = re.sub(r"\s+", " ",
                                                      am.group(2)).strip()
            tools.append({"name": item.name, "description": desc,
                          "params": params})
    return tools


def _parse_lovable_tools(text: str) -> list[dict]:
    """JSON object of tool schemas; the file may carry stray markdown
    fences before/after the JSON (observed 2026-11-14: trailing ``` line).
    Isolate the outermost JSON object by brace matching, never by fence
    stripping."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth = 0
    end = -1
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        raise ValueError("unbalanced JSON object")
    data = json.loads(text[start:end])
    tools = []
    for name, spec in data.items():
        params = []
        props = (spec.get("parameters") or {}).get("properties") or {}
        required = set((spec.get("parameters") or {}).get("required") or [])
        for pname, pspec in props.items():
            params.append({
                "name": pname,
                "type": str(pspec.get("type", "string")),
                "required": pname in required,
                "description": str(pspec.get("example", ""))[:200]})
        tools.append({"name": name,
                      "description": str(spec.get("description", "")).strip(),
                      "params": params})
    return tools


def _parse_system_prompt(text: str) -> list[dict]:
    """Slice a real system prompt into numbered [P] blocks (sections).

    Heading-first; a heading-less prompt (observed: Devin) or an oversized
    section is further split by paragraph groups so no block exceeds
    ~1200 chars. Blocks keep verbatim text (whitespace-normalized on
    compare, never edited) — the grounding audit later requires
    byte-honest blocks.
    """
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_title = "preamble"
    cur: list[str] = []

    def flush():
        if any(ln.strip() for ln in cur):
            sections.append((cur_title, list(cur)))

    for ln in lines:
        hm = re.match(r"^(#{1,3})\s+(.*)$", ln)
        nm = re.match(r"^(\d+)[.)]\s+(.*)$", ln) if len(ln) < 90 else None
        if hm or nm:
            flush()
            cur = []
            cur_title = (hm.group(2) if hm else nm.group(2)).strip()[:80]
        cur.append(ln)
    flush()

    # second pass: split oversized sections into paragraph-group chunks
    blocks: list[dict] = []
    for title, sec_lines in sections:
        paras: list[str] = []
        buf: list[str] = []
        for ln in sec_lines:
            if ln.strip():
                buf.append(ln)
            elif buf:
                paras.append("\n".join(buf).strip())
                buf = []
        if buf:
            paras.append("\n".join(buf).strip())
        chunk: list[str] = []
        chunk_len = 0
        part = 1
        for p in [p for p in paras if len(p) > 20]:
            if chunk and chunk_len + len(p) > 1200:
                blocks.append({"title": f"{title} [{part}]",
                               "text": "\n\n".join(chunk)[:1200]})
                chunk, chunk_len, part = [], 0, part + 1
            chunk.append(p)
            chunk_len += len(p) + 2
        if chunk:
            label = f"{title} [{part}]" if part > 1 else title
            body = "\n\n".join(chunk).strip()
            if len(body) > 40:
                blocks.append({"title": label, "text": body[:1200]})
    for i, b in enumerate(blocks, start=1):
        b["id"] = f"P{i}"
    return blocks


PARSERS = {
    "mcp_readme": _parse_mcp_readme,
    "mcp_memory_readme": _parse_mcp_memory_readme,
    "tau2_tools": _parse_tau2_tools,
    "lovable_tools": _parse_lovable_tools,
    "system_prompt": _parse_system_prompt,
}


def fetch_all(force: bool = False) -> dict:
    """Fetch every source, parse, write data/raw/<name>.json + manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    failures = []
    for spec_src in SOURCES:
        name = spec_src["name"]
        path = RAW_DIR / f"{name}.json"
        if path.exists() and not force:
            out[name] = "cached"
            continue
        try:
            text = _get(spec_src["url"])
            parsed = PARSERS[spec_src["kind"]](text)
            if not parsed:
                raise ValueError(f"parser found zero entries for {name}")
            payload = {
                "source": spec_src["source"], "url": spec_src["url"],
                "license": spec_src["license"], "fetched": TODAY,
                "kind": spec_src["kind"],
                "raw_sha256": __import__("hashlib").sha256(
                    text.encode()).hexdigest(),
                "tools": parsed if spec_src["kind"] != "system_prompt" else [],
                "blocks": parsed if spec_src["kind"] == "system_prompt" else [],
            }
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
            out[name] = f"fetched ({len(parsed)} entries)"
        except Exception as e:               # noqa: BLE001 - report, never fake
            failures.append(f"{name}: {e}")
            out[name] = f"FAILED: {e}"
    # legacy sources enter the registry unchanged (already provenance-stamped)
    for legacy in ("mcp_filesystem", "mcp_git", "error_reports"):
        src = LEGACY_DIR / f"{legacy}.json"
        if src.exists():
            out[legacy] = "legacy (sources_real/, provenance inside)"
    _write_manifest()
    if failures:
        print("FETCH FAILURES (nothing written for these):")
        for f in failures:
            print("  -", f)
    return out


def _write_manifest() -> None:
    """One registry of every real source on disk (raw/ + legacy)."""
    manifest = {"generated": TODAY, "sources": {}}
    for p in sorted(RAW_DIR.glob("*.json")):
        if p.name == "manifest.json":
            continue
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        manifest["sources"][p.stem] = {
            "kind": d.get("kind"), "source": d.get("source"),
            "url": d.get("url"), "license": d.get("license"),
            "fetched": d.get("fetched"),
            "n_tools": len(d.get("tools", [])),
            "n_blocks": len(d.get("blocks", [])),
            "raw_sha256": d.get("raw_sha256", ""),
            "location": f"data/raw/{p.name}"}
    for legacy in ("mcp_filesystem", "mcp_git", "error_reports"):
        src = LEGACY_DIR / f"{legacy}.json"
        if not src.exists():
            continue
        d = json.loads(src.read_text())
        entry = {"kind": "legacy", "source": d.get("source", "multiple"),
                 "url": d.get("url", "multiple"),
                 "license": d.get("license", "public issue tracker content"),
                 "fetched": d.get("fetched", ""),
                 "location": f"sources_real/{legacy}.json"}
        if "tools" in d:
            entry["n_tools"] = len(d["tools"])
        else:
            entry["n_reports"] = len(d.get("reports", []))
        manifest["sources"][legacy] = entry
    (RAW_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    force = "--force" in sys.argv
    res = fetch_all(force=force)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not any(v.startswith("FAILED") for v in res.values()) else 1)
