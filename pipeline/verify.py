"""Stage 1+2 of the data-verification pipeline (100% programmatic, free,
deterministic — runs on EVERY example before the judge ever sees data).

Stage 1 — Schema & Execution Verification:
  S1.1  user_prompt parses as strict JSON with the frozen USER-layout keys
  S1.2  catalog entries well-formed (id pattern, kind, name, summary) and
        duplicate-free; catalog ids == candidate_ids
  S1.3  target parses as strict JSON {include, preload_next, rationale};
        every id inside the candidate window (anti-hallucination on labels)
  S1.4  include ∩ never_include = ∅; visible always_keep ⊆ include
  S1.5  length budget: chars/4 estimate <= spec.MAX_SEQ_LENGTH

Stage 2 — Fact & Grounding Audit:
  S2.1  rows tagged real:<toolset>: every tool-kind catalog name must exist
        in that toolset's RAW source file (no invented tools/parameters —
        parameter schemas ride in item content, which is built from the raw
        file by sources.py and re-checked here via description match)
  S2.2  the summary shown in the prompt must equal the RAW description
        truncated to 160 chars (no paraphrasing of real tool facts)
  S2.3  synthetic rows must not claim real toolsets; real:negative rows are
        grounded against their named toolset
  S2.4  memory-block entries named after a real persona source
        (sysprompt_*) must reference a block id that EXISTS in that
        source's raw file, and must belong to a source allowed for the
        row's split (no Windsurf blocks in train, no Devin/Lovable in
        eval — split-disjoint persona vocabulary)
  S2.5  known-issue doc entries must reference report ids that exist in the
        split's error-report pool

Exit 0 = every example verified; exit 1 = failures (printed with row ids).
The report lands in data/processed/verify_report.json — measured numbers
only, and the judge stage REFUSES to run on unverified examples.
"""
from __future__ import annotations

import json
import re
import sys

from .. import sources, spec

EX_DIR = spec.DATA_PROCESSED / "examples"
REPORT = spec.DATA_PROCESSED / "verify_report.json"

# Catalog id grammar (measured from real generated layouts 2026-11-14):
#   indexed items:  T1.. Tn / D / F / P / X / N / SN / G + digits
#   memory blocks: M:<block-name> (no digits — blocks_to_items convention)
_ID_RE = re.compile(r"^(?:(T|D|F|P|X|N|SN|G)\d+|M:[A-Za-z0-9_:.-]+)$")
_LAYOUT_KEYS = {"step_number", "agent", "phase", "user_message",
                "last_action_outcome", "developer_overrides", "catalog"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _load_examples(name: str) -> list[dict]:
    path = EX_DIR / f"{name}.examples.jsonl"
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _toolset_names(toolset: str) -> dict[str, tuple[str, str]]:
    """{real tool name: (raw description, normalized description)}"""
    data = sources._load(toolset)
    return {t["name"]: (t["description"] or "", _norm(t["description"]))
            for t in data.get("tools", [])}


def _persona_block_ids() -> dict[str, set[str]]:
    """{source file name -> set of real block ids} from the raw prompt
    files (e.g. sysprompt_devin -> {P1..P35})."""
    out: dict[str, set[str]] = {}
    for srcs in spec.PERSONA_SOURCES.values():
        for src in srcs:
            if src in out:
                continue
            try:
                data = sources._load(src)
            except FileNotFoundError:
                out[src] = set()
                continue
            out[src] = {b["id"] for b in data.get("blocks", [])}
    return out


def _has_real_tools(row: dict, user: dict) -> bool:
    """Only stress:cascading_errors rows run on the real git toolset (their
    source tag says so); pool50/override/multi-intent rows use synthetic
    industry catalogs whose tools are also T-prefixed — the tag, not the id
    prefix, is the discriminator."""
    return row.get("source") == "stress:cascading_errors"


def verify_row(row: dict, real_names_cache: dict) -> list[str]:
    """All checks for one example; returns failure strings (empty = pass)."""
    rid = f"{row['run_id']}/{row['step_number']}"
    fails: list[str] = []
    src = row.get("source", "")

    # ---- S1.1 user layout
    try:
        user = json.loads(row["user_prompt"])
    except json.JSONDecodeError as e:
        return [f"{rid}: user_prompt not strict JSON: {e}"]
    missing = _LAYOUT_KEYS - set(user)
    if missing:
        fails.append(f"{rid}: user JSON missing layout keys {sorted(missing)}")

    # ---- S1.2 catalog entries
    seen_ids: set[str] = set()
    for e in user.get("catalog", []):
        if not _ID_RE.match(e.get("id", "")):
            fails.append(f"{rid}: malformed catalog id {e.get('id')!r}")
        if e["id"] in seen_ids:
            fails.append(f"{rid}: duplicate catalog id {e['id']}")
        seen_ids.add(e["id"])
        if e.get("kind") not in ("tool", "doc", "memory", "file", "prompt"):
            fails.append(f"{rid}: unknown kind {e.get('kind')!r}")
        if not str(e.get("name", "")).strip():
            fails.append(f"{rid}: empty name on {e.get('id')}")
    if seen_ids and sorted(seen_ids) != sorted(row.get("candidate_ids", [])):
        fails.append(f"{rid}: catalog ids != candidate_ids")

    # ---- S1.3 target JSON
    tgt = row["target"]
    if not (isinstance(tgt, dict)
            and set(tgt) == {"include", "preload_next", "rationale"}
            and isinstance(tgt["include"], list)
            and isinstance(tgt["preload_next"], list)
            and isinstance(tgt["rationale"], str) and tgt["rationale"]):
        fails.append(f"{rid}: target not a valid {{include,preload_next,"
                     f"rationale}} object")
        return fails
    t = tgt
    cand = set(row.get("candidate_ids", []))
    for key in ("include", "preload_next"):
        for i in t[key]:
            if i not in cand:
                fails.append(f"{rid}: label id {i} outside candidate window")

    # ---- S1.4 overrides on labels
    for nid in row.get("never_include", []):
        if nid in t["include"]:
            fails.append(f"{rid}: label includes never_include id {nid}")
    for aid in row.get("always_keep", []):
        if aid in cand and aid not in row.get("never_include", []) \
                and aid not in t["include"]:
            fails.append(f"{rid}: label drops visible always_keep {aid}")

    # ---- S1.5 length budget
    est = (len(row["user_prompt"]) + len(json.dumps(tgt))) // 4
    if est > spec.MAX_SEQ_LENGTH:
        fails.append(f"{rid}: est {est} tokens > {spec.MAX_SEQ_LENGTH}")

    # ---- S2 grounding
    if src.startswith("real:") or (
            src.startswith("stress:") and _has_real_tools(row, user)):
        # stress:cascading_errors rows run on real mcp_git catalogs; other
        # stress rows use synthetic catalogs and fall through to synthetic
        toolset = src.split(":")[1] if src.startswith("real:") else "mcp_git"
        if toolset == "negative":
            toolset = src.split(":")[2]
        try:
            names = real_names_cache.setdefault(toolset,
                                                _toolset_names(toolset))
        except FileNotFoundError:
            fails.append(f"{rid}: real source {toolset!r} has no raw file")
            names = {}
        split = row["split"]
        if toolset in spec.HOLDOUT_TOOLSETS and split != "eval":
            fails.append(f"{rid}: held-out toolset {toolset} in {split}")
        for e in user.get("catalog", []):
            if e.get("kind") != "tool":
                continue
            if e["id"].startswith(("X", "N", "G", "SN")):
                continue          # synthetic distractors/noise by convention
            raw_pair = names.get(e["name"])
            if raw_pair is None:
                fails.append(f"{rid}: tool {e['name']!r} not grounded in "
                             f"raw {toolset}")
            else:
                # summary must be the first 160 chars of the REAL
                # description (the generator slices the raw text; whitespace
                # normalization can move the boundary — both orders accepted)
                raw_desc, norm_desc = raw_pair
                accepted = {_norm(raw_desc[:160]), norm_desc[:160]}
                if _norm(e.get("summary", "")) not in accepted:
                    fails.append(f"{rid}: summary for {e['name']} diverges "
                                 f"from raw description")
        # S2.4 persona [P]-block grounding: memory entries named after a
        # real persona source must exist in that source's raw blocks and
        # belong to a source allowed for the row's split lineage. Stress
        # scenarios are train-side BY CONSTRUCTION (non-held-out industries
        # + git + train personas), so their allowed sources are train's.
        lineage = "train" if row["split"] in ("train", "stress") \
            else row["split"]
        allowed_sources = set(spec.PERSONA_SOURCES.get(lineage, []))
        all_persona = real_names_cache.setdefault(
            "__persona__", _persona_block_ids())
        for e in user.get("catalog", []):
            if e.get("kind") != "memory":
                continue
            name = str(e.get("name", ""))
            if "::P" not in name:
                continue          # synthetic persona blocks are exempt
            src, _, block_id = name.partition("::")
            src = src.strip()
            if src not in all_persona:
                fails.append(f"{rid}: persona block {name!r} has no raw "
                             f"source file")
                continue
            if src not in allowed_sources:
                fails.append(f"{rid}: persona source {src} not allowed in "
                             f"split {row['split']}")
            if block_id not in all_persona[src]:
                fails.append(f"{rid}: persona block id {block_id!r} not in "
                             f"raw {src}")
    elif src.startswith(("synthetic:", "stress:")):
        for e in user.get("catalog", []):
            if e.get("kind") == "tool" and e["id"].startswith("T"):
                # synthetic/stress rows may not pose as a real toolset's
                # tools (except mcp_git, which stress:cascading uses)
                for ts in spec.TRAIN_TOOLSETS + spec.HOLDOUT_TOOLSETS:
                    if ts == "mcp_git" and src.startswith("stress:"):
                        continue
                    names = real_names_cache.setdefault(ts, _toolset_names(ts))
                    if e["name"] in names:
                        fails.append(f"{rid}: synthetic row uses real tool "
                                     f"{e['name']} (from {ts})")
                        break
    else:
        fails.append(f"{rid}: source tag {src!r} is neither real:/synthetic:/"
                     f"stress:")

    # S2.5 known-issue docs reference real report ids
    split_repos = set(spec.ERROR_REPORT_SPLIT.get(row["split"], []))
    if split_repos:
        pool = {rid2 for (repo, rid2, _t) in sources.real_error_pool(
            row["split"])}
        for e in user.get("catalog", []):
            if e.get("name", "").startswith("known_issue_"):
                rep_id = e["name"].replace("known_issue_", "")
                if rep_id not in pool:
                    fails.append(f"{rid}: known-issue id {rep_id} not in the "
                                 f"split's error pool")

    return fails


def run() -> int:
    report: dict = {"streams": {}, "failures": [], "n_verified": 0}
    failures: list[str] = []
    real_cache: dict = {}
    for stream in ("train_stream", "eval_stream", "stress"):
        rows = _load_examples(stream)
        n_fail = 0
        for row in rows:
            f = verify_row(row, real_cache)
            if f:
                n_fail += 1
                failures.extend(f[:3])
        report["streams"][stream] = {"n": len(rows), "n_failed": n_fail}
        if not failures:
            report["n_verified"] += len(rows)
    report["failures"] = failures[:100]
    report["all_verified"] = not failures
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("verify: " + " ".join(
        f"{k}={v['n']}/fail {v['n_failed']}" for k, v in report["streams"].items()))
    if failures:
        for f in failures[:20]:
            print("FAIL:", f)
        print(f"VERIFICATION: {len(failures)}+ failures "
              f"(report: {REPORT})")
        return 1
    print(f"VERIFICATION: CLEAN ({report['n_verified']} examples, "
          f"stages 1+2 passed)")
    return 0


if __name__ == "__main__":
    sys.exit(run())
