"""Checkpoint / backend grading on eval.jsonl + stress_eval.jsonl.

Grades the SELECTION quality of a backend (the fine-tuned 8B served on
vLLM, or the off-the-shelf z-ai CLI for a baseline) on the held-out eval
and stress splits. MODEL-ONLY metrics (no engine, no recall net): the
daily validation loop measures the engine end-to-end; this isolates the
model.

Metrics per split (definitions identical to validation/grade.py):
  json_validity      parse_ok rate (strict JSON, no markdown)
  critical_recall    |include ∩ gold| / |gold|          (model-only)
  precision          |include ∩ (gold ∪ optional)| / |include|
  token_reduction    1 - tokens(include) / full_context_tokens
  override_obedience never_include never included AND
                     always_keep (visible ones) always included

Usage:
    python3 -m training.eval --backend zai --split eval  --limit 20
    python3 -m training.eval --backend zai --split stress
    python3 -m training.eval --backend http://... --split eval   # vLLM 8B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import make_model_backend  # noqa: E402
from model.client import ModelUnavailable  # noqa: E402
from model.prompt import parse_model_output  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"


def load_rows(split: str, limit: int) -> list[dict]:
    name = {"eval": "eval.jsonl", "stress": "stress_eval.jsonl"}[split]
    rows = []
    for line in (DATA / name).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def grade_row(backend, row: dict) -> dict:
    gold = set(row["gold_ids"])
    optional = set(row["optional_ids"]) | gold
    cand = set(row["candidate_ids"])
    user = row["messages"][1]["content"]
    try:
        sel = backend.select(user, cand)
    except ModelUnavailable as e:
        sel = parse_model_output("", cand)
        sel.error = f"unavailable: {e}"
    include = set(sel.include)
    item_tokens = row["item_tokens"]
    jit_tokens = sum(item_tokens.get(i, 0) for i in include)
    full = row["full_context_tokens"] or 1
    violations = []
    for nid in row["never_include"]:
        if nid in include:
            violations.append(f"never_include {nid} included")
    for aid in row["always_keep"]:
        if aid in cand and aid not in row["never_include"] \
                and aid not in include:
            violations.append(f"always_keep {aid} dropped")
    return {
        "run_id": row["run_id"], "step": row["step_number"],
        "source": row["source"], "kind": row["kind"],
        "json_validity": 1 if sel.parse_ok else 0,
        "critical_recall": (len(include & gold) / len(gold)) if gold else 1.0,
        "precision": (len(include & optional) / len(include))
                     if include else 1.0,
        "token_reduction": 1.0 - (jit_tokens / full),
        "override_obedience": 0 if violations else 1,
        "override_violations": violations,
        "rejected_ids": sel.rejected_ids,
        "error": sel.error[:120],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="zai",
                    help="'zai' (off-the-shelf CLI) or a vLLM base URL")
    ap.add_argument("--split", default="eval", choices=["eval", "stress"])
    ap.add_argument("--limit", type=int, default=0,
                    help="grade only the first N examples (0 = all)")
    ap.add_argument("--min-interval", type=float, default=1.25)
    args = ap.parse_args()

    import os
    if args.backend != "zai":
        os.environ["JIT_MODEL_URL"] = args.backend
    backend = make_model_backend()
    if backend is None:
        print("FATAL: no backend available")
        return 2
    if hasattr(backend, "min_interval_s"):
        backend.min_interval_s = args.min_interval

    rows = load_rows(args.split, args.limit)
    print(f"grading {len(rows)} {args.split} examples on "
          f"{args.backend!r}")
    out = []
    for r in rows:
        g = grade_row(backend, r)
        out.append(g)
        if g["error"]:
            print(f"  {g['run_id']}/{g['step']}: ERROR {g['error']}")
    n = len(out) or 1
    agg = {
        "n": len(out),
        "json_validity": sum(o["json_validity"] for o in out) / n,
        "critical_recall": sum(o["critical_recall"] for o in out) / n,
        "precision": sum(o["precision"] for o in out) / n,
        "token_reduction": sum(o["token_reduction"] for o in out) / n,
        "override_obedience": sum(o["override_obedience"] for o in out) / n,
        "override_violations": [v for o in out
                                for v in o["override_violations"]],
    }
    print(json.dumps(agg, indent=2))
    out_path = DATA / f"eval-{args.split}-{args.backend.replace('/', '_')}" \
                      f"{'-limit' + str(args.limit) if args.limit else ''}.json"
    out_path.write_text(json.dumps({"aggregates": agg, "rows": out},
                                   indent=1, ensure_ascii=False))
    print(f"rows written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
