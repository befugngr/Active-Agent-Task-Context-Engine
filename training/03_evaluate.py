"""03_evaluate.py — grade a checkpoint on the held-out test + stress splits.

Thin, honest wrapper around training/eval.py's grading engine (same metric
definitions as the daily loop, model-only arm): loads the processed files
from config.yaml, resolves the backend (vLLM URL for the fine-tuned 8B, or
the z-ai CLI as the off-the-shelf baseline), grades, writes the report.

Kept separate from 02_train by contract: an old checkpoint can be
reevaluated at any time without touching training code.

Usage:
    python3 -m training.03_evaluate --backend zai --split test --limit 20
    python3 -m training.03_evaluate --backend http://... --split stress
    python3 -m training.03_evaluate --checkpoint run-001   # Modal URL hint
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="zai",
                    help="'zai' (off-the-shelf CLI) or a vLLM base URL")
    ap.add_argument("--split", default="test",
                    choices=["test", "stress"])
    ap.add_argument("--limit", type=int, default=0,
                    help="grade only the first N examples (0 = all)")
    ap.add_argument("--min-interval", type=float, default=1.25)
    ap.add_argument("--checkpoint", default="",
                    help="optional run_id for report labeling only")
    args = ap.parse_args()

    cfg = load_config()
    file_key = "test_file" if args.split == "test" else "stress_file"
    data_file = ROOT / cfg["paths"][file_key]
    if not data_file.exists():
        print(f"FATAL: {data_file} missing — run 01_prepare_data first")
        return 2

    # engine reads {split} via DATA mapping; point it at the right file
    import training.eval as ev
    ev.DATA = data_file.parent
    # remap split names to the processed file names
    original_load = ev.load_rows

    def load_rows(split: str, limit: int):
        return original_load(args.split, limit)

    ev.load_rows = load_rows

    import os
    if args.backend != "zai":
        os.environ["JIT_MODEL_URL"] = args.backend
    backend = ev.make_model_backend()
    if backend is None:
        print("FATAL: no backend available")
        return 2
    if hasattr(backend, "min_interval_s"):
        backend.min_interval_s = args.min_interval

    rows = load_rows(args.split, args.limit)
    print(f"grading {len(rows)} {args.split} examples on "
          f"{args.backend!r}" +
          (f" (checkpoint {args.checkpoint})" if args.checkpoint else ""))
    out = []
    for r in rows:
        g = ev.grade_row(backend, r)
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
    suffix = (f"-{args.checkpoint}" if args.checkpoint else "")
    out_path = data_file.parent / (
        f"eval-{args.split}-{args.backend.replace('/', '_')}"
        f"{suffix}{'-limit' + str(args.limit) if args.limit else ''}.json")
    out_path.write_text(json.dumps({"aggregates": agg, "rows": out},
                                   indent=1, ensure_ascii=False))
    print(f"rows written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
