"""inference.py — manual smoke test of a fine-tuned (or baseline) model.

Lightweight by contract: loads N examples from the processed test split,
sends each frozen user prompt to the chosen backend, prints the model's
raw selection next to the hindsight target, and reports parse validity.
For human tone/behavior verification before/after a fine-tune — NOT a
benchmark (03_evaluate is the benchmark).

Usage:
    python3 -m training.inference --backend zai --n 5
    python3 -m training.inference --backend http://<vllm-url> --n 5 \
        --sample judgment
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import make_model_backend  # noqa: E402
from model.client import ModelUnavailable  # noqa: E402
from model.prompt import parse_model_output  # noqa: E402
from training.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="zai")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--split", default="test", choices=["test", "stress"])
    ap.add_argument("--sample", default="first",
                    choices=["first", "random"],
                    help="'random' pulls a judgment-day sample")
    args = ap.parse_args()

    cfg = load_config()
    file_key = "test_file" if args.split == "test" else "stress_file"
    data_file = ROOT / cfg["paths"][file_key]
    rows = []
    for line in data_file.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if args.sample == "random":
        random.Random(20261114).shuffle(rows)
    rows = rows[:args.n]

    import os
    if args.backend != "zai":
        os.environ["JIT_MODEL_URL"] = args.backend
    backend = make_model_backend()
    if backend is None:
        print("FATAL: no backend available")
        return 2

    parse_ok = 0
    for r in rows:
        user = r["messages"][1]["content"]
        cand = set(r["candidate_ids"])
        try:
            sel = backend.select(user, cand)
        except ModelUnavailable as e:
            sel = parse_model_output("", cand)
            sel.error = f"unavailable: {e}"
        if sel.parse_ok:
            parse_ok += 1
        print(f"\n=== {r['run_id']}/{r['step_number']} "
              f"({r['source']}, {r['kind']}) ===")
        print(f"target : include={r['gold_ids'] or '[]'}")
        print(f"model  : include={sel.include} "
              f"preload={sel.preload_next}")
        if sel.rejected_ids:
            print(f"         HALLUCINATED ids rejected: {sel.rejected_ids}")
        print(f"parse_ok={sel.parse_ok} rationale={sel.rationale[:100]!r}"
              + (f" ERROR={sel.error[:80]}" if sel.error else ""))
    print(f"\ninference smoke: {parse_ok}/{len(rows)} parseable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
