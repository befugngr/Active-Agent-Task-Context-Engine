#!/bin/bash
# finalize_dataset.sh — run ONCE after judge coverage reaches 1.0.
# Applies retention (judge verdicts binding), re-carves splits, formats
# chat JSONL, runs both audits, regenerates the dataset card, and prints
# the spec-bound checks. Every stage is the canonical module; no shortcuts.
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

echo "== 1. retention (judge verdicts binding) =="
python3 -m training.pipeline.retain

echo "== 2. splits (re-carve over retained streams) =="
python3 -m training.pipeline.splits

echo "== 3. chat formatting (frozen prompts) =="
python3 -m training.format_chat

echo "== 4. contamination audit =="
python3 -m training.contam

echo "== 5. truncation audit =="
python3 -m training.audit_truncation

echo "== 6. dataset card =="
python3 -m training.make_card

echo "== 7. spec-bound checks =="
python3 - <<'PY'
import json, sys
from pathlib import Path
p = Path("training/data/processed")
counts = {n: sum(1 for _ in open(p / f"{n}.jsonl"))
          for n in ("train", "val", "test", "stress_eval")}
tv = counts["train"] + counts["val"]
checks = [
    ("train+val 3500-5200", 3500 <= tv <= 5200, tv),
    ("test 300-500", 300 <= counts["test"] <= 500, counts["test"]),
    ("stress 80-120", 80 <= counts["stress_eval"] <= 120,
     counts["stress_eval"]),
    ("val fraction 5-10%",
     0.05 <= counts["val"] / tv <= 0.10, round(counts["val"] / tv, 4)),
]
bad = 0
for name, ok, val in checks:
    print(f"  {'OK ' if ok else 'FAIL'} {name}: {val}")
    bad += 0 if ok else 1
sys.exit(1 if bad else 0)
PY
echo "== finalize: COMPLETE =="
