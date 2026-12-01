#!/usr/bin/env bash
# run_pipeline.sh — master runner for the selector fine-tune.
#
# MODE=existing (default): train on the published dataset that ships with
#   this repo (training/data/processed/). Its programmatic verification
#   must be clean; nothing else is rebuilt.
# MODE=all: rebuild the dataset from source material, then train. The
#   rebuild is deterministic, but it OVERWRITES the published splits, and
#   the LLM-as-judge must cover every trajectory before training starts.
# MODE=data: rebuild the dataset and stop.
#
# Every stage is a real command; failures stop the pipeline loudly.
# `modal run training/02_train.py --force` exists for deliberate human
# overrides and is never invoked by this script.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_ID="${RUN_ID:-run-001}"
MODE="${1:-existing}"

echo "== JIT fine-tune pipeline (mode: ${MODE}) =="

if [ "${MODE}" = "all" ] || [ "${MODE}" = "data" ]; then
    # ---- rebuild the data ----------------------------------------------
    python3 -m training.01_prepare_data --fetch

    # ---- judge coverage check (a rebuilt dataset must be fully judged) --
    python3 - <<'PY'
import json, sys
rep = json.load(open("training/data/processed/judge_report.json"))
if rep.get("status", "").startswith("NOT RUN") or not rep.get("backend") \
        or rep["backend"].startswith("no backend"):
    print(f"judge: NOT RUN ({rep.get('backend', rep.get('status'))}) — run "
          f"segments with python3 -m training.pipeline.judge --max-calls 45")
    sys.exit(1)
if rep.get("coverage", 0) < 1.0:
    print(f"judge incomplete: coverage={rep.get('coverage')} "
          f"status={rep.get('status')} — run more segments "
          f"(python3 -m training.pipeline.judge --max-calls 45)")
    sys.exit(1)
# retention: judge verdicts binding — rejects removed, accepted-only dataset
try:
    ret = json.load(open("training/data/processed/retention_report.json"))
except FileNotFoundError:
    print("retention report missing — run python3 -m training.pipeline.retain "
          "(judge coverage is 1.0, so it is now safe to apply)")
    sys.exit(1)
if not ret.get("dataset_fully_verified"):
    print(f"retention incomplete: accepted {ret.get('n_accepted')}/"
          f"{ret.get('n_trajectories_total')}")
    sys.exit(1)
print(f"judge: coverage 1.0 over {rep['n_trajectories']} trajectories; "
      f"retention: {ret['n_accepted']} accepted / "
      f"{ret['n_rejected']} rejected-and-removed")
PY

    if [ "${MODE}" = "data" ]; then
        echo "== mode=data: stopping after dataset preparation =="
        exit 0
    fi
else
    # ---- published splits: present + clean verification -----------------
    python3 - <<'PY'
import json, sys
from pathlib import Path
p = Path("training/data/processed")
for f in ("train.jsonl", "val.jsonl"):
    if not (p / f).exists() or (p / f).stat().st_size == 0:
        print(f"missing or empty: {p / f} — build the data first: "
              f"bash training/run_pipeline.sh data")
        sys.exit(1)
v = json.load(open(p / "verify_report.json"))
if not v.get("all_verified"):
    print("verify_report.json is not clean — rebuild with "
          "bash training/run_pipeline.sh data")
    sys.exit(1)
print(f"published splits verified clean: {v['n_verified']} examples, "
      f"0 failures")
PY
fi

# ---- 02: train (Modal) ----------------------------------------------------
modal volume put jit-selector-data training/data/processed /data
modal run training/02_train.py --run-id "${RUN_ID}"

# ---- 04: export/merge -----------------------------------------------------
modal run training/04_export_or_merge.py --run-id "${RUN_ID}"

# ---- 03: evaluate on the held-out splits ----------------------------------
python3 -m training.03_evaluate --backend "${JIT_MODEL_URL:-zai}" \
    --split test --checkpoint "${RUN_ID}"
python3 -m training.03_evaluate --backend "${JIT_MODEL_URL:-zai}" \
    --split stress --checkpoint "${RUN_ID}"

echo "== pipeline complete: ${RUN_ID} =="
