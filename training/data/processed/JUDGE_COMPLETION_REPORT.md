# Judge Completion Report — Qwen3 JIT selection-model dataset

**Generated:** 2026-11-19 (UTC) — written once, race-safe, after coverage reached 1.0.
Every number below was read from an artifact on disk; nothing is estimated or recalled
from memory.

## 1. Judge coverage (training/data/processed/judge_report.json)

- Backend: `zai-cli` (no mock judge exists in the pipeline — judge stages exit 2 without
  a real backend; 429/infra failures stayed failures throughout the hunt).
- **n_judged 1589 / n_trajectories 1589 — coverage 1.0, status complete.**
- Stage 3 (logic/pruning): 1379 accepted.
- Stage 4 (best-in-class, thresholds FIXED at min_dim 5 / min_mean 6.5): 1379 retained.

## 2. Retention (judge verdicts made binding — training/pipeline/retain.py)

- 1379 / 1589 trajectories accepted; **210 rejected** (reasons: judge scores below the
  stage-3/stage-4 bars — full rejected id list in `retention_report.json`).
- Retained streams: train_stream 4107→3586 examples, eval_stream 374→359, stress 102→81
  (verified idempotent: a re-run measured 3586→3586, 359→359, 81→81 — no double-retention).

## 3. Splits re-carve (training/pipeline/splits.py, carve seed 20261114)

- train 3334 / val 252 / test 359 / stress 81.
- val fraction measured **0.0703** (7.03%); 87 val run_ids over 1238 total runs
  (run-level split — no trajectory of a val run leaks into train).

## 4. Chat formatting (training/format_chat.py)

- System message = `FROZEN_SYSTEM_PROMPT` imported verbatim; measured
  sha256 `474bf38eda149e631e21b08f8b267f123ee388f1ea1c2aaa94ff2cac380cc5b0`
  (equals the pin in `1-production/tests/unit.py`).
- Files: `train.jsonl` (3334), `val.jsonl` (252), `test.jsonl` (359), `stress_eval.jsonl` (81).

## 5. Audits

- **Contamination: CLEAN** — eval-content 8-gram max overlap vs train 0.2400
  (threshold 0.3); rejected 0.
- **Truncation: CLEAN** — all assistant targets strict JSON, all ids in-window,
  all examples under 8192 tokens; zero cut-off examples.
- Pre-judge verify stage (`verify_report.json`): 4583/4583 examples verified, 0 failed.

## 6. Spec-bound checks (stage 7 of finalize_dataset.sh) — all OK

- train+val 3586 ∈ [3500, 5200] — OK
- test 359 ∈ [300, 500] — OK
- stress 81 ∈ [80, 120] — OK
- val fraction 7.03% ∈ [5%, 10%] — OK

## 7. Test gate (1-production/tests/unit.py)

- **155 passed, 0 failed, 2 skipped** (skips: unconfigured real Redis/PG backends only),
  exit 0.

## 8. Finalize run

- `bash training/pipeline/finalize_dataset.sh` — **7/7 stages pass, exit 0.**
- One real defect fixed during finalization: the script's repo-root resolution
  (`cd "$(dirname "$0")/.."`) went ONE level short for relative invocation
  (landed in `training/`, not the repo root) — corrected to `../..` with absolute
  resolution; the passing run used the task's exact relative invocation.

## 9. Validation gates state (1-production/results/validation/gates.json — read, never edited)

- `consecutive_green: 0`; every recorded day has `all_green: false` with
  `critical_recall = 1.0` everywhere; precision 0.584–0.774 (gate 0.80) and model_p99
  remain red **by design until the fine-tuned selector is trained and deployed**.
- Training remains double-gated: consecutive_green ≥ 2 AND judge fully verified.
  The judge side is NOW satisfied (coverage 1.0); the gate-watching side stays owned
  by the 24/7 validation loop until two consecutive green days.

## 10. What this unlocks

The selection-model training set is final and frozen: 3334 train / 252 val / 359 test /
81 stress, all judge-scored with fixed thresholds, all audits clean. Training may begin
the moment the daily validation gate turns double-green.
