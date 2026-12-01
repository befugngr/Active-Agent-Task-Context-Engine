"""01_prepare_data.py — raw -> verified -> judged -> split -> processed.

The single entry point for dataset preparation (the user-facing stage of
the pipeline; the engine modules live in training/pipeline/). Steps:

  1. (optional --fetch) fetch real sources into data/raw/ (provenance
     inside; failures are loud, never silently skipped)
  2. generate the example streams (deterministic from spec.py seeds)
  3. Stage 1+2 verification (programmatic, 100% coverage, must be CLEAN)
  4. Stage 3+4 LLM-as-judge (real backend; honest exit 2 without one —
     nothing is ever faked; --judge-segment N runs a budgeted segment)
  5. retention (pipeline/retain.py — judge verdicts become BINDING:
     rejected trajectories are removed before the carve; refuses partial
     coverage)
  6. splits (train/val/test/stress; whole-trajectory carve)
  7. chat formatting (frozen prompts verbatim; tokenizer template applied
     by 02_train, never here)
  8. contamination + truncation audits (must both be CLEAN)

Run repeatedly: every stage is idempotent from the seeds; the judge is
resumable from its checkpoint.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training import spec  # noqa: E402


def _sh(args: list[str]) -> int:
    print(f"$ {' '.join(args)}")
    return subprocess.call(args, cwd=ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true",
                    help="fetch/refresh real sources into data/raw/")
    ap.add_argument("--no-judge", action="store_true",
                    help="skip the judge stage (verification still runs)")
    ap.add_argument("--judge-segment", type=int, default=0,
                    help="run the judge for at most N calls this segment "
                         "(resumable; 0 = unlimited)")
    args = ap.parse_args()

    # 1. fetch
    if args.fetch:
        if _sh([sys.executable, "-m", "training.pipeline.fetch_sources"]) != 0:
            return 1

    # 2. generate (wipes stale judge checkpoints: trajectories change)
    ckpt = spec.DATA_PROCESSED / "judge_checkpoints.jsonl"
    if ckpt.exists():
        ckpt.unlink()
    if _sh([sys.executable, "-m", "training.generate"]) != 0:
        return 1

    # 3. stages 1+2 — must be CLEAN or nothing proceeds
    if _sh([sys.executable, "-m", "training.pipeline.verify"]) != 0:
        print("FATAL: stage 1+2 verification failed — dataset not built")
        return 1

    # 4. stages 3+4 (judge)
    if not args.no_judge:
        cmd = [sys.executable, "-m", "training.pipeline.judge"]
        if args.judge_segment:
            cmd += ["--max-calls", str(args.judge_segment)]
        rc = _sh(cmd)
        # exit 2 = no backend: honest skip, recorded in the report;
        # exit 3 = segment budget: resumable. Both are non-fatal here.
        if rc not in (0, 2, 3):
            return 1

    # 5. retention — judge verdicts binding on the dataset (exit 2 = judge
    # never ran: honest skip; exit 1 = partial coverage: FATAL, finish the
    # judge first — retention must never drop unjudged data)
    rc = _sh([sys.executable, "-m", "training.pipeline.retain"])
    if rc == 1:
        return 1

    # 6. splits
    if _sh([sys.executable, "-m", "training.pipeline.splits"]) != 0:
        return 1

    # 7. chat formatting
    if _sh([sys.executable, "-m", "training.format_chat"]) != 0:
        return 1

    # 8. audits — both must be CLEAN
    if _sh([sys.executable, "-m", "training.contam"]) != 0:
        return 1
    if _sh([sys.executable, "-m", "training.audit_truncation"]) != 0:
        return 1

    # 9. dataset card from measured stats
    if _sh([sys.executable, "-m", "training.make_card"]) != 0:
        return 1

    print("\n01_prepare_data: COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
