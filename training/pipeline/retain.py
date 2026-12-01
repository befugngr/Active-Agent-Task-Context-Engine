"""Stage 4b — retention: apply the judge's verdicts to the dataset.

The judge (stage 3+4) records per-trajectory verdicts in
judge_checkpoints.jsonl. This stage makes those verdicts BINDING on the
dataset: trajectories that failed stage 3 (logic/pruning booleans) or
stage 4 (best-in-class scores) are REMOVED from the three example
streams before the carve, so every example that reaches train/val/test
passed BOTH audit gates. Without this stage a single rejected
trajectory would deadlock the training gate (fully_verified can never
become true while a reject sits in the data).

Rules:
  - REFUSES to run on partial judge coverage: if any run_id in the
    streams has no verdict, exit 1 — silently dropping unjudged rows
    would be exactly the "best-of" cherry-picking the charter forbids.
    Finish the judge segments first.
  - Idempotent: rows are kept iff run_id is in the accepted set, so
    re-running on already-retained streams changes nothing.
  - Honest bookkeeping: retention_report.json records totals, accepted,
    rejected (with reasons), and per-stream row counts before/after.
    dataset_fully_verified is true only when the judge pass covered 100%
    of the original trajectories AND every retained row is accepted.

Exit codes: 0 = retained (possibly zero rejections); 1 = fatal
(partial coverage / missing inputs); 2 = judge never ran (honest skip,
nothing is modified).
"""
from __future__ import annotations

import json
import sys

from .. import spec

EX_DIR = spec.DATA_PROCESSED / "examples"
CKPT = spec.DATA_PROCESSED / "judge_checkpoints.jsonl"
REPORT = spec.DATA_PROCESSED / "retention_report.json"

STREAMS = ("train_stream", "eval_stream", "stress")


def compute_retention(streams: dict[str, list[dict]],
                      verdicts: dict[str, dict]) -> tuple[dict[str, list[dict]],
                                                          dict]:
    """Pure: filter streams by accepted verdicts, build the report.

    verdicts: {run_id: {"stage3_ok": bool, "stage4_ok": bool,
                        "verdict": {...}}}  (judge checkpoint records)
    Returns (retained_streams, report). Raises ValueError listing the
    unjudged run_ids if any stream row has no verdict (partial coverage).
    """
    unjudged = sorted({r["run_id"] for rows in streams.values() for r in rows
                       if r["run_id"] not in verdicts})
    if unjudged:
        raise ValueError(
            f"partial judge coverage: {len(unjudged)} run_ids unjudged "
            f"(e.g. {unjudged[:5]}) — finish the judge segments first; "
            f"retention must never drop unjudged data")

    accepted = {rid for rid, v in verdicts.items()
                if v.get("stage3_ok") and v.get("stage4_ok")}
    rejected = sorted(set(verdicts) - accepted)

    retained: dict[str, list[dict]] = {}
    before_after: dict[str, dict] = {}
    for name, rows in streams.items():
        kept = [r for r in rows if r["run_id"] in accepted]
        retained[name] = kept
        before_after[name] = {"rows_before": len(rows), "rows_after":
                              len(kept)}
        if not kept and rows:
            raise ValueError(
                f"stream {name} would become EMPTY — retention refuses to "
                f"wipe a stream (investigate the judge verdicts)")

    report = {
        "n_trajectories_total": len(verdicts),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "rejected_run_ids": rejected[:200],
        "streams": before_after,
        "dataset_fully_verified": True,   # full coverage + accepted-only
        "note": ("every retained trajectory passed stage 3 (logic/pruning) "
                 "and stage 4 (best-in-class); rejects are excluded from "
                 "train/val/test/stress"),
    }
    return retained, report


def run() -> int:
    if not CKPT.exists():
        print("RETAIN: judge never ran (no judge_checkpoints.jsonl) — "
              "exit 2, nothing modified")
        return 2
    verdicts: dict[str, dict] = {}
    for line in CKPT.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            verdicts[rec["run_id"]] = rec

    streams: dict[str, list[dict]] = {}
    missing = [s for s in STREAMS if not (EX_DIR / f"{s}.examples.jsonl")
               .exists()]
    if missing:
        print(f"RETAIN: missing stream files: {missing} — exit 1")
        return 1
    for s in STREAMS:
        rows = []
        for line in (EX_DIR / f"{s}.examples.jsonl").read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
        streams[s] = rows

    # extra trajectory sources the judge also measured (none today, but a
    # stream rename would otherwise silently pass): verdicts may contain
    # run_ids no longer present — that is fine (superset).
    try:
        retained, report = compute_retention(streams, verdicts)
    except ValueError as e:
        print(f"RETAIN: {e}")
        return 1

    for s in STREAMS:
        with (EX_DIR / f"{s}.examples.jsonl").open("w") as f:
            for r in retained[s]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    REPORT.write_text(json.dumps(report, indent=1))
    print(f"RETAIN: {report['n_accepted']}/{report['n_trajectories_total']} "
          f"trajectories retained ({report['n_rejected']} rejected); "
          f"streams: " + ", ".join(
              f"{s} {report['streams'][s]['rows_before']}->"
              f"{report['streams'][s]['rows_after']}" for s in STREAMS))
    return 0


if __name__ == "__main__":
    sys.exit(run())
