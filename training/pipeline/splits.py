"""Split carving — the 80-90 / 5-10 / 5-10 contract.

    data/processed/examples/train_stream.examples.jsonl  -> train + val
    data/processed/examples/eval_stream.examples.jsonl   -> test
    data/processed/examples/stress.examples.jsonl        -> stress

Rules that are NOT negotiable here:
  - val is carved from the TRAIN stream by WHOLE TRAJECTORIES (run_id);
    a trajectory is never split across train and val — the model would
    otherwise see step N of a run in train and step N+1 in val
  - test is the untouched held-out stream (4 industries + held-out real
    toolsets) — it is NEVER seen during training, only by 03_evaluate
  - the carve is deterministic (fixed seed in this file); same inputs ->
    same splits, byte for byte
"""
from __future__ import annotations

import json
import random

from .. import spec

EX_DIR = spec.DATA_PROCESSED / "examples"
CARVE_SEED = 20261114          # fixed; changing it changes the carve


def _load(name: str) -> list[dict]:
    rows = []
    for line in (EX_DIR / f"{name}.examples.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _group(rows: list[dict]) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for r in rows:
        runs.setdefault(r["run_id"], []).append(r)
    return runs


def carve(val_fraction: float | None = None) -> dict:
    frac = val_fraction if val_fraction is not None \
        else spec.TARGET["val_fraction"]
    train_rows = _load("train_stream")
    eval_rows = _load("eval_stream")
    stress_rows = _load("stress")

    runs = _group(train_rows)
    run_ids = sorted(runs)
    rng = random.Random(CARVE_SEED)
    rng.shuffle(run_ids)
    n_val = max(1, round(len(run_ids) * frac))
    val_ids = set(run_ids[:n_val])

    train_out, val_out = [], []
    for rid in run_ids:
        (val_out if rid in val_ids else train_out).extend(
            sorted(runs[rid], key=lambda r: r["step_number"]))

    def write(name: str, rows: list[dict]) -> None:
        with (EX_DIR / f"{name}.examples.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write("train", train_out)
    write("val", val_out)
    write("test", eval_rows)
    write("stress", stress_rows)          # canonical name from here on

    stats = {
        "n_train": len(train_out), "n_val": len(val_out),
        "n_test": len(eval_rows), "n_stress": len(stress_rows),
        "val_fraction_measured": round(len(val_out) / max(
            1, len(train_out) + len(val_out)), 4),
        "val_run_ids": len(val_ids), "total_runs": len(runs),
        "carve_seed": CARVE_SEED,
    }
    return stats


if __name__ == "__main__":
    print(json.dumps(carve(), indent=1))
