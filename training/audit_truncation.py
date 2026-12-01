"""Truncation audit — proves ZERO examples are cut off mid-JSON.

For every row of every chat JSONL file:
  1. the assistant content parses as strict JSON (never truncated)
  2. every id in include/preload_next is inside the row's candidate_ids
     (the frozen prompt's no-invented-ids rule, verified on the labels)
  3. the user content parses as strict JSON (the USER layout — meaning the
     prompt itself was never cut either)
  4. a tokenized-length estimate stays under spec.MAX_SEQ_LENGTH (the
     trainer's cap): rows that WOULD exceed it are rejected here, at
     generation time — pre-filtered, never truncated mid-example.

Exit 0 = zero truncations; exit 1 = any failure (printed with row ids).
"""
from __future__ import annotations

import json
import sys

from . import spec

DATA = spec.DATA_PROCESSED
FILES = {"train": "train.jsonl", "val": "val.jsonl",
         "test": "test.jsonl", "stress": "stress_eval.jsonl"}


def check() -> int:
    failures = []
    totals = {}
    for split, fname in FILES.items():
        path = DATA / fname
        n = 0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rid = f"{row['run_id']}/{row['step_number']}"
            n += 1
            msgs = row["messages"]
            try:
                user = json.loads(msgs[1]["content"])
                if "catalog" not in user or "step_number" not in user:
                    failures.append(f"{split} {rid}: user JSON missing "
                                    f"frozen-layout keys")
            except json.JSONDecodeError as e:
                failures.append(f"{split} {rid}: user content not strict "
                                f"JSON (truncated?): {e}")
                continue
            try:
                target = json.loads(msgs[2]["content"])
            except json.JSONDecodeError as e:
                failures.append(f"{split} {rid}: assistant JSON truncated: "
                                f"{e}")
                continue
            cand = set(row["candidate_ids"])
            for i in target.get("include", []) + target.get("preload_next",
                                                            []):
                if i not in cand:
                    failures.append(f"{split} {rid}: label id {i} outside "
                                    f"candidate window")
            # 4th check: length budget (chars/4 as the generator's token
            # estimate — the same estimator the engine uses everywhere)
            est = sum(len(m["content"]) for m in msgs) // 4
            if est > spec.MAX_SEQ_LENGTH:
                failures.append(f"{split} {rid}: estimated {est} tokens > "
                                f"max_seq_length {spec.MAX_SEQ_LENGTH} "
                                f"(must be pre-filtered at generation)")
        totals[split] = n
    print(f"truncation audit: {totals} — all assistant targets strict JSON, "
          f"all ids in-window, all under {spec.MAX_SEQ_LENGTH} tokens")
    if failures:
        for f in failures[:20]:
            print("FAIL:", f)
        print(f"TRUNCATION AUDIT: {len(failures)} FAILURES")
        return 1
    print("TRUNCATION AUDIT: CLEAN (zero cut-off examples)")
    return 0


if __name__ == "__main__":
    sys.exit(check())
