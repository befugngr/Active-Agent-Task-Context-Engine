"""Rich examples -> conversational chat JSONL for fine-tuning.

The system message is FROZEN_SYSTEM_PROMPT imported VERBATIM from
model/prompt.py (never retyped); the user message is the user_prompt string
the REAL compiler built at generation time (selector_prompt ->
build_user_prompt); the assistant message is the compact JSON target.

Inputs  : data/processed/examples/{train,val,test,stress}.examples.jsonl
Outputs : data/processed/{train,val,test,stress_eval}.jsonl

train/val come from the train stream (val carved by pipeline/splits.py);
test is the untouched held-out stream. The trainer (02_train) consumes
train+val; 03_evaluate consumes test+stress. Metadata (gold/optional/
overrides/tokens/source) rides along in each row; the chat template is
applied by the TRAINER with the model's own tokenizer, never here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.prompt import FROZEN_SYSTEM_PROMPT  # noqa: E402  VERBATIM
from . import spec  # noqa: E402

EX_DIR = spec.DATA_PROCESSED / "examples"
OUT_DIR = spec.DATA_PROCESSED

OUT_NAMES = {"train": "train.jsonl", "val": "val.jsonl",
             "test": "test.jsonl", "stress": "stress_eval.jsonl"}


def to_chat(row: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": FROZEN_SYSTEM_PROMPT},
            {"role": "user", "content": row["user_prompt"]},
            {"role": "assistant",
             "content": json.dumps(row["target"], separators=(",", ":"),
                                   ensure_ascii=False)},
        ],
        # --- metadata (not seen by the chat template) ---
        "split": row["split"],
        "source": row["source"],
        "industry": row["industry"],
        "kind": row["kind"],
        "run_id": row["run_id"],
        "step_number": row["step_number"],
        "phase": row["phase"],
        "gold_ids": row["gold_ids"],
        "optional_ids": row["optional_ids"],
        "always_keep": row["always_keep"],
        "never_include": row["never_include"],
        "candidate_ids": row["candidate_ids"],
        "item_tokens": row["item_tokens"],
        "full_context_tokens": row["full_context_tokens"],
    }


def format_all() -> dict:
    stats = {}
    for split, fname in OUT_NAMES.items():
        src = EX_DIR / f"{split}.examples.jsonl"
        dst = OUT_DIR / fname
        n = 0
        with src.open() as fin, dst.open("w") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                fout.write(json.dumps(to_chat(row), ensure_ascii=False)
                           + "\n")
                n += 1
        stats[split] = {"n": n, "file": str(dst)}
    # the system prompt must be byte-identical to the frozen pin
    from model.prompt import system_prompt_sha256
    stats["frozen_system_prompt_sha256"] = system_prompt_sha256()
    return stats


if __name__ == "__main__":
    print(json.dumps(format_all(), indent=2))
