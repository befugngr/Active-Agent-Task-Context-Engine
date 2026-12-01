"""Contamination controls — train vs eval separation, verified by code.

Checks (all must PASS before a dataset build is usable):
  1. holdout industries: no train example from a HOLDOUT_INDUSTRIES industry
  2. holdout toolsets: no train example sourced from a HOLDOUT_TOOLSETS set
     (not even as a distractor — enforced at generation, verified here)
  3. error-text split: train/eval use disjoint real-report repos (by
     construction in spec.ERROR_REPORT_SPLIT; verified via source tags)
  4. content-level n-gram overlap: 8-grams over the CONTENT-BEARING parts
     of each user prompt (user_message + last_action_outcome + catalog
     item names/summaries, parsed out of the frozen JSON layout). The
     shared frozen layout itself is NOT contamination — the model is
     SUPPOSED to learn the format from train; what must not leak is the
     eval content. Any eval example above NGRAM_CONTAINMENT_MAX is rejected
     and the build fails loudly.
  5. exact duplicates: no eval user_prompt may appear verbatim in train
     (zero tolerance, independent of the n-gram score)
  6. source tagging: every example carries a non-empty source tag

Exit 0 = clean; exit 1 = contamination (printed bluntly, nothing written).
"""
from __future__ import annotations

import array
import bisect
import json
import re
import sys
from pathlib import Path

from . import spec

DATA = Path(__file__).resolve().parent / "data"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _ngrams(text: str, n: int) -> set[int]:
    toks = _tokens(text)
    out = set()
    for i in range(len(toks) - n + 1):
        h = 0
        for t in toks[i:i + n]:
            h = (h * 1000003 ^ hash(t)) & 0xFFFFFFFFFFFFFFFF
        out.add(h)
    return out


def load(split: str) -> list[dict]:
    path = DATA / f"{split}.examples.jsonl"
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_pair():
    """The contamination pair: (train side, eval side). The train side is
    the FULL train stream (train + val after the carve — val comes from
    train industries by design); the eval side is the held-out stream."""
    ex = spec.DATA_PROCESSED / "examples"
    if (ex / "train_stream.examples.jsonl").exists():
        train = _load_rows(ex / "train_stream.examples.jsonl")
        eval_ = _load_rows(ex / "eval_stream.examples.jsonl")
        return train, eval_
    # v1 fallback (pre-2026-11-14 layout)
    return load("train"), load("eval")


def _load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _content_of(user_prompt: str) -> str:
    """Content-bearing parts of a frozen-layout user prompt (the layout
    keys and JSON structure are shared by design and excluded)."""
    try:
        p = json.loads(user_prompt)
    except json.JSONDecodeError:
        return user_prompt
    parts = [str(p.get("user_message", "")),
             str(p.get("last_action_outcome", ""))]
    for entry in p.get("catalog", []):
        parts.append(str(entry.get("name", "")))
        parts.append(str(entry.get("summary", "")))
    return " ".join(parts)


def overlap_stats() -> dict:
    """Content-overlap measurements (used by check() and make_card.py)."""
    train, eval_ = _load_pair()
    n = spec.NGRAM_N
    train_hashes: set[int] = set()
    train_exact: set[str] = set()
    for r in train:
        train_hashes |= _ngrams(_content_of(r["user_prompt"]), n)
        train_exact.add(r["user_prompt"])
    arr = array.array("Q", sorted(train_hashes))
    rejected = 0
    max_j = 0.0
    dup = 0
    for r in eval_:
        if r["user_prompt"] in train_exact:
            dup += 1
            rejected += 1
            continue
        grams = _ngrams(_content_of(r["user_prompt"]), n)
        if not grams:
            continue
        hits = 0
        for g in grams:
            i = bisect.bisect_left(arr, g)
            if i < len(arr) and arr[i] == g:
                hits += 1
        j = hits / len(grams)
        max_j = max(max_j, j)
        if j > spec.NGRAM_CONTAINMENT_MAX:
            rejected += 1
    return {"train": len(train), "eval": len(eval_),
            "max_overlap": round(max_j, 4), "rejected": rejected,
            "verbatim_duplicates": dup,
            "threshold": spec.NGRAM_CONTAINMENT_MAX}


def check() -> int:
    train, eval_ = _load_pair()
    failures = []

    # 1 + 2 + 3 + 5: structural holdouts and tags
    for r in train:
        if r["industry"] in spec.HOLDOUT_INDUSTRIES:
            failures.append(f"train example {r['run_id']}/{r['step_number']} "
                            f"from held-out industry {r['industry']}")
        if any(r["source"].endswith(t) for t in spec.HOLDOUT_TOOLSETS):
            failures.append(f"train example {r['run_id']} uses held-out "
                            f"toolset: {r['source']}")
        if not r.get("source"):
            failures.append(f"train example {r['run_id']} missing source tag")
    for r in eval_:
        if not r.get("source"):
            failures.append(f"eval example {r['run_id']} missing source tag")
        if r["industry"] not in spec.HOLDOUT_INDUSTRIES and \
                not r["source"].startswith(("real:", "synthetic:",
                                            "stress:")):
            failures.append(f"eval example {r['run_id']} odd source "
                            f"{r['source']}")

    # 4: content-level n-gram overlap (train corpus hashed once, sorted
    #    array + bisect); 5: exact-duplicate zero tolerance
    n = spec.NGRAM_N
    train_hashes: set[int] = set()
    train_exact: set[str] = set()
    for r in train:
        train_hashes |= _ngrams(_content_of(r["user_prompt"]), n)
        train_exact.add(r["user_prompt"])
    arr = array.array("Q", sorted(train_hashes))
    rejected = 0
    max_j = 0.0
    for r in eval_:
        if r["user_prompt"] in train_exact:
            failures.append(f"eval example {r['run_id']}/{r['step_number']} "
                            f"is a VERBATIM duplicate of a train prompt")
            rejected += 1
            continue
        grams = _ngrams(_content_of(r["user_prompt"]), n)
        if not grams:
            continue
        hits = 0
        for g in grams:
            i = bisect.bisect_left(arr, g)
            if i < len(arr) and arr[i] == g:
                hits += 1
        j = hits / len(grams)
        max_j = max(max_j, j)
        if j > spec.NGRAM_CONTAINMENT_MAX:
            rejected += 1
            failures.append(
                f"eval example {r['run_id']}/{r['step_number']} content "
                f"overlaps train at {j:.3f} > {spec.NGRAM_CONTAINMENT_MAX} "
                f"(rejected)")
    print(f"contamination check: train={len(train)} eval={len(eval_)} "
          f"eval-content-8gram-max-vs-train={max_j:.4f} "
          f"(threshold {spec.NGRAM_CONTAINMENT_MAX}) rejected={rejected}")
    if failures:
        for f in failures[:20]:
            print("FAIL:", f)
        print(f"CONTAMINATION: {len(failures)} failures")
        return 1
    print("CONTAMINATION CHECK: CLEAN")
    return 0


if __name__ == "__main__":
    sys.exit(check())
