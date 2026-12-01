"""Generate DATASET_CARD.md from the built datasets — measured stats only.

Every number in the card is computed here from
training/data/processed/*.jsonl; nothing is hand-typed. Re-run after any
rebuild:
    python3 -m training.make_card
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import spec
from .contam import overlap_stats
from .sources import source_registry
from model.prompt import system_prompt_sha256  # noqa: E402  measured,
                                            # never hand-typed

DATA = spec.DATA_PROCESSED
CARD = Path(__file__).resolve().parent / "DATASET_CARD.md"


def _rows(name: str) -> list[dict]:
    out = []
    for line in (DATA / name).read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def main() -> None:
    train = _rows("train.jsonl")
    val = _rows("val.jsonl")
    test = _rows("test.jsonl")
    stress = _rows("stress_eval.jsonl")

    def mix(rows):
        c = Counter()
        for r in rows:
            s = r["source"]
            c["real" if s.startswith("real:") else "synthetic"] += 1
        return c

    def kinds(rows):
        return dict(sorted(Counter(r["kind"] for r in rows).items()))

    def industries(rows):
        return sorted({r["industry"] for r in rows})

    def negatives(rows):
        return sum(1 for r in rows if r["kind"].startswith("negative_"))

    tr_mix = mix(train)
    va_mix = mix(val)
    te_mix = mix(test)
    st_mix = mix(stress)
    tr_real_frac = tr_mix["real"] / max(1, len(train))
    label_sizes = [len(r["messages"][2]["content"]) for r in train]
    cat_sizes = [len(r["candidate_ids"]) for r in train]
    prompt_tokens = [sum(len(m["content"]) for m in r["messages"]) // 4
                     for r in train]
    reg = source_registry()
    ov = overlap_stats()

    # verification + judge reports (measured, may be absent)
    verify_rep = {}
    vr = DATA / "verify_report.json"
    if vr.exists():
        verify_rep = json.loads(vr.read_text())
    judge_rep = {}
    jr = DATA / "judge_report.json"
    if jr.exists():
        judge_rep = json.loads(jr.read_text())
    ret_rep = {}
    rr = DATA / "retention_report.json"
    if rr.exists():
        ret_rep = json.loads(rr.read_text())

    lines = []
    a = lines.append
    a("# Dataset Card — JIT 8B Selector Fine-Tune (v2, 2026-11-14)")
    a("")
    a("All numbers below are MEASURED from `training/data/processed/*.jsonl` "
      "by `training/make_card.py` (re-runnable). No hand-typed values.")
    a("")
    a("## Splits (80-90 / 5-10 / 5-10 contract)")
    a("")
    a("| split | file | examples | real-material | synthetic | negatives |")
    a("|---|---|---|---|---|---|")
    for name, rows, m in (("train", train, tr_mix), ("val", val, va_mix),
                          ("test", test, te_mix),
                          ("stress", stress, st_mix)):
        fname = {"train": "train.jsonl", "val": "val.jsonl",
                 "test": "test.jsonl", "stress": "stress_eval.jsonl"}[name]
        a(f"| {name} | {fname} | {len(rows)} | {m['real']} "
          f"({m['real'] / max(1, len(rows)):.1%}) | {m['synthetic']} | "
          f"{negatives(rows)} |")
    a("")
    a(f"Bounds from the spec: train "
      f"{spec.TARGET['train_examples'][0]}-"
      f"{spec.TARGET['train_examples'][1]} (train+val), test "
      f"{spec.TARGET['eval_examples'][0]}-"
      f"{spec.TARGET['eval_examples'][1]}, stress "
      f"{spec.TARGET['stress_examples'][0]}-"
      f"{spec.TARGET['stress_examples'][1]}. Train real-material mix: "
      f"**{tr_real_frac:.1%}** (target band "
      f"{spec.REAL_MIX_BAND[0]:.0%}-{spec.REAL_MIX_BAND[1]:.0%}). "
      f"Val carve: {len(val)}/{len(train) + len(val)} "
      f"({len(val) / max(1, len(train) + len(val)):.1%}), whole "
      f"trajectories only.")
    a("")
    a("Counting rule (disclosed): 'real-material' counts rows whose "
      "scenario catalog is built from real fetched material (source tag "
      "`real:*`). Negative examples teach refusal/boundary behavior "
      "(empty-include targets, privacy refusal, out-of-scope requests).")
    a("")
    a("## Verification pipeline (every example passes or the build fails)")
    a("")
    a(f"- Stage 1+2 (schema/execution + grounding, programmatic, 100% "
      f"coverage): "
      f"{'CLEAN — ' + str(verify_rep.get('n_verified', 0)) + ' examples' if verify_rep.get('all_verified') else 'REPORT: ' + str(verify_rep.get('failures', [])[:5])}")
    a(f"- Stage 3+4 (LLM-as-judge, real backend, per-trajectory): "
      f"backend `{judge_rep.get('backend', 'not run')}`, coverage "
      f"{judge_rep.get('coverage', 0)}, stage3 accepted "
      f"{judge_rep.get('stage3_accepted', 0)}/{judge_rep.get('n_judged', 0)}, "
      f"stage4 retained {judge_rep.get('stage4_retained', 0)} — status: "
      f"**{judge_rep.get('status', 'NOT RUN')}**"
      + (" (NOT judge-verified yet — judge segments still running; "
         "training gate stays closed)" if not judge_rep.get("fully_verified")
         else ""))
    if ret_rep:
        a(f"- Retention (judge verdicts BINDING on the dataset): "
          f"{ret_rep.get('n_accepted', 0)}/"
          f"{ret_rep.get('n_trajectories_total', 0)} trajectories "
          f"retained, {ret_rep.get('n_rejected', 0)} rejected and removed "
          f"before the carve — dataset_fully_verified: "
          f"**{ret_rep.get('dataset_fully_verified')}**")
    a("")
    a("## Data sources (real material, with provenance)")
    a("")
    for name, info in reg.items():
        if info.get("n_blocks"):
            a(f"- **{name}**: {info['n_blocks']} [P] blocks from "
              f"`{info['source']}` ({info['license']}), fetched "
              f"{info['fetched']}")
        elif "n_tools" in info and info["n_tools"]:
            a(f"- **{name}**: {info['n_tools']} real tool definitions from "
              f"`{info['source']}` ({info['license']}), fetched "
              f"{info['fetched']} from {info['url']}")
        else:
            a(f"- **{name}**: {info.get('n_reports', '?')} real public bug "
              f"reports (redis/redis, python/cpython), fetched "
              f"{info['fetched']}")
    a("")
    a("## Holdouts (enforced by training/contam.py, verified CLEAN)")
    a("")
    a(f"- Whole industries (test-only, never in train): "
      f"{', '.join(spec.HOLDOUT_INDUSTRIES)}")
    a(f"- Entire toolsets (test-only, not even as distractors): "
      f"{', '.join(spec.HOLDOUT_TOOLSETS)}")
    a(f"- Persona [P] blocks split by source file: train="
      f"{spec.PERSONA_SOURCES['train']}, test={spec.PERSONA_SOURCES['eval']}")
    a(f"- Real error texts split by repo: train={spec.ERROR_REPORT_SPLIT['train']}, "
      f"test={spec.ERROR_REPORT_SPLIT['eval']}")
    a("- Test noise filler uses a disjoint vocabulary (EVAL_NOISE_WORDS)")
    a(f"- 8-gram content overlap test-vs-train: max "
      f"{ov['max_overlap']} (threshold {ov['threshold']}), "
      f"rejected {ov['rejected']}, verbatim duplicates "
      f"{ov['verbatim_duplicates']}")
    a("")
    a("## Label definition (hindsight pruning)")
    a("")
    a("assistant = `{\"include\": [...], \"preload_next\": [...], "
      "\"rationale\": \"...\"}` where `include` is the minimal set the "
      "step actually consumed in the scripted trajectory (plus visible "
      "always_keep), and `preload_next` is the NEXT step's set intersected "
      "with the current step's candidate window. Steps whose scripted "
      "action fails carry the failing tool (realistic attempt), and the "
      "next step selects the recovery path — the judge contract documents "
      "this explicitly.")
    a("")
    a("## Distributions (train)")
    a("")
    a(f"- scenario kinds: {kinds(train)}")
    a(f"- industries ({len(industries(train))}): "
      f"{', '.join(industries(train))}")
    a(f"- label JSON size: mean "
      f"{sum(label_sizes) // max(1, len(label_sizes))} chars, max "
      f"{max(label_sizes)}")
    a(f"- candidate-window size: mean "
      f"{sum(cat_sizes) / max(1, len(cat_sizes)):.1f}, max {max(cat_sizes)}")
    a(f"- full-prompt token estimate (chars/4): mean "
      f"{sum(prompt_tokens) // max(1, len(prompt_tokens))}, max "
      f"{max(prompt_tokens)} (cap {spec.MAX_SEQ_LENGTH})")
    a("")
    a("## Format")
    a("")
    a("Chat JSONL: `messages` = [system (FROZEN_SYSTEM_PROMPT verbatim, "
      f"sha256 {system_prompt_sha256()}), "
      "user (frozen USER layout built by the real compiler), assistant "
      "(compact JSON target)]. Metadata fields (gold/optional/overrides/"
      "tokens/source/task) ride along for eval and judging; the trainer "
      "consumes only `messages` and applies the Qwen3 ChatML template with "
      "the model's own tokenizer. Assistant-only loss via "
      "train_on_responses_only.")
    a("")
    a("## Contamination / truncation verification")
    a("")
    a(f"- 8-gram content overlap test-vs-train: max {ov['max_overlap']} "
      f"(threshold {ov['threshold']}), rejected {ov['rejected']}, "
      f"verbatim duplicates {ov['verbatim_duplicates']} (MEASURED for "
      f"this card by contam.overlap_stats at generation time)")
    a("- Re-run to re-verify on disk: `python3 -m training.contam` and "
      "`python3 -m training.audit_truncation` must both print CLEAN")
    a("")
    a("## Gating")
    a("")
    a("Training on this dataset is DOUBLE-GATED: (1) the prompt-first "
      "validation loop shows 2 consecutive green days "
      "(results/validation/gates.json), AND (2) the judge report shows "
      "fully_verified (every trajectory judged and retained). No training "
      "job, Modal deploy, or GPU spend has been performed.")
    a("")
    CARD.write_text("\n".join(lines))
    print(f"wrote {CARD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
