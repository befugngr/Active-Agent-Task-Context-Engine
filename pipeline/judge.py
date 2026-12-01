"""Stage 3+4 — LLM-as-a-Judge trajectory audit + best-in-class filtering.

EVERY trajectory (group of examples sharing a run_id) is judged by a REAL
model call (the z-ai CLI, or the vLLM endpoint when JIT_MODEL_URL is set).
There is no mock judge, ever: no backend -> exit 2, the judge stage is
recorded as NOT RUN, and the dataset is NOT marked judge-verified.

Judge contract (strict JSON, one call per trajectory):

    {"steps": [{"step": 1, "logic_follows": true, "no_future_leak": true,
                "pruning_complete": true, "no_dead_weight": true}, ...],
     "scores": {"structural_clarity": 8, "realism": 7,
                "edge_case_value": 6},
     "verdict": "accept" | "reject",
     "reason": "one line"}

Stage 3 (logic): accept only if EVERY step passes all four booleans:
  logic_follows    the hindsight include set follows from the step's task,
                   phase, and the previous outcome
  no_future_leak   no step's label depends on information that only becomes
                   available in later steps (future knowledge)
  pruning_complete the include set carries 100% of what the step needs —
                   no missing dependency
  no_dead_weight   every included item is justified; nothing padded

Stage 4 (best-in-class): retain only trajectories whose scores clear the
config thresholds (default: every dimension >= 5 AND mean >= 6.5). Judge
scoring is CONSERVATIVE: an unparseable verdict rejects the trajectory
(retry once, then reject) — a bad judge call must never silently pass data.

Resumable: verdicts checkpoint to data/processed/judge_checkpoints.jsonl
(one line per run_id); --max-calls N stops cleanly (exit 3) like the daily
validation loop; repeated invocations continue from the checkpoint under
the SAME trajectories. The report (judge_report.json) always states the
measured coverage — partial coverage is reported as partial, never rounded
up to "verified".
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .. import spec

EX_DIR = spec.DATA_PROCESSED / "examples"
REPORT = spec.DATA_PROCESSED / "judge_report.json"
CKPT = spec.DATA_PROCESSED / "judge_checkpoints.jsonl"

JUDGE_SYSTEM = (
    "You are an uncompromising data-quality auditor for agent training "
    "sets. You will be shown one multi-step agent trajectory with "
    "hindsight-labeled context selections. For each step you verify four "
    "booleans: logic_follows (the selected items follow from the step's "
    "task and the previous outcome), no_future_leak (the step's label does "
    "not depend on information only available in later steps), "
    "pruning_complete (the selection contains everything the step needs, "
    "no missing dependencies), no_dead_weight (every selected item is "
    "justified, nothing padded). Then score the WHOLE trajectory 1-10 on "
    "structural_clarity, realism, and edge_case_value. Output STRICT JSON "
    'only: {"steps": [{"step": <n>, "logic_follows": <bool>, '
    '"no_future_leak": <bool>, "pruning_complete": <bool>, '
    '"no_dead_weight": <bool>}], "scores": {"structural_clarity": <int>, '
    '"realism": <int>, "edge_case_value": <int>}, "verdict": '
    '"accept"|"reject", "reason": "<one line>"}'
)


# ---------------------------------------------------------------- client
def _raw_chat_zai(prompt: str, system: str, timeout_s: float,
                  min_interval: float, pace: dict) -> str:
    """One real `z-ai chat` call. Returns content text; raises RuntimeError
    with the stderr/rc on failure. AIMD pacing shared with the selector
    client's hygiene rules."""
    if pace["ts"] and min_interval > 0:
        wait = min_interval - (time.monotonic() - pace["ts"])
        if wait > 0:
            time.sleep(wait)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out = tf.name
    cmd = ["z-ai", "chat", "-p", prompt, "-s", system, "-o", out]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout_s)
    finally:
        pass
    if proc.returncode != 0:
        raise RuntimeError(f"z-ai rc={proc.returncode} "
                           f"stderr={proc.stderr[:200]}")
    try:
        data = json.loads(Path(out).read_text())
    finally:
        os.unlink(out)
    pace["ts"] = time.monotonic()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("z-ai returned no choices")
    return (choices[0] or {}).get("message", {}).get("content", "")


def _raw_chat_vllm(prompt: str, system: str, timeout_s: float,
                   min_interval: float, pace: dict) -> str:
    import httpx
    if pace["ts"] and min_interval > 0:
        wait = min_interval - (time.monotonic() - pace["ts"])
        if wait > 0:
            time.sleep(wait)
    url = os.environ["JIT_MODEL_URL"].rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {os.environ.get('JIT_MODEL_KEY', '')}"}
    body = {"model": os.environ.get("JIT_MODEL_NAME", "jit-selector-8b"),
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": 1024}
    r = httpx.post(url, json=body, headers=headers, timeout=timeout_s)
    pace["ts"] = time.monotonic()
    r.raise_for_status()
    data = r.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("vLLM returned no choices")
    return (choices[0] or {}).get("message", {}).get("content", "")


def make_judge_call(timeout_s: float = 180.0):
    """Returns (call_fn, backend_name) or (None, reason) — honest absence."""
    if os.environ.get("JIT_MODEL_URL"):
        pace: dict = {"ts": 0.0}
        return (lambda p, s: _raw_chat_vllm(p, s, timeout_s, 1.0, pace)), \
            "vllm:" + os.environ["JIT_MODEL_URL"]
    import shutil
    if shutil.which(os.environ.get("JIT_ZAI_CLI", "z-ai")):
        pace = {"ts": 0.0}
        return (lambda p, s: _raw_chat_zai(p, s, timeout_s, 1.0, pace)), \
            "zai-cli"
    return None, "no backend (set JIT_MODEL_URL or have the z-ai CLI)"


# ---------------------------------------------------------------- judging
def _traj_prompt(traj: list[dict]) -> str:
    lines = []
    for r in traj:
        user = json.loads(r["user_prompt"])
        names = {e["id"]: e["name"] for e in user.get("catalog", [])}
        inc = [f"{i}({names.get(i, '?')})" for i in r["target"]["include"]]
        pre = [f"{i}({names.get(i, '?')})" for i in
               r["target"]["preload_next"]]
        task = (r.get("task") or user.get("user_message", ""))[:200]
        lines.append(
            f"step {r['step_number']} phase={r['phase']} "
            f"source={r['source']}\n"
            f"  mission (user_message): "
            f"{user.get('user_message', '')[:160]}\n"
            f"  step task: {task}\n"
            f"  last_outcome: {user.get('last_action_outcome', '')[:160]}\n"
            f"  candidates: {', '.join(sorted(names.values())[:24])}\n"
            f"  hindsight_include: {', '.join(inc) or '(empty)'}\n"
            f"  preload_next: {', '.join(pre) or '(empty)'}\n"
            f"  rationale: {r['target']['rationale']}")
    return ("TRAJECTORY (hindsight labels are the TRAINING TARGETS — audit "
            "them; a scripted step may legitimately FAIL: when a step's "
            "outcome is an error, selecting the failing tool is correct "
            "realistic behavior — the error was not knowable in advance "
            "unless a prior outcome revealed it):\n\n" + "\n\n".join(lines) +
            "\n\nAudit every step against the four booleans, score the "
            "trajectory, and output the strict JSON verdict.")


def _parse_verdict(text: str, n_steps: int) -> dict | None:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        return None
    steps = v.get("steps")
    scores = v.get("scores")
    if not isinstance(steps, list) or not isinstance(scores, dict):
        return None
    if len(steps) != n_steps:
        return None
    need = {"structural_clarity", "realism", "edge_case_value"}
    for s in scores.values():
        if not isinstance(s, (int, float)) or not (1 <= s <= 10):
            return None
    if not need.issubset(scores):
        return None
    for s in steps:
        for k in ("logic_follows", "no_future_leak", "pruning_complete",
                  "no_dead_weight"):
            if not isinstance(s.get(k), bool):
                return None
    return v


def _stage3_ok(verdict: dict) -> bool:
    return all(s.get("logic_follows") and s.get("no_future_leak")
               and s.get("pruning_complete") and s.get("no_dead_weight")
               for s in verdict["steps"])


def _stage4_ok(verdict: dict, min_dim: int, min_mean: float) -> bool:
    sc = verdict["scores"]
    vals = [float(sc["structural_clarity"]), float(sc["realism"]),
            float(sc["edge_case_value"])]
    return min(vals) >= min_dim and (sum(vals) / 3) >= min_mean


def load_trajectories() -> dict[str, list[dict]]:
    """All trajectories from the pre-split streams (judge runs BEFORE the
    carve so val and train are judged identically)."""
    runs: dict[str, list[dict]] = {}
    for stream in ("train_stream", "eval_stream", "stress"):
        path = EX_DIR / f"{stream}.examples.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                runs.setdefault(r["run_id"], []).append(r)
    for rid in runs:
        runs[rid].sort(key=lambda r: r["step_number"])
    return runs


def run(limit: int = 0, max_calls: int = 0, min_dim: int = 5,
        min_mean: float = 6.5) -> int:
    call, backend = make_judge_call()
    if call is None:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps({
            "backend": backend, "status": "NOT RUN — no backend",
            "coverage": 0.0,
            "note": "judge verification requires a real model backend; "
                    "it is never faked. Re-run with the z-ai CLI on PATH "
                    "or JIT_MODEL_URL set.",
        }, indent=1))
        print(f"JUDGE: NOT RUN — {backend} (exit 2; nothing faked)")
        return 2

    runs = load_trajectories()
    run_ids = sorted(runs)
    if limit:
        run_ids = run_ids[:limit]

    done: dict[str, dict] = {}
    if CKPT.exists():
        for line in CKPT.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["run_id"]] = rec

    calls_made = 0
    new_records: list[dict] = []
    rejected_parse = 0
    infra_skipped = 0
    for rid in run_ids:
        if rid in done:
            continue
        if max_calls and calls_made >= max_calls:
            print(f"segment budget reached ({max_calls} calls) — checkpoint "
                  f"saved; resume by re-running (exit 3)")
            _flush(new_records, done)
            _write_report(runs, done, backend, coverage_only=True)
            return 3
        traj = runs[rid]
        prompt = _traj_prompt(traj)
        verdict = None
        err = ""
        got_content = False          # a real model response arrived at least once
        for attempt in range(2):           # one retry, then conservative reject
            if max_calls and calls_made >= max_calls:
                break
            try:
                calls_made += 1
                text = call(prompt, JUDGE_SYSTEM)
                got_content = True
                verdict = _parse_verdict(text, len(traj))
                if verdict:
                    break
                err = "unparseable verdict"
            except Exception as e:          # noqa: BLE001
                err = str(e)[:200]
                time.sleep(min(2.0 * (attempt + 1), 10.0))
        if verdict is None:
            if not got_content:
                # INFRASTRUCTURE failure (rate limit / unavailable): NEVER
                # recorded as a data rejection — the trajectory stays
                # unjudged and a later segment retries it
                infra_skipped += 1
                continue
            rejected_parse += 1
            verdict = {"steps": [], "scores": {}, "verdict": "reject",
                       "reason": f"judge unparseable: {err}"}
        rec = {"run_id": rid, "verdict": verdict,
               "stage3_ok": _stage3_ok(verdict) if verdict["steps"] else False,
               "stage4_ok": _stage4_ok(verdict, min_dim, min_mean)
               if verdict.get("scores") else False,
               "n_steps": len(traj)}
        done[rid] = rec
        new_records.append(rec)

    _flush(new_records, done)
    _write_report(runs, done, backend)
    n = len(done)
    n_s3 = sum(1 for r in done.values() if r["stage3_ok"])
    n_s4 = sum(1 for r in done.values() if r["stage3_ok"] and r["stage4_ok"])
    print(f"JUDGE [{backend}]: {n}/{len(runs)} trajectories judged "
          f"({calls_made} calls, {rejected_parse} unparseable-rejected, "
          f"{infra_skipped} infra-skipped-for-retry)")
    print(f"  stage 3 (logic/pruning) accepted: {n_s3}")
    print(f"  stage 4 (best-in-class, min_dim {min_dim} / mean {min_mean}) "
          f"retained: {n_s4}")
    return 0


def _flush(new_records: list[dict], done: dict) -> None:
    if not new_records:
        return
    with CKPT.open("a") as f:
        for rec in new_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_report(runs: dict, done: dict, backend: str,
                  coverage_only: bool = False) -> None:
    total_runs = len(runs)
    judged = len(done)
    n_s3 = sum(1 for r in done.values() if r["stage3_ok"])
    n_s4 = sum(1 for r in done.values() if r["stage3_ok"] and r["stage4_ok"])
    rejected = [rid for rid, r in done.items()
                if not (r["stage3_ok"] and r["stage4_ok"])]
    REPORT.write_text(json.dumps({
        "backend": backend,
        "status": "complete" if judged >= total_runs else "partial",
        "n_trajectories": total_runs,
        "n_judged": judged,
        "coverage": round(judged / max(1, total_runs), 4),
        "stage3_accepted": n_s3,
        "stage4_retained": n_s4,
        "rejected_run_ids": rejected[:200],
        "fully_verified": judged >= total_runs and n_s4 == judged,
        "note": ("partial coverage is PARTIAL — the dataset is not "
                 "judge-verified until coverage is 1.0 and every retained "
                 "trajectory passed both stages"),
    }, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="judge only the first N trajectories (0 = all)")
    ap.add_argument("--max-calls", type=int, default=0,
                    help="stop cleanly after N model calls (exit 3; "
                         "resumable)")
    ap.add_argument("--min-dim", type=int, default=5)
    ap.add_argument("--min-mean", type=float, default=6.5)
    args = ap.parse_args()
    sys.exit(run(limit=args.limit, max_calls=args.max_calls,
                 min_dim=args.min_dim, min_mean=args.min_mean))
