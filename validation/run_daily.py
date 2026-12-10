"""The daily prompt-first validation run (driven by the 04:00 America/Los_Angeles cron job).

    python3 -m validation.run_daily [--steps 60] [--date YYYY-MM-DD]
                                    [--smoke] [--min-interval 1.25]

Rules encoded here (non-negotiable):
  - fresh seeds: derived from (date, nonce), checked against every prior
    results file - a seed is NEVER reused across days
  - real model calls only (JIT_MODEL_URL vLLM endpoint, else the z-ai CLI);
    no backend -> exit 2, no run happens, nothing is faked
  - per-step raw outcomes are written in full; aggregates recompute from
    them; gates are evaluated from the aggregates only
  - results: results/validation/<date>.json (or <date>-smoke.json) and the
    cumulative gates.json (consecutive-green counter)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import JitEngine  # noqa: E402
from compiler import StepState  # noqa: E402
from model import make_model_backend  # noqa: E402
from .grade import aggregate, check_gates, grade_step  # noqa: E402
from .scenarios import generate_day  # noqa: E402


def _derive_seed(date: str, prior_seeds: set[int]) -> tuple[int, int]:
    import hashlib
    nonce = 0
    while True:
        h = hashlib.sha256(f"jit-validation:{date}:{nonce}".encode()).hexdigest()
        seed = int(h[:16], 16)
        if seed not in prior_seeds:
            return seed, nonce
        nonce += 1


def _prior_seeds(out_dir: Path) -> set[int]:
    seeds: set[int] = set()
    if not out_dir.exists():
        return seeds
    for p in out_dir.glob("*.json"):
        # skip the cumulative gates file AND hidden per-scenario resume
        # checkpoints (dotfiles match pathlib globs; their seed must not
        # shift the day's seed derivation or resume breaks)
        if p.name == "gates.json" or p.name.startswith("."):
            continue
        try:
            data = json.loads(p.read_text())
            if "seed" in data:
                seeds.add(int(data["seed"]))
        except (json.JSONDecodeError, OSError, ValueError):
            continue
    return seeds


def _stats_baseline(model) -> dict:
    """Scalar values + list lengths of the backend stats (per process)."""
    out: dict = {}
    for k, v in model.stats.items():
        out[k] = len(v) if isinstance(v, list) else v
    return out


def _accumulate(model, base: dict, acc: dict) -> dict:
    """Accumulate this process's model-stat deltas since `base` into `acc`."""
    for k, v in model.stats.items():
        if isinstance(v, list):
            acc.setdefault(k, []).extend(v[base[k]:])
            base[k] = len(v)
        elif isinstance(v, (int, float)) and isinstance(base.get(k), (int, float)):
            if k in ("calls", "retries", "failures"):
                acc[k] = acc.get(k, 0) + (v - base[k])
            base[k] = v
        elif isinstance(v, str):
            if v:
                acc[k] = v
            base[k] = v
    return acc


def _acc_model_stats(acc: dict) -> dict:
    lat = acc.get("latency_ms", []) or []
    return {
        "calls": acc.get("calls", 0),
        "retries": acc.get("retries", 0),
        "failures": acc.get("failures", 0),
        "last_error": acc.get("last_error", ""),
        "latency_ms_p50": (sorted(lat)[len(lat) // 2] if lat else None),
        "model": acc.get("model", ""),
    }


def run(steps: int, date: str, smoke: bool, min_interval: float,
        out_dir: Path, resume: bool = False, max_calls: int = 0) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    prior = _prior_seeds(out_dir)
    suffix = "-smoke" if smoke else ""
    # A started day continues under ITS seed: if exactly one checkpoint
    # exists for this date, adopt its seed (the day's scenarios regenerate
    # deterministically from it). Ambiguity is a loud error, never a silent
    # pick; a fresh start (no --resume) wipes all of the date's checkpoints.
    ckpt_files = sorted(out_dir.glob(f".resume-{date}{suffix}-*.json"))
    seed: int
    nonce: int
    if resume and len(ckpt_files) == 1:
        seed = int(ckpt_files[0].stem.rsplit("-", 1)[1])
        nonce = -1   # adopted from the checkpoint (day already started)
    elif resume and len(ckpt_files) > 1:
        print("FATAL: multiple resume checkpoints for this date - resolve "
              "manually (delete the stale ones); never picking silently:")
        for f in ckpt_files:
            print(f"  {f}")
        return 4
    else:
        if not resume:
            for f in ckpt_files:
                f.unlink()
        seed, nonce = _derive_seed(date, prior)

    model = make_model_backend()
    if model is None:
        print("FATAL: no model backend (set JIT_MODEL_URL or have the z-ai "
              "CLI on PATH). No run performed, nothing faked.")
        return 2
    backend = ("vllm:" + getattr(model, "base_url", ""))
    if hasattr(model, "cli"):
        backend = f"zai-cli:{model.cli}"
    if hasattr(model, "min_interval_s"):
        model.min_interval_s = min_interval
        # ZaiClient snapshots base_interval_s/cur_interval_s from the
        # configured floor in __init__ (env default 0 disables pacing).
        # Setting min_interval_s alone left the AIMD floor at 0 for the
        # whole run (audit finding, 2026-11-29: sum(model_ms) on
        # 2026-11-22 was 285 s < the ~486 s a live 3.5 s floor implies),
        # so the documented --min-interval pacing never ran. Sync all
        # three so the floor and AIMD doubling actually engage.
        for attr in ("base_interval_s", "cur_interval_s"):
            if hasattr(model, attr):
                setattr(model, attr, min_interval)

    scenarios = generate_day(steps, seed)
    if smoke:
        scenarios = scenarios[:10]

    # ---- crash-tolerant resume -----------------------------------------
    # Same seed -> same deterministic day. A checkpoint stores completed
    # scenarios' rows + accumulated model stats; --resume continues from it
    # (rate-limit kills / sandbox process recycling must not fake a run or
    # lose one). A fresh start (no --resume) discards any stale checkpoint.
    ckpt_path = out_dir / f".resume-{date}{suffix}-{seed}.json"
    rows: list[dict] = []
    scen_rows: list[dict] = []
    window_stats = {"stored": 0, "hits": 0, "misses": 0, "guard_step": 0,
                    "guard_intent": 0, "guard_error": 0, "guard_ttl": 0}
    acc: dict = {}
    done = 0
    segments = 1
    if resume and ckpt_path.exists():
        try:
            ck = json.loads(ckpt_path.read_text())
        except json.JSONDecodeError:
            ck = {}
        if (ck.get("seed") == seed and ck.get("n_scenarios") == len(scenarios)
                and isinstance(ck.get("done"), int)):
            rows = ck["rows"]
            scen_rows = ck["scen_rows"]
            window_stats = ck["window_stats"]
            acc = ck["model_acc"]
            done = ck["done"]
            segments = ck.get("segments", 1) + 1
            print(f"resuming from checkpoint: {done}/{len(scenarios)} "
                  f"scenarios already recorded (segment {segments})")
    elif ckpt_path.exists():
        ckpt_path.unlink()
    base = _stats_baseline(model)
    calls_at_start = int(model.stats.get("calls", 0))

    print(f"validation run  date={date} smoke={smoke} steps={len(scenarios)} "
          f"scenarios seed={seed} (nonce {nonce if nonce >= 0 else 'adopted-from-checkpoint'}, "
          f"prior seeds: {len(prior)})")
    print(f"model backend: {backend}")
    if max_calls:
        print(f"segment budget: stop cleanly after {max_calls} model calls "
              f"this segment (shared-API burst hygiene)")

    def _save_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "seed": seed, "n_scenarios": len(scenarios), "done": done,
            "rows": rows, "scen_rows": scen_rows,
            "window_stats": window_stats, "model_acc": acc,
            "segments": segments}, ensure_ascii=False))
        tmp.rename(ckpt_path)

    for i, sc in enumerate(scenarios, start=1):
        if i <= done:
            continue
        engine = JitEngine(sc.catalog, sc.policy, model)
        engine.set_run_intent(sc.run_id, sc.intent)
        srows = []
        prev_outcome, prev_err = "", False
        for st in sc.steps:
            state = StepState(run_id=sc.run_id, step_number=st.step_number,
                              agent_name=sc.industry, framework="custom",
                              phase=st.phase, user_message=sc.intent,
                              last_action_outcome=prev_outcome)
            result = engine.begin_step(state, last_was_error=prev_err)
            row = grade_step(sc, st, result, engine)
            rows.append(row)
            srows.append(row)
            prev_outcome = st.outcome_text
            prev_err = st.is_error
        for k in window_stats:
            window_stats[k] += engine.window.stats.get(k, 0)
        scen_rows.append({"run_id": sc.run_id, "industry": sc.industry,
                          "kind": sc.kind, "intent": sc.intent,
                          "steps": srows})
        kinds = ",".join(r["selection_source"][:1] for r in srows)
        print(f"  [{i:02d}/{len(scenarios)}] {sc.run_id}: "
              f"src={kinds} recall="
              f"{sum(r['critical_recall'] for r in srows)/len(srows):.2f}")
        done = i
        _accumulate(model, base, acc)
        _save_ckpt()
        if max_calls and int(model.stats.get("calls", 0)) - calls_at_start \
                >= max_calls and i < len(scenarios):
            print(f"segment call budget reached after {i}/{len(scenarios)} "
                  f"scenarios - checkpoint saved, resume with --resume")
            return 3

    agg = aggregate(rows)
    gates = check_gates(agg)
    ckpt_path.unlink(missing_ok=True)

    payload = {
        "date": date,
        "smoke": smoke,
        "seed": seed,
        "seed_nonce": nonce,
        "params": {
            "n_scenarios": len(scenarios), "n_steps": len(rows),
            "min_interval_s": min_interval, "backend": backend,
            "resumed": segments > 1, "resume_segments": segments,
        },
        "aggregates": agg,
        "gates": gates,
        "preload_window_stats": window_stats,
        "model_stats": _acc_model_stats(acc),
        "scenarios": scen_rows,
    }
    suffix = "-smoke" if smoke else ""
    out_file = out_dir / f"{date}{suffix}-{seed}.json"
    out_file.write_text(json.dumps(payload, indent=1, ensure_ascii=False))

    # cumulative gates file (consecutive-green counter)
    gates_file = out_dir / "gates.json"
    cum = {"days": {}}
    if gates_file.exists():
        try:
            cum = json.loads(gates_file.read_text())
        except json.JSONDecodeError:
            cum = {"days": {}}
    key = f"{date}{suffix}-{seed}"
    cum["days"][key] = {
        "all_green": gates["_all_green"],
        "json_validity": agg["json_validity"],
        "critical_recall": agg["critical_recall"],
        "precision": agg["precision"],
        "token_reduction": agg["token_reduction"],
        "override_obedience": agg["override_obedience"],
        "static_p99_ms": agg["static_p99_ms"],
        "model_p99_ms": agg["model_p99_ms"],
    }
    if smoke:
        cum["smoke_note"] = (f"{key}: smoke run - does NOT count toward "
                             f"the 2-consecutive-green training gate")
    # streak over unique DATES (the last non-smoke entry of each date speaks
    # for that date; same-day iterations never inflate the day count)
    by_date: dict[str, dict] = {}
    for k in sorted(cum["days"]):
        if "smoke" in k:
            continue
        by_date[k[:10]] = cum["days"][k]
    streak = 0
    for d in sorted(by_date, reverse=True):
        if by_date[d]["all_green"]:
            streak += 1
        else:
            break
    cum["consecutive_green"] = streak
    gates_file.write_text(json.dumps(cum, indent=1, ensure_ascii=False))

    # ---- honest report -------------------------------------------------
    print(f"\n==== {date}{suffix} validation ({len(rows)} steps, "
          f"seed {seed}) ====")
    print(f"  json_validity     {agg['json_validity']:.4f}")
    print(f"  critical_recall   {agg['critical_recall']:.4f} "
          f"(before net {agg['critical_recall_before_net']:.4f})")
    print(f"  precision         {agg['precision']:.4f}")
    print(f"  token_reduction   {agg['token_reduction']:.4f}")
    print(f"  override_obedience {agg['override_obedience']:.4f} "
          f"violations={agg['override_violations'] or 'none'}")
    print(f"  preload_hit_rate  {agg['preload_hit_rate']:.4f}")
    print(f"  static  p50/p99   {agg['static_p50_ms']:.3f} / "
          f"{agg['static_p99_ms']:.3f} ms")
    print(f"  model   p50/p99   {agg['model_p50_ms']:.1f} / "
          f"{agg['model_p99_ms']:.1f} ms")
    print("  gates:")
    for name, g in gates.items():
        if name.startswith("_"):
            continue
        print(f"    {'GREEN' if g['pass'] else 'RED  '} {name} "
              f"{g['value']:.4f} {g['op']} {g['target']}")
    print(f"  all gates green: {gates['_all_green']} "
          f"(consecutive green days: {streak})")
    print(f"  results: {out_file}")
    if agg["override_violations"]:
        print("  OVERRIDE VIOLATIONS PRESENT - compiler bug, fix before "
              "anything else:")
        for v in agg["override_violations"]:
            print(f"    - {v}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--min-interval", type=float, default=1.25)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "validation"))
    ap.add_argument("--resume", action="store_true",
                    help="continue a killed run from its per-scenario "
                         "checkpoint (same seed, same deterministic day)")
    ap.add_argument("--max-calls", type=int, default=0,
                    help="stop cleanly between scenarios after this many "
                         "model calls in this segment (exit 3; shared-API "
                         "burst hygiene - pair with --resume)")
    args = ap.parse_args()
    date = args.date or datetime.now().strftime("%Y-%m-%d")
    return run(args.steps, date, args.smoke, args.min_interval,
               Path(args.out_dir), resume=args.resume,
               max_calls=args.max_calls)


if __name__ == "__main__":
    sys.exit(main())
