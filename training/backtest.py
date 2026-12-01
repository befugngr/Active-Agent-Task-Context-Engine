"""Backtest + forward-test harness for a candidate selector checkpoint.

Backtest: replays every recorded validation day in
results/validation/*.json — regenerating the SAME deterministic scenarios
from each file's seed and re-running the full engine (wipe -> swap-in ->
model select -> enforce -> fetch -> assemble -> preload) with the
candidate backend — then compares the fresh aggregates against the
recorded ones. A candidate that changed behavior on recorded days is
flagged.

Forward test: runs 3 FRESH daily scenario sets (seeds recorded below,
never used anywhere else) through the engine with the candidate.

Verdict (blunt, from measured numbers only):
  backtest GREEN + forward GREEN  -> shippable candidate
  backtest GREEN + forward RED    -> OVERFIT, not shipped
  backtest RED                    -> regression, not shipped

Usage (full runs belong to the gated phase, when the 8B is served):
    python3 -m training.backtest --backend zai --limit 5 --forward-limit 3
    python3 -m training.backtest --backend http://... --full
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from compiler import StepState  # noqa: E402
from engine import JitEngine  # noqa: E402
from model import make_model_backend  # noqa: E402
from validation.grade import aggregate, check_gates, grade_step  # noqa: E402
from validation.scenarios import generate_day  # noqa: E402

RESULTS = ROOT / "results" / "validation"

# Forward-test seeds: fixed, recorded, disjoint from every dataset-build
# seed (asserted below) — a forward test that replays training scenarios
# could never detect overfit.
FORWARD_SEEDS = [91000113, 91000114, 91000115]

from . import spec as _spec  # noqa: E402

assert not (set(FORWARD_SEEDS) & {_spec.TRAIN_SEED, _spec.EVAL_SEED,
                                  _spec.STRESS_SEED}), \
    "FORWARD_SEEDS must be disjoint from the dataset build seeds"


def _run_day(scenarios, backend) -> dict:
    rows = []
    for sc in scenarios:
        engine = JitEngine(sc.catalog, sc.policy, backend)
        engine.set_run_intent(sc.run_id, sc.intent)
        prev_outcome, prev_err = "", False
        for st in sc.steps:
            state = StepState(run_id=sc.run_id,
                              step_number=st.step_number,
                              agent_name=sc.industry,
                              framework="custom", phase=st.phase,
                              user_message=sc.intent,
                              last_action_outcome=prev_outcome)
            result = engine.begin_step(state, last_was_error=prev_err)
            rows.append(grade_step(sc, st, result, engine))
            prev_outcome = st.outcome_text
            prev_err = st.is_error
    agg = aggregate(rows)
    return {"aggregates": agg, "gates": check_gates(agg), "n_rows":
            len(rows)}


def backtest(backend, limit: int) -> list[dict]:
    reports = []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "gates.json" or path.name.startswith("."):
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        seed = data.get("seed")
        n_scen = data.get("params", {}).get("n_scenarios")
        if seed is None or n_scen is None:
            continue
        scenarios = generate_day(n_scen, seed)
        if limit:
            scenarios = scenarios[:limit]
        fresh = _run_day(scenarios, backend)
        rec_agg = data["aggregates"]
        delta = {
            k: round(fresh["aggregates"].get(k, 0) - rec_agg.get(k, 0), 4)
            for k in ("json_validity", "critical_recall", "precision",
                      "token_reduction", "override_obedience")
        }
        reports.append({
            "file": path.name, "seed": seed, "n_rows": fresh["n_rows"],
            "recorded": {k: rec_agg.get(k) for k in delta},
            "fresh": {k: fresh["aggregates"].get(k) for k in delta},
            "delta": delta,
            "fresh_all_green": fresh["gates"]["_all_green"],
        })
        print(f"[backtest] {path.name}: delta={delta} "
              f"all_green={fresh['gates']['_all_green']}")
    return reports


def forward(backend, per_day: int) -> list[dict]:
    reports = []
    for seed in FORWARD_SEEDS:
        scenarios = generate_day(per_day, seed)
        run = _run_day(scenarios, backend)
        reports.append({"seed": seed, "n_rows": run["n_rows"],
                        "aggregates": {
                            k: run["aggregates"][k]
                            for k in ("json_validity", "critical_recall",
                                      "precision", "token_reduction",
                                      "override_obedience")},
                        "all_green": run["gates"]["_all_green"]})
        print(f"[forward] seed {seed}: "
              f"{reports[-1]['aggregates']} "
              f"all_green={run['gates']['_all_green']}")
    return reports


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="zai")
    ap.add_argument("--limit", type=int, default=5,
                    help="scenarios per recorded day for the backtest")
    ap.add_argument("--forward-limit", type=int, default=3,
                    help="scenarios per forward day (full run when the 8B "
                         "is served: 60)")
    ap.add_argument("--skip-forward", action="store_true")
    args = ap.parse_args()

    import os
    if args.backend != "zai":
        os.environ["JIT_MODEL_URL"] = args.backend
    backend = make_model_backend()
    if backend is None:
        print("FATAL: no backend available")
        return 2
    if hasattr(backend, "min_interval_s"):
        backend.min_interval_s = 1.25

    bt = backtest(backend, args.limit)
    fw = [] if args.skip_forward else forward(backend, args.forward_limit)

    bt_green = all(r["fresh_all_green"] for r in bt) if bt else False
    fw_green = all(r["all_green"] for r in fw) if fw else False
    verdict = ("BACKTEST RED -> regression, not shipped" if not bt_green
               else "OVERFIT: backtest green, forward red — NOT shipped"
               if not fw_green else "SHIPPABLE: backtest + forward green")
    print(f"\nVERDICT: {verdict}")
    out = {"backtest": bt, "forward": fw,
           "backtest_green": bt_green, "forward_green": fw_green,
           "verdict": verdict}
    out_path = ROOT / "training" / "data" / "backtest-report.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"report: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
