"""五网络、四中等扰动的严格试跑；量测 H=150 截断和完整计划时间。"""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.capability_evaluation.algorithms import search
from ssw.experiments.capability_evaluation.problem import CapabilityEvaluationProblem
from ssw.experiments.common.candidate_catalog import build_catalog
from ssw.experiments.common.case_study import generate_case
from ssw.experiments.capability_evaluation.recovery_evaluator import execute_recovery
from ssw.experiments.capability_evaluation.runner import ALGORITHMS, ALL_SCENARIOS, MEDIUM
from ssw.experiments.capability_evaluation.scenarios import make_scenario
from ssw.experiments.capability_evaluation.storage import source_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/capability_evaluation/revision_pilot"))
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1001, 1006)))
    parser.add_argument("--candidate-limit", type=int, default=512)
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--trial-horizon", type=float, default=150.0)
    parser.add_argument("--scenarios", nargs="+", choices=ALL_SCENARIOS,
                        default=list(MEDIUM))
    args = parser.parse_args()
    records = []
    catalog_stats = []
    for seed in args.seeds:
        case = generate_case(seed)
        bundle = case.bundle
        scenarios = {name: make_scenario(bundle.network, bundle.initial_state,
                                         name, seed=seed * 100 + ALL_SCENARIOS.index(name))
                     for name in args.scenarios}
        targets = tuple(sorted({tid for scenario in scenarios.values()
                                for tid in scenario.affected}))
        started = perf_counter()
        catalog = build_catalog(bundle.network, seed=seed,
                                per_type_limit=args.candidate_limit,
                                targets=targets)
        catalog_stats.append(dict(seed=seed,
                                  build_seconds=perf_counter() - started,
                                  total_candidates=sum(catalog.counts.values()),
                                  retained_candidates=sum(map(len, catalog.loops.values())),
                                  sampled=catalog.sampled))
        for name, scenario in scenarios.items():
            problem = CapabilityEvaluationProblem(bundle.network, scenario.damaged_state,
                                    scenario.affected, catalog)
            for algorithm in ALGORITHMS:
                repeats = 3 if algorithm in ("RA", "GA", "ACO") else 1
                for repeat in range(repeats):
                    algorithm_seed = (seed * 10_000
                                      + ALL_SCENARIOS.index(name) * 100
                                      + (ALGORITHMS.index(algorithm) + 1) * 10
                                      + repeat)
                    result = search(problem, algorithm, seed=algorithm_seed,
                                    budget=args.budget)
                    full = execute_recovery(bundle, scenario, result.plan,
                                            horizon=1000.0)
                    trial = execute_recovery(bundle, scenario, result.plan,
                                             horizon=args.trial_horizon)
                    records.append(dict(seed=seed, scenario=name,
                                        algorithm=algorithm, repeat=repeat,
                                        algorithm_seed=algorithm_seed,
                                        plan_P=result.best_p,
                                        evaluations=result.evaluations,
                                        Tcpu=result.cpu_seconds,
                                        complete_time=full.trace.final_state.time
                                        - scenario.damaged_state.time,
                                        full_plan_completed=full.plan_completed,
                                        trial_plan_completed=trial.plan_completed,
                                        trial_status=trial.status,
                                        trial_Q=(trial.evaluation.metrics.Q
                                                 if trial.evaluation else None)))
        print(f"pilot seed={seed} completed", flush=True)
    completed = sorted(row["complete_time"] for row in records
                       if row["full_plan_completed"])
    p95 = completed[math.ceil(.95 * len(completed)) - 1] if completed else None
    recommended = (max(args.trial_horizon,
                       math.ceil(p95 * 1.2 / 10) * 10)
                   if p95 is not None else None)
    result = dict(seeds=args.seeds, scenarios=args.scenarios, budget=args.budget,
                  candidate_per_type_limit=args.candidate_limit,
                  exploratory_budget_resample=False,
                  trial_horizon=args.trial_horizon,
                  p95_complete_time=p95,
                  recommended_horizon_with_20pct_margin=recommended,
                  n_runs=len(records),
                  n_trial_truncated=sum(not row["trial_plan_completed"] for row in records),
                  n_full_truncated=sum(not row["full_plan_completed"] for row in records),
                  catalog_stats=catalog_stats, runs=records)
    result["status"] = ("PASS" if args.seeds == list(range(1001, 1006))
                        and args.scenarios == ["A30"] and args.budget == 5000
                        and args.candidate_limit == 1024
                        and args.trial_horizon == 160.0
                        and result["n_trial_truncated"] == 0
                        and result["n_full_truncated"] == 0
                        and max(row["complete_time"] for row in records) < 160
                        else "FAIL")
    result["source_sha256"] = source_hashes()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pilot.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("runs", "catalog_stats")}, indent=2,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
