"""五网络最大故障预实验，报告完成时间的经验95%分位数。"""

from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.experiments.algorithms import SearchProblem, build_catalog, search
from ssw.experiments.case_study import generate_case
from ssw.experiments.recovery_executor import execute_recovery
from ssw.experiments.scenarios import make_scenario


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/chapter4_pilot_256"))
    output = parser.parse_args().output
    times = []
    records = []
    for seed in range(1001, 1006):
        case = generate_case(seed, exploratory_budget_resample=True)
        bundle = case.bundle
        scenario = make_scenario(bundle.network, bundle.initial_state,
                                 "A30", seed=seed * 100)
        catalog = build_catalog(bundle.network, seed=seed, per_type_limit=256)
        problem = SearchProblem(bundle.network, scenario.damaged_state,
                                scenario.affected, catalog)
        for algorithm in ("RA", "Greedy", "GA", "ACO"):
            repeats = 3 if algorithm in ("RA", "GA", "ACO") else 1
            for repeat in range(repeats):
                result = search(problem, algorithm,
                                seed=seed * 10_000 + ("RA", "Greedy", "GA", "ACO").index(
                                    algorithm) * 10 + repeat, budget=5000)
                run = execute_recovery(bundle, scenario, result.plan, horizon=1000)
                time = run.trace.final_state.time - scenario.damaged_state.time
                times.append(time)
                records.append(dict(seed=seed, algorithm=algorithm, repeat=repeat,
                                    completion_time=time,
                                    recovery_completed=run.recovery_completed,
                                    status=run.status))
        print(f"pilot seed={seed} completed", flush=True)
    ordered = sorted(times)
    p95 = ordered[int(.95 * (len(ordered) - 1))]
    recommendation = 40 if p95 > 30 else 30
    result = dict(p95_completion=p95, recommended_horizon=recommendation,
                  sample_count=len(times), exploratory_budget_resample=True,
                  candidate_per_type_limit=256, runs=records)
    output.mkdir(parents=True, exist_ok=True)
    (output / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "runs"},
                     indent=2))


if __name__ == "__main__":
    main()
