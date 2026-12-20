"""按相同网络、扰动和搜索预算比较 K=128/256/512 的候选敏感性。"""

import argparse
from pathlib import Path
import csv
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.capability_evaluation.algorithms import search
from ssw.experiments.capability_evaluation.problem import CapabilityEvaluationProblem
from ssw.experiments.common.candidate_catalog import build_catalog
from ssw.experiments.common.case_study import generate_case
from ssw.experiments.capability_evaluation.runner import ALGORITHMS, ALL_SCENARIOS
from ssw.experiments.capability_evaluation.scenarios import make_scenario
from ssw.experiments.capability_evaluation.storage import source_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1001, 1006)))
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--limits", nargs="+", type=int,
                        default=[128, 256, 512])
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/capability_evaluation/candidate_sensitivity"))
    args = parser.parse_args()
    rows = []
    for seed in args.seeds:
        case = generate_case(seed)
        bundle = case.bundle
        scenarios = {name: make_scenario(bundle.network, bundle.initial_state,
                                         name, seed=seed * 100 + (3 if name == "B" else 7))
                     for name in ("B", "D")}
        targets = tuple(sorted({tid for scenario in scenarios.values()
                                for tid in scenario.affected}))
        for limit in args.limits:
            catalog = build_catalog(bundle.network, seed=seed,
                                    per_type_limit=limit, targets=targets)
            for name, scenario in scenarios.items():
                problem = CapabilityEvaluationProblem(bundle.network, scenario.damaged_state,
                                        scenario.affected, catalog)
                for algorithm in ALGORITHMS:
                    algorithm_seed = (seed * 10_000
                                      + ALL_SCENARIOS.index(name) * 100
                                      + (ALGORITHMS.index(algorithm) + 1) * 10)
                    result = search(problem, algorithm,
                                    seed=algorithm_seed, budget=args.budget)
                    rows.append(dict(seed=seed, scenario=name,
                                     candidate_limit=limit,
                                     total_candidates=sum(catalog.counts.values()),
                                     examined_candidates=sum(catalog.counts.values()),
                                     retained_candidates=sum(map(len, catalog.loops.values())),
                                     sampled=catalog.sampled, truncated=False,
                                     sampling_seed=seed,
                                     sampling_rule="top_half_plus_reservoir",
                                     healthy_candidates=sum(map(len, problem.options.values())),
                                     algorithm=algorithm, algorithm_seed=algorithm_seed,
                                     best_P=result.best_p,
                                     evaluations=result.evaluations,
                                     Tcpu=result.cpu_seconds))
            print(f"seed={seed}, limit={limit} completed", flush=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / "candidate_sensitivity.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    expected = len(args.seeds) * len(args.limits) * 2 * len(ALGORITHMS)
    complete = (len(rows) == expected and len(set(
        (row["seed"], row["scenario"], row["candidate_limit"], row["algorithm"])
        for row in rows)) == expected)
    summary = dict(status="PASS" if complete else "FAIL", seeds=args.seeds,
                   limits=args.limits, budget=args.budget, scenarios=["B", "D"],
                   sampling_rule="top_half_plus_reservoir",
                   source_sha256=source_hashes(),
                   csv_sha256=hashlib.sha256((output / "candidate_sensitivity.csv")
                                      .read_bytes()).hexdigest(), rows=len(rows))
    (output / "candidate_sensitivity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print("{seed} | {scenario} | {candidate_limit} | {algorithm} | {retained_candidates}/{total_candidates} | {best_P:.6f}".format(**row))


if __name__ == "__main__":
    main()
