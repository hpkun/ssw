"""核查候选保留规模对 P 最优见证的影响；不改变正式算法预算。"""

from pathlib import Path
import csv
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.experiments.algorithms import SearchProblem, build_catalog, search
from ssw.experiments.case_study import generate_case
from ssw.experiments.scenarios import make_scenario


def main() -> None:
    rows = []
    for seed in (1001, 1002, 1003):
        case = generate_case(seed)
        bundle = case.bundle
        scenario = make_scenario(bundle.network, bundle.initial_state,
                                 "B", seed=seed * 100 + 3)
        for limit in (16, 64, 256):
            catalog = build_catalog(bundle.network, seed=seed,
                                    per_type_limit=limit)
            problem = SearchProblem(bundle.network, scenario.damaged_state,
                                    scenario.affected, catalog)
            for algorithm in ("RA", "Greedy", "GA", "ACO"):
                result = search(problem, algorithm,
                                seed=seed * 100 + ("RA", "Greedy", "GA", "ACO").index(
                                    algorithm), budget=5000)
                rows.append(dict(seed=seed, candidate_limit=limit,
                                 total_candidates=sum(catalog.counts.values()),
                                 retained_candidates=sum(map(len, catalog.loops.values())),
                                 healthy_candidates=sum(map(len, problem.options.values())),
                                 algorithm=algorithm, best_P=result.best_p,
                                 evaluations=result.evaluations,
                                 Tcpu=result.cpu_seconds))
            print(f"seed={seed}, limit={limit} completed", flush=True)
    output = Path("outputs/chapter4_candidate_sensitivity")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "candidate_sensitivity.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("{seed} | {candidate_limit} | {algorithm} | {retained_candidates}/{total_candidates} | {best_P:.6f}".format(**row))


if __name__ == "__main__":
    main()
