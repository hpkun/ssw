"""Run the paper's local patching algorithm on the synthetic SDIT case."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from math import sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.experiments.case_study import generate_case
from ssw.experiments.patching import PatchConfig, search_patching
from ssw.experiments.recovery_executor import execute_recovery
from ssw.experiments.scenarios import make_scenario


def main() -> None:
    parser = argparse.ArgumentParser(description="SDIT adaptation of TM-INSGA-III")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--nodes", type=int, choices=(68, 136, 204), default=68)
    parser.add_argument("--scenario", choices=("A10", "A20", "A30", "B",
                                                 "C05", "C10", "C15", "D"), default="B")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--horizon", type=float, default=120)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    case = generate_case(args.seed, args.nodes)
    bundle = case.bundle
    scenario = make_scenario(bundle.network, bundle.initial_state, args.scenario,
                             seed=args.seed * 100 + 1)
    config = PatchConfig(radius=args.radius, max_distance=150 * sqrt(args.nodes / 136),
                         population_size=args.population, generations=args.generations)
    result = search_patching(bundle.network, bundle.initial_state,
                             scenario.damaged_state, scenario.affected,
                             seed=args.seed, config=config)
    # A concrete plan is needed by the sequential executor. This policy prefers
    # recovered task weight, then the paper's resource cost and path delay.
    chosen = min(result.solutions, key=lambda item: (-item.task_recovery,
                                                     item.resource_cost, item.task_delay))
    run = execute_recovery(bundle, scenario, chosen.plan, horizon=args.horizon)
    record = {
        "seed": args.seed, "network_nodes": args.nodes, "scenario": args.scenario,
        "affected": list(scenario.affected), "config": asdict(config),
        "patch_centers": sorted(result.zone.centers),
        "replacement_nodes": sorted(result.zone.replacement_nodes),
        "pareto_solutions": [
            {"task_recovery": item.task_recovery,
             "resource_cost": item.resource_cost, "task_delay": item.task_delay,
             "network_effectiveness": item.network_effectiveness,
             "plan": {tid: loop.loop_id if loop else None
                      for tid, loop in item.plan.items()}}
            for item in result.solutions],
        "evaluations": result.evaluations, "cpu_seconds": result.cpu_seconds,
        "selected_status": run.status,
        "selected_metrics": asdict(run.evaluation.metrics) if run.evaluation else None,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    else:
        print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
