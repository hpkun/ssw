"""Check the explicit global candidate sampling limit before a formal comparison."""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.common.candidate_catalog import build_catalog
from ssw.experiments.common.case_study import generate_case
from ssw.experiments.reconstruction_algorithm.patching import (PatchConfig, build_patch_catalog,
                                      build_patch_zone, prepare_patching,
                                      search_patching)
from ssw.experiments.reconstruction_algorithm.metrics import (common_scale, empirical_front,
                                              quality, representative, trr)
from ssw.experiments.reconstruction_algorithm.runner import _csv, _merge_global_local
from ssw.experiments.reconstruction_algorithm.scenarios import make_di_scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, choices=(68, 136, 204), default=136)
    parser.add_argument("--network-seed", type=int, default=1001)
    parser.add_argument("--scenario-seed", type=int, default=901)
    parser.add_argument("--algorithm-seed", type=int)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--limits", type=int, nargs="+", default=(128, 256, 512))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/reconstruction_algorithm/candidate_sensitivity.csv"))
    args = parser.parse_args()
    if args.algorithm_seed is None:
        args.algorithm_seed = args.network_seed * 1_000_000 + args.scenario_seed * 100 + 1
    case = generate_case(args.network_seed, args.nodes)
    network, initial = case.bundle.network, case.bundle.initial_state
    scenario = make_di_scenario(network, initial, seed=args.scenario_seed)
    affected, damaged = scenario.affected, scenario.damaged_state
    config = PatchConfig(max_distance=150 * sqrt(args.nodes / 136),
                         population_size=args.population,
                         generations=args.generations,
                         guided_initialization=False, directed_mutation=False)
    zone = build_patch_zone(network, initial, damaged, affected, config)
    local = build_patch_catalog(network, damaged, affected, zone)
    runs = []
    for limit in args.limits:
        start = perf_counter()
        global_sample = build_catalog(network, seed=args.scenario_seed,
                                      per_type_limit=limit, targets=affected)
        catalog = _merge_global_local(global_sample, local, affected)
        prepared = prepare_patching(network, initial, damaged, affected, config,
                                    zone=zone, catalog=catalog)
        preparation = perf_counter() - start
        result = search_patching(network, initial, damaged, affected,
                                 seed=args.algorithm_seed, config=config,
                                 prepared=prepared,
                                 preparation_cpu_seconds=preparation)
        selected = representative(result.solutions)
        runs.append((limit, catalog, result, selected))
    fronts = [tuple(item.objectives for item in result.solutions)
              for _, _, result, _ in runs]
    scale = common_scale(fronts)
    reference = empirical_front(fronts)
    rows = []
    for limit, catalog, result, selected in runs:
        hv, distance = quality((item.objectives for item in result.solutions),
                               reference, scale)
        rows.append(dict(network_seed=args.network_seed,
                         scenario_seed=args.scenario_seed,
                         algorithm_seed=args.algorithm_seed,
                         candidate_limit=limit,
                         full_candidate_count=sum(catalog.counts.values()),
                         retained_count=sum(len(loops) for loops in catalog.loops.values()),
                         sampled=catalog.sampled,
                         evaluations=result.evaluations,
                         CPU_seconds=result.cpu_seconds,
                         front_size=len(result.solutions),
                         TRR=trr(selected.task_recovery, [1.0] * len(affected)),
                         RC=selected.resource_cost, TD=selected.task_delay,
                         HV=hv, IGD=distance))
    _csv(args.output, rows, tuple(rows[0]))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
