"""Reproducible G/P/TM, ablation, radius and representative-plan experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, replace
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import Any

from ssw.models import CombatLoop, INFO_RELATIONS

from ..common.candidate_catalog import CandidateCatalog, build_catalog
from ..common.case_study import generate_case
from ..common.plan_executor import execute_plan
from .patching import (PatchConfig, PatchSearchResult, build_patch_catalog,
                       build_patch_zone, prepare_patching, search_patching)
from .metrics import (common_scale, empirical_front, quality,
                               representative, representative_three, summary,
                               trr)
from .scenarios import make_di_scenario
from .problem import path_delay


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               sort_keys=True), encoding="utf-8")


def _csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _loop_dict(loop: CombatLoop | None) -> dict | None:
    return None if loop is None else asdict(loop)


def _restore_loop(value: dict | None) -> CombatLoop | None:
    return None if value is None else CombatLoop(
        value["loop_id"], value["target_id"], value["loop_type"],
        tuple(value["node_ids"]), tuple(value["edge_ids"]))


def _record_solution(solution) -> dict:
    return {"objectives": list(solution.objectives),
            "TR": solution.task_recovery, "RC": solution.resource_cost,
            "TD": solution.task_delay, "P": solution.network_effectiveness,
            "plan": {tid: _loop_dict(loop) for tid, loop in solution.plan.items()}}


def _signature(value: dict) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _merge_global_local(global_catalog: CandidateCatalog,
                        local_catalog: CandidateCatalog,
                        affected: tuple[str, ...]) -> CandidateCatalog:
    merged = {}
    for tid in affected:
        by_id = {loop.loop_id: loop for loop in global_catalog.loops[tid]}
        by_id.update({loop.loop_id: loop for loop in local_catalog.loops[tid]})
        merged[tid] = tuple(by_id[key] for key in sorted(by_id))
    return CandidateCatalog(merged, global_catalog.counts,
                            global_catalog.sampled, global_catalog.per_type_limit)


def _variants(experiment: str) -> list[tuple[str, int, bool, bool, str]]:
    compare = [("G", 2, False, False, "global"),
               ("P", 2, False, False, "local"),
               ("TM", 2, True, True, "local")]
    ablation = [("A2", 2, True, False, "local"),
                ("A3", 2, False, True, "local")]
    radii = [(f"TM_R{radius}", radius, True, True, "local")
             for radius in (1, 3, 4)]
    if experiment == "compare":
        return compare
    if experiment == "ablation":
        return compare[1:] + ablation
    if experiment == "radius":
        return compare[2:] + radii
    if experiment == "solutions":
        return compare[2:]
    if experiment == "all":
        return compare + ablation + radii
    raise ValueError(f"unknown experiment {experiment}")


def _code_commit() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _implementation_hash() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).parent.parent
    for name in ("common/environment.py", "common/case_study.py",
                 "common/scenario_support.py",
                 "common/candidate_catalog.py", "common/assignment_constraints.py",
                 "common/plan_executor.py", "reconstruction_algorithm/problem.py",
                 "reconstruction_algorithm/patching.py",
                 "reconstruction_algorithm/nsga3.py",
                 "reconstruction_algorithm/metrics.py",
                 "reconstruction_algorithm/runner.py",
                 "reconstruction_algorithm/scenarios.py"):
        digest.update(name.encode("ascii"))
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    low = int(index)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)]
                           - ordered[low]) * (index - low)


def run_patching_experiments(output: Path, *, experiment: str = "all",
                             nodes: int = 136, network_seed: int = 1001,
                             scenario_seed: int = 901, runs: int = 20,
                             population: int = 100, generations: int = 300,
                             candidate_limit: int | None = 256,
                             horizon: float = 120.0,
                             similarity_threshold: float = .75,
                             max_distance: float | None = None) -> dict[str, int]:
    if runs < 1 or population < 2 or generations < 0 or horizon <= 0:
        raise ValueError("invalid experiment size or horizon")
    if candidate_limit is not None and candidate_limit < 1:
        raise ValueError("candidate_limit must be positive or None")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    case = generate_case(network_seed, nodes)
    bundle = case.bundle
    environment = asdict(case.environment_profile)
    environment_hash = hashlib.sha256(json.dumps(
        environment, sort_keys=True).encode("utf-8")).hexdigest()
    distance = max_distance or 150 * sqrt(nodes / 136)
    context = dict(nodes=nodes, network_seed=network_seed,
                   scenario_seed=scenario_seed, population=population,
                   generations=generations, candidate_limit=candidate_limit,
                   horizon=horizon, similarity_threshold=similarity_threshold,
                   max_distance=distance,
                   environment_id=case.environment_profile.profile_id,
                   environment_version=case.environment_profile.profile_version,
                   environment_sha256=environment_hash,
                   implementation_sha256=_implementation_hash())
    existing_parameters = output / "parameters.json"
    if existing_parameters.exists():
        previous = json.loads(existing_parameters.read_text(encoding="utf-8"))
        if previous["context"] != context:
            raise ValueError("output directory contains a different experiment context")
    scenario = make_di_scenario(bundle.network, bundle.initial_state,
                                seed=scenario_seed)
    affected = scenario.affected
    priorities = {tid: case.target_profiles[tid].recovery_priority for tid in affected}
    deadlines = {tid: case.target_profiles[tid].max_task_delay for tid in affected}
    _json(existing_parameters, {"context": context, "code_commit": _code_commit(),
                                "python_version": sys.version,
                                "environment_profile": environment,
                                "target_profiles": {tid: asdict(item)
                                                    for tid, item in case.target_profiles.items()},
                                "task_priorities": priorities,
                                "priority_mode": "equal",
                                "deadline_mode": "target_group",
                                "patch_objective_parameters": {
                                    "link_fixed_cost": PatchConfig().link_fixed_cost,
                                    "link_distance_cost": PatchConfig().link_distance_cost,
                                    "link_fixed_delay": PatchConfig().link_fixed_delay,
                                    "link_distance_delay": PatchConfig().link_distance_delay,
                                    "path_delay_unit": case.environment_profile.path_delay_unit},
                                "variants": _variants(experiment),
                                "algorithm_seed_rule":
                                "network_seed*1000000 + scenario_seed*100 + repeat"})
    _json(output / "case.json", {
        "seed": bundle.seed, "attempt": bundle.attempt,
        "nodes": [asdict(node) for node in bundle.network.nodes],
        "groups": dict(case.groups),
        "environment_profile": environment,
        "target_profiles": {tid: asdict(item)
                            for tid, item in case.target_profiles.items()},
        "allowed_edges": [asdict(edge) for edge in bundle.network.allowed_edges],
        "E0": sorted(bundle.network.initial_edge_ids),
        "X0": {tid: _loop_dict(loop) for tid, loop in bundle.initial_state.assignments}})
    _json(output / "scenario.json", {
        "seed": scenario_seed, "failed_nodes": scenario.failed_nodes,
        "failed_edges": scenario.failed_edges,
        "participation": scenario.participation,
        "selection_rule": scenario.selection_rule,
        "failure_mode": {scenario.failed_nodes[0]: "hard_damage",
                         scenario.failed_nodes[1]: "functional_suppression"},
        "target_losses": scenario.target_losses,
        "affected": affected, "P0": scenario.p0, "Pd": scenario.pd,
        "faults": [asdict(fault) for fault in scenario.faults]})
    saved_path = output / "pareto_fronts.json"
    saved: dict[str, dict] = (json.loads(saved_path.read_text(encoding="utf-8"))
                              if saved_path.exists() else {})
    candidate_rows = []
    variants = _variants(experiment)
    for radius in sorted({item[1] for item in variants}):
        base_config = PatchConfig(radius=radius,
                                  similarity_threshold=similarity_threshold,
                                  max_distance=distance,
                                  population_size=population,
                                  generations=generations)
        prep_start = perf_counter()
        zone = build_patch_zone(bundle.network, bundle.initial_state,
                                scenario.damaged_state, affected, base_config)
        local_catalog = build_patch_catalog(bundle.network,
                                            scenario.damaged_state, affected, zone)
        local_build_seconds = perf_counter() - prep_start
        global_catalog = None
        global_build_seconds = 0.0
        if any(domain == "global" and r == radius
               for _, r, _, _, domain in variants):
            prep_start = perf_counter()
            sampled = build_catalog(bundle.network, seed=scenario_seed,
                                    per_type_limit=candidate_limit, targets=affected)
            global_catalog = _merge_global_local(sampled, local_catalog, affected)
            global_build_seconds = perf_counter() - prep_start
        for label, r, guided, directed, domain in variants:
            if r != radius:
                continue
            catalog = global_catalog if domain == "global" else local_catalog
            assert catalog is not None
            config = replace(base_config, guided_initialization=guided,
                             directed_mutation=directed)
            prep_start = perf_counter()
            prepared = prepare_patching(bundle.network, bundle.initial_state,
                                        scenario.damaged_state, affected,
                                        config, zone=zone, catalog=catalog,
                                        task_priorities=priorities,
                                        target_deadlines=deadlines)
            shared_preparation = (local_build_seconds +
                                  (global_build_seconds if domain == "global" else 0.0)
                                  + perf_counter() - prep_start)
            edge_map = {edge.edge_id: edge for edge in bundle.network.allowed_edges}
            for tid in affected:
                for kind in ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7"):
                    delays = [path_delay(loop, config, edge_map)
                              for loop in catalog.loops[tid]
                              if loop.loop_type == kind
                              and prepared.problem.candidate_is_available(loop)]
                    deadline = deadlines[tid]
                    exceeded = sum(value > deadline for value in delays) if deadline is not None else 0
                    candidate_rows.append(dict(algorithm=label, radius=radius,
                                               target_id=tid, loop_type=kind,
                                               target_class=case.target_profiles[tid].group_name,
                                               deadline=deadline,
                                               delay_p50=_percentile(delays, .5),
                                               delay_p90=_percentile(delays, .9),
                                               delay_p95=_percentile(delays, .95),
                                               delay_max=max(delays) if delays else None,
                                               deadline_exceeded=exceeded,
                                               deadline_constraint_active=exceeded > 0,
                                               deadline_retained=len(delays) - exceeded,
                                               candidate_count=catalog.counts[tid, kind],
                                               retained_count=sum(loop.loop_type == kind
                                                                  for loop in catalog.loops[tid]),
                                               sampled=catalog.sampled,
                                               catalog_seed=scenario_seed,
                                               local_resources=len(zone.local_resources),
                                               replacement_resources=len(zone.replacement_nodes),
                                               patch_nodes=len(zone.local_resources |
                                                               zone.anchors[tid] | {tid}),
                                               patch_edges=len(zone.patch_edges[tid])))
            for repeat in range(1, runs + 1):
                algorithm_seed = network_seed * 1_000_000 + scenario_seed * 100 + repeat
                signature = dict(context=context, failed_nodes=scenario.failed_nodes,
                                 failed_edges=scenario.failed_edges,
                                 algorithm=label, radius=radius,
                                 guided_initialization=guided,
                                 directed_mutation=directed,
                                 algorithm_seed=algorithm_seed,
                                 catalog_seed=scenario_seed,
                                 candidate_sampled=catalog.sampled)
                run_id = f"{label}:{_signature(signature)}"
                if run_id in saved:
                    continue
                result = search_patching(
                    bundle.network, bundle.initial_state,
                    scenario.damaged_state, affected,
                    seed=algorithm_seed, config=config, prepared=prepared,
                    preparation_cpu_seconds=shared_preparation / runs)
                saved[run_id] = {
                    "signature": signature, "run_id": run_id,
                    "algorithm": label, "radius": radius,
                    "repeat": repeat, "algorithm_seed": algorithm_seed,
                    "evaluations": result.evaluations,
                    "cpu_seconds": result.cpu_seconds,
                    "preparation_cpu_seconds": shared_preparation,
                    "candidate_sampled": catalog.sampled,
                    "front_sizes": result.generation_front_sizes,
                    "snapshots": [asdict(snapshot) for snapshot in result.snapshots],
                    "solutions": [_record_solution(item) for item in result.solutions]}
                _json(saved_path, saved)
    stats_path = output / "candidate_stats.csv"
    if stats_path.exists():
        with stats_path.open(encoding="utf-8-sig", newline="") as stream:
            previous_rows = list(csv.DictReader(stream))
        by_key = {(row["algorithm"], int(row["radius"]), row["target_id"],
                   row["loop_type"]): row for row in previous_rows}
        for row in candidate_rows:
            by_key[row["algorithm"], row["radius"], row["target_id"],
                   row["loop_type"]] = row
        candidate_rows = [by_key[key] for key in sorted(by_key)]
    _csv(stats_path, candidate_rows,
         ("algorithm", "radius", "target_id", "loop_type", "target_class",
          "deadline", "delay_p50", "delay_p90", "delay_p95", "delay_max",
          "deadline_exceeded", "deadline_constraint_active", "deadline_retained", "candidate_count",
          "retained_count", "sampled", "catalog_seed", "local_resources",
          "replacement_resources",
          "patch_nodes", "patch_edges"))
    _derive_outputs(output, saved, bundle, scenario, horizon)
    return {"runs": len(saved), "new_variants": len(variants),
            "affected": len(affected)}


def _derive_outputs(output: Path, saved: dict[str, dict], bundle,
                    scenario, horizon: float) -> None:
    if not saved:
        return
    fronts = [[tuple(item["objectives"]) for item in row["solutions"]]
              for row in saved.values()]
    scale = common_scale(fronts)
    reference = empirical_front(fronts)
    _json(output / "reference_front.json", {
        "ideal": scale.ideal, "span": scale.span,
        "reference_point": (1.1, 1.1, 1.1),
        "empirical_front": reference,
        "note": "Empirical nondominated union, not the true Pareto front"})
    run_rows = []
    convergence = []
    for run_id, row in sorted(saved.items()):
        solutions = row["solutions"]
        chosen = min(solutions, key=lambda item: (-item["TR"], item["RC"], item["TD"]))
        hv, distance = quality((tuple(item["objectives"]) for item in solutions),
                               reference, scale)
        experiment = ("compare" if row["algorithm"] in ("G", "P", "TM")
                      else "ablation" if row["algorithm"] in ("A2", "A3")
                      else "radius")
        run_rows.append(dict(run_id=run_id, experiment=experiment,
                             algorithm=row["algorithm"], radius=row["radius"],
                             network_seed=bundle.seed,
                             scenario_seed=scenario.fault_seed,
                             algorithm_seed=row["algorithm_seed"],
                             repeat=row["repeat"], evaluations=row["evaluations"],
                             cpu_seconds=row["cpu_seconds"],
                             preparation_cpu_seconds=row["preparation_cpu_seconds"],
                             front_size=len(solutions),
                             TR=chosen["TR"], TRR=trr(chosen["TR"],
                                                       [1.0] * len(scenario.affected)),
                             ARC=chosen["RC"], TD=chosen["TD"],
                             ATD=row["cpu_seconds"], HV=hv, IGD=distance,
                             sampled=row["candidate_sampled"], status="VALID"))
        for snapshot in row["snapshots"]:
            snapshot_hv, snapshot_igd = quality(
                (tuple(point) for point in snapshot["objectives"]),
                reference, scale)
            convergence.append(dict(run_id=run_id, algorithm=row["algorithm"],
                                    radius=row["radius"],
                                    generation=snapshot["generation"],
                                    evaluations=snapshot["evaluations"],
                                    front_size=len(snapshot["objectives"]),
                                    HV=snapshot_hv, IGD=snapshot_igd))
    _csv(output / "run_summary.csv", run_rows,
         tuple(run_rows[0]))
    _csv(output / "convergence.csv", convergence, tuple(convergence[0]))
    summary_rows = []
    for label in sorted({row["algorithm"] for row in run_rows}):
        group = [row for row in run_rows if row["algorithm"] == label]
        for metric in ("HV", "IGD", "TRR", "ARC", "TD", "ATD"):
            summary_rows.append(dict(algorithm=label, metric=metric,
                                     **summary([float(row[metric]) for row in group])))
    _csv(output / "metrics_summary.csv", summary_rows, tuple(summary_rows[0]))
    radius_rows = []
    with (output / "candidate_stats.csv").open(encoding="utf-8-sig", newline="") as stream:
        candidate_stats = list(csv.DictReader(stream))
    for label, radius in (("TM_R1", 1), ("TM", 2), ("TM_R3", 3), ("TM_R4", 4)):
        group = [row for row in run_rows if row["algorithm"] == label]
        if not group:
            continue
        item = dict(algorithm=label, radius=radius, n=len(group))
        catalog_rows = [row for row in candidate_stats
                        if row["algorithm"] == label]
        if catalog_rows:
            item["local_resources"] = int(catalog_rows[0]["local_resources"])
            item["patch_edges_across_targets"] = sum(
                int(row["patch_edges"]) for row in catalog_rows
                if row["loop_type"] == "CL1")
            item["candidate_count"] = sum(int(row["candidate_count"])
                                          for row in catalog_rows)
        for metric in ("TRR", "ARC", "ATD", "HV", "IGD"):
            stats = summary([float(row[metric]) for row in group])
            item.update({f"{metric}_{name}": value for name, value in stats.items()
                         if name != "n"})
        radius_rows.append(item)
    _csv(output / "radius_summary.csv", radius_rows,
         tuple(radius_rows[0]) if radius_rows else ("algorithm", "radius", "n"))
    tm_rows = [row for row in saved.values() if row["algorithm"] == "TM"]
    if not tm_rows:
        return
    first = min(tm_rows, key=lambda row: row["repeat"])
    from .patching import PatchSolution
    solutions = [PatchSolution({tid: _restore_loop(loop)
                                for tid, loop in item["plan"].items()},
                               item["TR"], item["RC"], item["TD"], item["P"])
                 for item in first["solutions"]]
    selected = representative_three(solutions, scale)
    from .patching import PatchConfig, build_patch_zone
    zone = build_patch_zone(bundle.network, bundle.initial_state,
                            scenario.damaged_state, scenario.affected,
                            PatchConfig(radius=2))
    edge_map = {edge.edge_id: edge for edge in bundle.network.allowed_edges}
    output_solutions = {}
    for label, solution in selected.items():
        plan = solution.plan
        used_nodes = {rid for loop in plan.values() if loop for rid in loop.resources}
        used_edges = {eid for loop in plan.values() if loop for eid in loop.edge_ids}
        output_solutions[label] = {
            **_record_solution(solution),
            "TRR": trr(solution.task_recovery, [1.0] * len(scenario.affected)),
            "retained_anchors": sorted(used_nodes & set().union(
                *(set(bundle.initial_state.assigned_loop(tid).resources)
                  for tid in scenario.affected))),
            "used_nodes": sorted(used_nodes), "used_edges": sorted(used_edges),
            "replacement_nodes": sorted(used_nodes & zone.replacement_nodes),
            "new_information_edges": sorted(eid for eid in used_edges
                                            if edge_map[eid].relation in INFO_RELATIONS
                                            and eid not in scenario.damaged_state.configured_info_edges),
        }
        execution = execute_plan(bundle, scenario.faults, scenario.damaged_state,
                                 scenario.affected, plan, horizon=horizon)
        from ssw.effectiveness import evaluate_network
        _json(output / "execution_traces" / f"{label}.json", {
            "status": execution.status,
            "event_cost": sum(event.cost for event in execution.trace.operations),
            "operation_time": (execution.trace.operations[-1].effective_time
                               - scenario.damaged_state.time
                               if execution.trace.operations else 0.0),
            "events": [asdict(event) for event in execution.trace.operations],
            "snapshots": [
                {"time": snapshot.time, "cause": snapshot.cause,
                 "event_id": snapshot.event_id,
                 "P": evaluate_network(bundle.network,
                                       snapshot.state).network_effectiveness,
                 "X": {tid: _loop_dict(loop)
                       for tid, loop in snapshot.state.assignments}}
                for snapshot in execution.trace.snapshots]})
    _json(output / "representative_solutions.json", output_solutions)
