"""第四章五组实验的批量入口与可追溯数据导出。"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean, stdev
from typing import Iterable

from ssw.models import GeneratedNetwork, NetworkDefinition, NetworkState, ResourceNode
from ssw.topology import relation_counts
from ssw.validation import validate_configuration

from ..common.candidate_catalog import CandidateCatalog, build_catalog
from ..common.case_study import GROUPS, CaseStudyNetwork, case_parameters, generate_case
from ..common.environment import (DEFAULT_PATH_DELAY_DISTANCE, DEFAULT_PATH_DELAY_FIXED,
                                  case_environment, loop_path_delay)
from .algorithms import search
from .problem import CapabilityEvaluationProblem
from .recovery_evaluator import execute_recovery
from .scenarios import CaseScenario, make_scenario, used_objects
from .storage import (open_manifest, read_seed, write_failure, write_seed,
                      write_snapshot_archive)


ALGORITHMS = ("RA", "Greedy", "GA", "ACO")
MEDIUM = ("A20", "B", "C10", "D")
ALL_SCENARIOS = ("A10", "A20", "A30", "B", "C05", "C10", "C15", "D")
METRIC_FIELDS = ("P0", "Pd", "Pr", "Er", "Tr", "Teq", "Et", "C_activation",
                 "C_assignment", "C_link", "Cr", "Rb", "Cref", "Uc", "Q")
OUTPUT_FIELDS = {
    "candidate_loop_stats": ("phase", "seed", "target_id", "loop_type",
                             "candidate_count", "examined_count", "retained_count",
                             "sampled", "truncated", "sampling_seed", "sampling_rule"),
    "algorithm_summary": ("run_id", "phase", "seed", "scenario", "algorithm",
                          "repeat", "status", *METRIC_FIELDS),
    "event_log": ("run_id", "event_id", "type", "object_id", "target_id",
                  "start_time", "end_time", "cost", "status"),
    "recovery_timeline": ("run_id", "phase", "seed", "scenario", "algorithm",
                          "time", "P", "cause"),
    "convergence": ("run_id", "algorithm", "evaluations", "best_P"),
    "condition_statistics": ("phase", "scenario", "algorithm", "n_networks"),
    "disturbance_statistics": ("phase", "scenario", "n_networks"),
    "paired_comparisons": ("phase", "scenario", "left", "right", "n_paired"),
    "target_effectiveness": ("run_id", "phase", "seed", "scenario", "algorithm",
                             "repeat", "target_id", "E0", "Ed", "Eplan", "EH"),
}


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fields(rows: list[dict], first: tuple[str, ...] = ()) -> tuple[str, ...]:
    keys = dict.fromkeys(first)
    for row in rows:
        keys.update(dict.fromkeys(row))
    return tuple(keys)


def _fault_seed(seed: int, name: str) -> int:
    return seed * 100 + ALL_SCENARIOS.index(name)


def _network_record(case: CaseStudyNetwork, *, phase: str) -> dict:
    bundle = case.bundle
    network = bundle.network
    groups, used_edges = used_objects(network, bundle.initial_state)
    usage = {rid: 0 for ids in groups.values() for rid in ids}
    for _, loop in bundle.initial_state.assignments:
        assert loop is not None
        for rid in loop.resources:
            usage[rid] += 1
    capacities = {node.node_id: node.capacity for node in network.nodes
                  if isinstance(node, ResourceNode)}
    from ssw.effectiveness import evaluate_network
    node_groups = dict(case.groups)
    by_group = {}
    for node in network.nodes:
        if isinstance(node, ResourceNode):
            group = node_groups[node.node_id]
            by_group.setdefault(group, []).append(node)
    group_statistics = {name: dict(count=len(items),
                                   mean_capability=sum(item.capability for item in items) / len(items),
                                   mean_capacity=sum(item.capacity for item in items) / len(items),
                                   mean_activation_cost=sum(item.activation_cost for item in items) / len(items),
                                   capacity_usage=sum(usage.get(item.node_id, 0) for item in items)
                                   / sum(item.capacity for item in items))
                        for name, items in by_group.items()}
    return dict(phase=phase, seed=bundle.seed, attempt=bundle.attempt,
                environment_id=(case.environment_profile.profile_id
                                if case.environment_profile else None),
                environment_version=(case.environment_profile.profile_version
                                     if case.environment_profile else None),
                group_statistics=json.dumps(group_statistics, sort_keys=True),
                initial_budget_exhaustions=sum("search budget" in reason
                                               for _, reason in case.generation_failures),
                initial_examined=sum(item.examined for item in case.generation_attempts),
                nodes=len(network.nodes), allowed_edges=len(network.allowed_edges),
                initial_edges=len(network.initial_edge_ids),
                initial_task_coverage=sum(loop is not None
                                          for _, loop in bundle.initial_state.assignments),
                P0=evaluate_network(network, bundle.initial_state).network_effectiveness,
                resource_usage=sum(usage.values()) / sum(capacities.values()),
                used_resources=sum(map(len, groups.values())),
                used_info_edges=len(used_edges),
                **{f"E0_{kind}": count for kind, count in relation_counts(
                    frozenset(network.initial_edge_ids)).items()})


def _snapshot(case: CaseStudyNetwork) -> dict:
    bundle = case.bundle
    return {
        "seed": bundle.seed, "attempt": bundle.attempt,
        "parameters": asdict(bundle.parameters),
        "environment_profile": (asdict(case.environment_profile)
                                if case.environment_profile else None),
        "target_profiles": {tid: asdict(item)
                            for tid, item in (case.target_profiles or {}).items()},
        "generation_failures": list(case.generation_failures),
        "generation_attempts": [asdict(item) for item in case.generation_attempts],
        "nodes": [asdict(node) for node in bundle.network.nodes],
        "groups": dict(case.groups),
        "allowed_edges": [asdict(edge) for edge in bundle.network.allowed_edges],
        "E0": sorted(bundle.network.initial_edge_ids),
        "X0": {tid: loop.loop_id if loop else None
               for tid, loop in bundle.initial_state.assignments},
        "initial_state": _state_record(bundle.initial_state),
    }


def _state_record(state: NetworkState) -> dict:
    return dict(time=state.time,
                available_nodes=sorted(state.available_nodes),
                prepared_resources=sorted(state.prepared_resources),
                configured_info_edges=sorted(state.configured_info_edges),
                available_edges=sorted(state.available_edges),
                assignments={tid: asdict(loop) if loop else None
                             for tid, loop in state.assignments},
                staged_bindings=sorted(map(list, state.staged_bindings)),
                released_bindings=sorted(map(list, state.released_bindings)),
                pending_loops={tid: asdict(loop) for tid, loop in state.pending_loops})


def _state_hash(state: NetworkState) -> str:
    payload = json.dumps(_state_record(state), sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scenario_record(phase: str, seed: int, scenario: CaseScenario,
                     case: CaseStudyNetwork | None = None) -> dict:
    group_map = dict(case.groups) if case is not None else {}
    target_profiles = case.target_profiles if case is not None else {}
    relations = ({edge.edge_id: edge.relation
                  for edge in case.bundle.network.allowed_edges}
                 if case is not None else {})
    return dict(phase=phase, seed=seed, scenario=scenario.name,
                environment_id=(case.environment_profile.profile_id
                                if case is not None and case.environment_profile else None),
                scenario_version=(case.environment_profile.scenario_version
                                  if case is not None and case.environment_profile else None),
                failure_mode="|".join("hard_damage" if event.fault_type == "NODE_FAILURE"
                                      else "link_failure" for event in scenario.faults),
                failed_node_groups="|".join(group_map.get(event.object_id, "")
                                            for event in scenario.faults
                                            if event.fault_type == "NODE_FAILURE"),
                failed_edge_relations="|".join(relations.get(event.object_id, "")
                                               for event in scenario.faults
                                               if event.fault_type == "LINK_FAILURE"),
                affected_target_classes="|".join(
                    target_profiles[tid].group_name for tid in scenario.affected)
                if target_profiles else "",
                fault_seed=scenario.fault_seed,
                fault_objects="|".join(event.object_id for event in scenario.faults),
                fault_count=len(scenario.faults), affected_count=len(scenario.affected),
                affected="|".join(scenario.affected), P0=scenario.p0, Pd=scenario.pd,
                Pd_over_P0=scenario.pd / scenario.p0)


def _run_one(bundle: GeneratedNetwork, scenario: CaseScenario,
             catalog: CandidateCatalog, *, phase: str, algorithm: str,
             repeat: int, budget: int, horizon: float,
             summary: list[dict], events: list[dict], timeline: list[dict],
             convergence: list[dict], snapshots: dict,
             target_effectiveness: list[dict] | None = None,
             case: CaseStudyNetwork | None = None) -> None:
    run_id = f"{phase}:{bundle.seed}:{scenario.name}:{algorithm}:{repeat}"
    if algorithm == "M0":
        plan, result, healthy_count = {}, None, None
    else:
        problem = CapabilityEvaluationProblem(bundle.network, scenario.damaged_state,
                                scenario.affected, catalog)
        healthy_count = sum(len(options) for options in problem.options.values())
        algorithm_seed = bundle.seed * 10_000 + ALL_SCENARIOS.index(scenario.name) * 100
        algorithm_seed += (ALGORITHMS.index(algorithm) + 1) * 10 + repeat
        result = search(problem, algorithm, seed=algorithm_seed, budget=budget)
        plan = result.plan
    recovered = execute_recovery(bundle, scenario, plan, horizon=horizon)
    if algorithm == "M0":
        outcome_reason = "FROZEN_BASELINE"
    elif not any(loop is not None for loop in plan.values()):
        outcome_reason = ("NO_HEALTHY_CANDIDATE" if healthy_count == 0
                          else "SEARCH_RETURNED_NO_PLAN")
    elif recovered.deadline_reached:
        outcome_reason = "EXECUTION_TIMEOUT"
    elif not recovered.recovery_completed:
        outcome_reason = "PARTIAL_RECOVERY"
    else:
        outcome_reason = "COMPLETE_RECOVERY"
    metrics = (asdict(recovered.evaluation.metrics)
               if recovered.evaluation else {name: None for name in METRIC_FIELDS})
    if recovered.evaluation is None:
        from ssw.effectiveness import evaluate_network
        from ssw.operations import summarize_costs
        costs = summarize_costs(recovered.trace.operations)
        metrics.update(P0=scenario.p0, Pd=scenario.pd,
                       Pr=evaluate_network(bundle.network,
                                           recovered.trace.final_state).network_effectiveness,
                       C_activation=costs.resource_activation,
                       C_assignment=costs.task_assignment,
                       C_link=costs.communication_links, Cr=costs.total)
    if not recovered.any_recovery:
        metrics["Tr"] = None
        metrics["Teq"] = None
    row = dict(run_id=run_id, phase=phase, seed=bundle.seed, scenario=scenario.name,
               fault_seed=scenario.fault_seed, algorithm=algorithm, repeat=repeat,
               algorithm_seed=result.seed if result else None,
               candidate_sampled=catalog.sampled,
               candidate_per_type_limit=catalog.per_type_limit,
               healthy_candidate_count=healthy_count,
               evaluations=result.evaluations if result else 0,
               repaired_drops=result.repaired_drops if result else 0,
               P_plan=result.best_p if result else scenario.pd,
               P_H=metrics["Pr"],
               Tcpu=result.cpu_seconds if result else 0.0,
               stop_reason=result.stop_reason if result else "NO_RECONFIGURATION",
               outcome_reason=outcome_reason,
               status=recovered.status,
               plan_completed=recovered.plan_completed,
               recovery_completed=recovered.recovery_completed,
               any_recovery=recovered.any_recovery,
               deadline_reached=recovered.deadline_reached,
               full_effectiveness_recovery=recovered.full_effectiveness_recovery,
               nonmonotone_events="|".join(recovered.nonmonotone_event_ids),
               exclusion_reason=recovered.exclusion_reason,
               **metrics)
    summary.append(row)
    if target_effectiveness is not None:
        from ssw.effectiveness import evaluate_network
        pre = evaluate_network(bundle.network, bundle.initial_state)
        damaged_effect = evaluate_network(bundle.network, scenario.damaged_state)
        assignments = scenario.damaged_state.assignment_map()
        assignments.update(plan)
        planned_loops = [loop for loop in plan.values() if loop is not None]
        info_edges = {edge.edge_id for edge in bundle.network.allowed_edges
                      if edge.relation in ("SD", "DS", "DI", "SS", "DD")}
        hypothetical = replace(
            scenario.damaged_state, assignments=tuple(assignments.items()),
            prepared_resources=scenario.damaged_state.prepared_resources | frozenset(
                rid for loop in planned_loops for rid in loop.resources),
            configured_info_edges=scenario.damaged_state.configured_info_edges | frozenset(
                eid for loop in planned_loops for eid in loop.edge_ids if eid in info_edges))
        planned_effect = evaluate_network(bundle.network, hypothetical)
        final_effect = evaluate_network(bundle.network, recovered.trace.final_state)
        final_loops = recovered.trace.final_state.assignment_map()
        final_check = validate_configuration(bundle.network, recovered.trace.final_state)
        edge_map = {edge.edge_id: edge for edge in bundle.network.allowed_edges}
        for tid in pre.target_effectiveness:
            profile = (case.target_profiles.get(tid)
                       if case is not None and case.target_profiles else None)
            loop = final_loops.get(tid)
            operational = bool(loop is not None and final_check.target_operational[tid])
            delay = loop_path_delay(loop, edge_map) if operational else None
            target_effectiveness.append(dict(
                run_id=run_id, phase=phase, seed=bundle.seed,
                scenario=scenario.name, algorithm=algorithm, repeat=repeat,
                target_id=tid, E0=pre.target_effectiveness[tid],
                target_class=profile.group_name if profile else None,
                threat_level=profile.threat_level if profile else None,
                task_weight=profile.task_weight if profile else None,
                recovery_priority=profile.recovery_priority if profile else None,
                priority_mode="equal" if profile else None,
                max_task_delay=profile.max_task_delay if profile else None,
                path_operational=operational,
                path_delay=delay,
                deadline_met=(delay <= profile.max_task_delay
                              if profile and profile.max_task_delay is not None
                              and delay is not None else None),
                Ed=damaged_effect.target_effectiveness[tid],
                Eplan=planned_effect.target_effectiveness[tid],
                EH=final_effect.target_effectiveness[tid]))
    for event in recovered.trace.operations:
        events.append(dict(run_id=run_id, event_id=event.event_id,
                           type=event.operation_type, object_id=event.object_id,
                           target_id=event.object_id if event.operation_type.startswith("TASK")
                           else None,
                           resource_id=event.resource_id,
                           loop_json=json.dumps(asdict(event.loop)) if event.loop else "",
                           start_time=event.start_time, end_time=event.effective_time,
                           duration=event.duration, cost=event.cost, status=event.status))
    from ssw.effectiveness import evaluate_network
    for snapshot in recovered.trace.snapshots:
        if snapshot.cause not in ("FAULT", "OPERATION"):
            continue
        timeline.append(dict(run_id=run_id, phase=phase, seed=bundle.seed,
                             scenario=scenario.name, algorithm=algorithm,
                             repeat=repeat, time=snapshot.time,
                             P=evaluate_network(bundle.network,
                                                snapshot.state).network_effectiveness,
                             cause=snapshot.cause, event_id=snapshot.event_id))
    timeline.append(dict(run_id=run_id, phase=phase, seed=bundle.seed,
                         scenario=scenario.name, algorithm=algorithm, repeat=repeat,
                         time=scenario.damaged_state.time + horizon,
                         P=metrics["Pr"], cause="HORIZON", event_id=None))
    if result:
        for count, value in result.convergence:
            if count == 1 or count == result.evaluations or count % 50 == 0:
                convergence.append(dict(run_id=run_id, algorithm=algorithm,
                                        evaluations=count, best_P=value))
    snapshots["runs"][run_id] = {
        "network_key": (str(bundle.seed) if phase in ("main", "capacity_base", "scale_136")
                        else f"{phase}:{bundle.seed}"),
        "faults": [asdict(fault) for fault in scenario.faults],
        "damaged_available_nodes": sorted(scenario.damaged_state.available_nodes),
        "damaged_available_edges": sorted(scenario.damaged_state.available_edges),
        "damaged_X": {tid: loop.loop_id if loop else None
                      for tid, loop in scenario.damaged_state.assignments},
        "Xr": {tid: loop.loop_id if loop else None for tid, loop in plan.items()},
        "plan": {tid: asdict(loop) if loop else None for tid, loop in plan.items()},
        "final_X": {tid: loop.loop_id if loop else None
                    for tid, loop in recovered.trace.final_state.assignments},
        "event_snapshots": [
            {"time": snap.time, "cause": snap.cause, "event_id": snap.event_id,
             "state_sha256": _state_hash(snap.state),
             "X": {tid: loop.loop_id if loop else None
                   for tid, loop in snap.state.assignments}}
            for snap in recovered.trace.snapshots if snap.cause in ("FAULT", "OPERATION")
        ],
        "status": recovered.status,
    }


def _higher_capacity(case: CaseStudyNetwork) -> CaseStudyNetwork:
    bundle = case.bundle
    nodes = tuple(replace(node, capacity=node.capacity + 1)
                  if isinstance(node, ResourceNode) and node.node_type in ("S", "D")
                  else node for node in bundle.network.nodes)
    network = NetworkDefinition(nodes, bundle.network.allowed_edges,
                                bundle.network.initial_edge_ids)
    updated = replace(bundle, network=network)
    return replace(case, bundle=updated)


def _ci95(values: list[float]) -> tuple[float, float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan"), float("nan")
    avg = mean(values)
    if len(values) == 1:
        return avg, 0.0, avg, avg
    sd = stdev(values)
    # 双侧 Student-t 95% 分位数；n=2…30 逐自由度给定，较大 n 用正态近似。
    t95 = (0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
           2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
           2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
           2.060, 2.056, 2.052, 2.048, 2.045)
    critical = t95[len(values) - 1] if len(values) <= 30 else 1.96
    radius = critical * sd / len(values) ** .5
    return avg, sd, avg - radius, avg + radius


def _aggregate(rows: list[dict]) -> list[dict]:
    # 先合并同一网络的算法重复，再以独立网络为统计单位。
    grouped: dict[tuple[str, str, str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["phase"], row["scenario"], row["algorithm"],
                            row["seed"]), []).append(row)
    per_network = []
    numbers = (*METRIC_FIELDS, "Tcpu", "evaluations")
    for (phase, scenario, algorithm, seed), sample in grouped.items():
        item = dict(phase=phase, scenario=scenario, algorithm=algorithm, seed=seed)
        for field in numbers:
            values = [float(row[field]) for row in sample if row.get(field) is not None]
            item[field] = mean(values) if values else None
        item["recovery_completed"] = mean(int(row["recovery_completed"]) for row in sample)
        per_network.append(item)
    out = []
    conditions: dict[tuple[str, str, str], list[dict]] = {}
    for row in per_network:
        conditions.setdefault((row["phase"], row["scenario"], row["algorithm"]),
                              []).append(row)
    for (phase, scenario, algorithm), sample in conditions.items():
        item = dict(phase=phase, scenario=scenario, algorithm=algorithm,
                    n_networks=len(sample))
        statuses = Counter(row["status"] for row in rows
                           if row["phase"] == phase and row["scenario"] == scenario
                           and row["algorithm"] == algorithm)
        item["n_runs"] = sum(statuses.values())
        item.update({f"status_{name}": statuses[name]
                     for name in ("VALID", "NO_RECOVERY", "WINDOW_LIMITED",
                                  "NO_EFFECT", "OUT_OF_ENVELOPE")})
        for field in (*numbers, "recovery_completed"):
            values = [float(row[field]) for row in sample if row.get(field) is not None]
            item[f"{field}_n"] = len(values)
            (item[f"{field}_mean"], item[f"{field}_sd"],
             item[f"{field}_ci_low"], item[f"{field}_ci_high"]) = _ci95(values)
        out.append(item)
    return out


def _scenario_statistics(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["phase"], row["scenario"]), []).append(row)
    result = []
    for (phase, scenario), sample in groups.items():
        entry = dict(phase=phase, scenario=scenario, n_networks=len(sample))
        for field in ("P0", "Pd", "Pd_over_P0", "affected_count", "fault_count"):
            numbers = [float(row[field]) for row in sample]
            (entry[f"{field}_mean"], entry[f"{field}_sd"],
             entry[f"{field}_ci_low"], entry[f"{field}_ci_high"]) = _ci95(numbers)
        result.append(entry)
    return result


def _network_statistics(rows: list[dict]) -> list[dict]:
    phases = sorted({row["phase"] for row in rows})
    output = []
    for phase in phases:
        sample = [row for row in rows if row["phase"] == phase]
        entry = dict(phase=phase, n_networks=len(sample))
        for field in ("nodes", "allowed_edges", "initial_edges", "P0",
                      "resource_usage", "used_resources", "used_info_edges"):
            (entry[f"{field}_mean"], entry[f"{field}_sd"],
             entry[f"{field}_ci_low"], entry[f"{field}_ci_high"]) = _ci95(
                [float(row[field]) for row in sample])
        output.append(entry)
    return output


def _paired_statistics(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, int], list[float]] = {}
    for row in rows:
        if row.get("Q") is None:
            continue
        key = (row["phase"], row["scenario"], row["algorithm"], row["seed"])
        grouped.setdefault(key, []).append(float(row["Q"]))
    means = {key: mean(values) for key, values in grouped.items()}
    conditions = sorted({(phase, scenario) for phase, scenario, _, _ in means})
    result = []
    for phase, scenario in conditions:
        for left, right in combinations(("M0", *ALGORITHMS), 2):
            seeds = sorted({seed for p, s, a, seed in means
                            if p == phase and s == scenario and a == left}
                           & {seed for p, s, a, seed in means
                              if p == phase and s == scenario and a == right})
            if not seeds:
                continue
            diffs = [means[phase, scenario, left, seed]
                     - means[phase, scenario, right, seed] for seed in seeds]
            rng = Random(f"{phase}:{scenario}:{left}:{right}:bootstrap")
            boots = sorted(mean(rng.choice(diffs) for _ in diffs)
                           for _ in range(2000))
            positive = sum(value > 1e-12 for value in diffs)
            negative = sum(value < -1e-12 for value in diffs)
            # 双侧精确符号检验；零差值不参与符号计数。
            from math import comb
            n_sign = positive + negative
            p_sign = (min(1.0, 2 * sum(comb(n_sign, k) for k in
                                      range(min(positive, negative) + 1)) / 2**n_sign)
                      if n_sign else 1.0)
            result.append(dict(phase=phase, scenario=scenario, left=left, right=right,
                               n_paired=len(seeds), mean_difference=mean(diffs),
                               sd_difference=stdev(diffs) if len(diffs) > 1 else 0.0,
                               bootstrap_ci_low=boots[49],
                               bootstrap_ci_high=boots[1949],
                               bootstrap_seed=f"{phase}:{scenario}:{left}:{right}:bootstrap",
                               sign_positive=positive, sign_negative=negative,
                               sign_test_p=p_sign))
    return result


def run_experiments(output: Path, *, seeds: Iterable[int] = range(1001, 1031),
                    budget: int = 5000, per_type_limit: int | None = 256,
                    horizon: float = 30.0, phases: tuple[str, ...] = ("1", "2", "3", "4", "5"),
                    exploratory_budget_resample: bool = False,
                    formal_approved: bool = False, resume: bool = False,
                    admission_dir: Path | None = None
                    ) -> dict[str, int]:
    """逐网络运行并保存完整条件表；候选抽样规模在元数据中显式标记。"""
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("output directory is not empty; use --resume or a new directory")
    output.mkdir(parents=True, exist_ok=True)
    seeds = tuple(seeds)
    records: dict[str, list[dict]] = {name: [] for name in (
        "network_summary", "candidate_loop_stats", "scenario_summary",
        "algorithm_summary", "event_log", "recovery_timeline", "convergence",
        "target_effectiveness")}
    snapshots: dict = {"networks": {}, "runs": {}}
    sampled_candidates = (per_type_limit is not None
                          and any(item in phases for item in ("1", "3", "4", "5")))
    complete_protocol = (seeds == tuple(range(1001, 1031))
                         and phases == ("1", "2", "3", "4", "5")
                         and budget == 5000)
    if formal_approved and (not complete_protocol or exploratory_budget_resample
                            or per_type_limit != 1024 or horizon != 160.0
                            or case_parameters().initial_search_budget != 100_000
                            or case_parameters().max_attempts != 200):
        raise ValueError("formal approval requires the complete strict protocol")
    environment_profiles = {
        str(n): asdict(case_environment(GROUPS, case_parameters(n), n))
        for n in (68, 136, 204)}
    protocol = dict(network_seeds=seeds, budget=budget, horizon=horizon,
                    environment_profiles=environment_profiles,
                    phases=phases, candidate_per_type_limit=per_type_limit,
                    exploratory_budget_resample=exploratory_budget_resample,
                    initial_search_budget=case_parameters().initial_search_budget,
                    max_attempts=case_parameters().max_attempts,
                    attempt_rule="_attempt_rng(seed, attempt)",
                    sampling_rule="top_half_plus_reservoir",
                    repeats={"RA": 3, "Greedy": 1, "GA": 3, "ACO": 3})
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    network_seeds=seeds, budget=budget,
                    candidate_per_type_limit=per_type_limit,
                    candidate_pool_is_sampled=sampled_candidates,
                    exploratory_budget_resample=exploratory_budget_resample,
                    dataset_status=("FORMAL_APPROXIMATE" if formal_approved
                                    and sampled_candidates else
                                    "FORMAL_EXHAUSTIVE" if formal_approved else
                                    "EXPLORATORY"),
                    formal_approved=formal_approved,
                    protocol_signature=hashlib.sha256(json.dumps(
                        protocol, sort_keys=True).encode("utf-8")).hexdigest(),
                    candidate_sampling_rule="top_half_plus_reservoir",
                    fault_seed_rule="seed * 100 + scenario index",
                    algorithm_seed_rule="seed * 10000 + scenario index * 100 + algorithm index * 10 + repeat",
                    horizon=horizon, phases=phases,
                    generator_failed_attempts_are_recorded=True,
                    python_version=sys.version,
                    model_parameters=asdict(case_parameters(136)),
                    path_delay_diagnostic=dict(fixed=DEFAULT_PATH_DELAY_FIXED,
                                               distance=DEFAULT_PATH_DELAY_DISTANCE,
                                               unit="relative_delay"),
                    environment_profiles_by_scale=environment_profiles,
                    case_parameters_by_scale={str(n): asdict(case_parameters(n))
                                              for n in (68, 136, 204)},
                    role_groups=[asdict(group) for group in GROUPS],
                    algorithm_parameters={
                        "RA": "random feasible assignment, one objective evaluation per trial",
                        "Greedy": "maximum positive marginal P gain",
                        "GA": {"population": 50, "generations": 100,
                               "crossover_probability": .8, "mutation_probability": .1,
                               "elite": 1},
                        "ACO": {"ants": 50, "iterations": 100, "alpha": 1,
                                "beta": 2, "evaporation": .2,
                                "initial_pheromone": 1},
                    })
    source_root = Path(__file__).resolve().parents[4]
    metadata["source_sha256"] = {
        str(path.relative_to(source_root)).replace("\\", "/"):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((source_root / "src" / "ssw").rglob("*.py"))
    }
    if formal_approved:
        evidence_root = admission_dir or output.parent
        evidence_files = (
            evidence_root / "revision_v4_generator_preflight" / "preflight.json",
            evidence_root / "revision_v4_candidate_sensitivity" / "candidate_sensitivity.json",
            evidence_root / "revision_v4_h160_a30_pilot" / "pilot.json",
        )
        try:
            preflight, sensitivity, pilot = (json.loads(path.read_text(encoding="utf-8"))
                                             for path in evidence_files)
        except FileNotFoundError as exc:
            raise ValueError(f"missing formal admission evidence: {exc.filename}") from exc
        if (preflight["status"] != "PASS"
                or preflight["seeds"] != list(range(1001, 1031))
                or len(preflight["results"]) != 30
                or [row["seed"] for row in preflight["results"]]
                != list(range(1001, 1031))
                or any(row["status"] != "SUCCESS" for row in preflight["results"])
                or preflight["initial_search_budget"] != 100_000
                or preflight["max_attempts"] != 200
                or sensitivity["status"] != "PASS"
                or sensitivity["seeds"] != list(range(1001, 1006))
                or sensitivity["limits"] != [128, 256, 512, 1024]
                or sensitivity["scenarios"] != ["B", "D"]
                or sensitivity["rows"] != 160
                or sensitivity["budget"] != 5000
                or pilot["status"] != "PASS"
                or pilot["seeds"] != list(range(1001, 1006))
                or pilot["scenarios"] != ["A30"]
                or pilot["budget"] != 5000
                or pilot["candidate_per_type_limit"] != 1024
                or pilot["trial_horizon"] != 160.0
                or pilot["n_runs"] != 50
                or len(pilot["runs"]) != 50
                or pilot["n_trial_truncated"] != 0
                or pilot["n_full_truncated"] != 0
                or any(not row["full_plan_completed"]
                       or not row["trial_plan_completed"]
                       or row["complete_time"] >= 160.0
                       for row in pilot["runs"])
                or any(item["source_sha256"] != metadata["source_sha256"]
                       for item in (preflight, sensitivity, pilot))):
            raise ValueError("formal admission evidence is incomplete or stale")
        csv_path = evidence_files[1].with_name("candidate_sensitivity.csv")
        if hashlib.sha256(csv_path.read_bytes()).hexdigest() != sensitivity["csv_sha256"]:
            raise ValueError("candidate sensitivity evidence hash mismatch")
        metadata["admission_evidence_sha256"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in evidence_files}
    checkpoint_dir = output / "checkpoints"
    normalized_protocol = json.loads(json.dumps(protocol))
    manifest = open_manifest(checkpoint_dir, normalized_protocol,
                             metadata["source_sha256"], resume=resume)
    for seed in seeds:
        if str(seed) in manifest["completed"]:
            read_seed(checkpoint_dir, manifest["completed"][str(seed)])
            print(f"seed={seed} recovered from checkpoint", flush=True)
            continue
        start_counts = {name: len(rows) for name, rows in records.items()}
        old_networks = set(snapshots["networks"])
        old_runs = set(snapshots["runs"])
        try:
            case = generate_case(seed,
                                 exploratory_budget_resample=exploratory_budget_resample)
        except Exception as exc:
            write_failure(checkpoint_dir, manifest, seed, str(exc))
            raise
        bundle = case.bundle
        print(f"seed={seed} attempt={bundle.attempt}", flush=True)
        catalog = None
        scenarios = {}
        if any(item in phases for item in ("1", "2", "3", "4", "5")):
            records["network_summary"].append(_network_record(case, phase="main"))
            snapshots["networks"][str(seed)] = _snapshot(case)
            if any(item in phases for item in ("1", "2", "3", "4", "5")):
                wanted = ALL_SCENARIOS if "2" in phases or "1" in phases else MEDIUM
                scenarios = {name: make_scenario(bundle.network, bundle.initial_state,
                                                 name, seed=_fault_seed(seed, name))
                             for name in wanted}
            if any(item in phases for item in ("1", "3", "4", "5")) and (
                    "4" not in phases or seed in seeds[:10] or
                    any(item in phases for item in ("1", "3", "5"))):
                affected_targets = tuple(sorted({tid for scenario in scenarios.values()
                                                 for tid in scenario.affected}))
                catalog = build_catalog(bundle.network, seed=seed,
                                        per_type_limit=per_type_limit,
                                        targets=affected_targets)
                records["candidate_loop_stats"].extend(
                    dict(phase="main", seed=seed, target_id=tid, loop_type=kind,
                         candidate_count=count, examined_count=count,
                         retained_count=sum(loop.loop_type == kind
                                            for loop in catalog.loops[tid]),
                         sampled=per_type_limit is not None and count > per_type_limit,
                         truncated=False, sampling_seed=f"{seed}:{tid}:{kind}",
                         sampling_rule="top_half_plus_reservoir")
                    for (tid, kind), count in catalog.counts.items())
                print(f"seed={seed} main candidates={sum(catalog.counts.values())}",
                      flush=True)
            if "2" in phases or "3" in phases or "5" in phases:
                for scenario in scenarios.values():
                    records["scenario_summary"].append(
                        _scenario_record("main", seed, scenario, case))
                if "3" in phases:
                    assert catalog is not None
                    for name in MEDIUM:
                        scenario = scenarios[name]
                        for algorithm in ("M0", *ALGORITHMS):
                            repeats = 3 if algorithm in ("RA", "GA", "ACO") else 1
                            for repeat in range(repeats):
                                _run_one(bundle, scenario, catalog, phase="main",
                                         algorithm=algorithm, repeat=repeat,
                                         budget=budget, horizon=horizon,
                                         summary=records["algorithm_summary"],
                                         events=records["event_log"],
                                         timeline=records["recovery_timeline"],
                                         convergence=records["convergence"],
                                         snapshots=snapshots,
                                         target_effectiveness=records["target_effectiveness"],
                                         case=case)
                    print(f"seed={seed} algorithm comparison complete", flush=True)
                if "5" in phases and seed in seeds[:10]:
                    assert catalog is not None
                    # 同一初始配置和故障对象下只更改 S/D 容量。
                    scenario = scenarios["B"]
                    for label, current in (("base", case), ("higher", _higher_capacity(case))):
                        if label == "higher":
                            snapshots["networks"][f"capacity_higher:{seed}"] = _snapshot(current)
                        from ssw.disturbances import apply_fault
                        damaged = current.bundle.initial_state
                        for fault in scenario.faults:
                            damaged = apply_fault(current.bundle.network, damaged, fault)
                        capacity_scenario = replace(scenario, damaged_state=damaged)
                        records["scenario_summary"].append(_scenario_record(
                            f"capacity_{label}", seed, capacity_scenario, current))
                        for algorithm in ("M0", *ALGORITHMS):
                            repeats = 3 if algorithm in ("RA", "GA", "ACO") else 1
                            for repeat in range(repeats):
                                _run_one(current.bundle, capacity_scenario, catalog,
                                         phase=f"capacity_{label}",
                                         algorithm=algorithm, repeat=repeat,
                                         budget=budget, horizon=horizon,
                                         summary=records["algorithm_summary"],
                                         events=records["event_log"],
                                         timeline=records["recovery_timeline"],
                                         convergence=records["convergence"],
                                         snapshots=snapshots,
                                         target_effectiveness=records["target_effectiveness"],
                                         case=current)
                    print(f"seed={seed} capacity comparison complete", flush=True)
        if "4" in phases and seed in seeds[:10]:
            for scale in (68, 136, 204):
                scaled = case if scale == 136 else generate_case(
                    seed, scale,
                    exploratory_budget_resample=exploratory_budget_resample)
                b = scaled.bundle
                if scale != 136:
                    snapshots["networks"][f"scale_{scale}:{seed}"] = _snapshot(scaled)
                records["network_summary"].append(_network_record(scaled,
                                                                   phase=f"scale_{scale}"))
                scenario = make_scenario(b.network, b.initial_state, "D",
                                         seed=_fault_seed(seed, "D"))
                records["scenario_summary"].append(
                    _scenario_record(f"scale_{scale}", seed, scenario, scaled))
                scaled_catalog = (catalog if scale == 136 else build_catalog(
                    b.network, seed=seed, per_type_limit=per_type_limit,
                    targets=scenario.affected))
                assert scaled_catalog is not None
                records["candidate_loop_stats"].extend(
                    dict(phase=f"scale_{scale}", seed=seed,
                         target_id=tid, loop_type=kind, candidate_count=count,
                         examined_count=count,
                         retained_count=sum(loop.loop_type == kind
                                            for loop in scaled_catalog.loops[tid]),
                         sampled=per_type_limit is not None and count > per_type_limit,
                         truncated=False, sampling_seed=f"{seed}:{tid}:{kind}",
                         sampling_rule="top_half_plus_reservoir")
                    for (tid, kind), count in scaled_catalog.counts.items())
                for algorithm in ALGORITHMS:
                    repeats = 3 if algorithm in ("RA", "GA", "ACO") else 1
                    for repeat in range(repeats):
                        _run_one(b, scenario, scaled_catalog, phase=f"scale_{scale}",
                                 algorithm=algorithm, repeat=repeat,
                                 budget=budget, horizon=horizon,
                                 summary=records["algorithm_summary"],
                                 events=records["event_log"],
                                 timeline=records["recovery_timeline"],
                                 convergence=records["convergence"],
                                 snapshots=snapshots,
                                 target_effectiveness=records["target_effectiveness"],
                                 case=scaled)
                print(f"seed={seed} scale={scale} complete", flush=True)
        seed_payload = {
            "records": {name: rows[start_counts[name]:]
                        for name, rows in records.items()},
            "networks": {key: snapshots["networks"][key]
                         for key in set(snapshots["networks"]) - old_networks},
            "runs": {key: snapshots["runs"][key]
                     for key in set(snapshots["runs"]) - old_runs},
        }
        write_seed(checkpoint_dir, manifest, seed, seed_payload)
        for name, rows in records.items():
            del rows[start_counts[name]:]
        for key in seed_payload["networks"]:
            del snapshots["networks"][key]
        for key in seed_payload["runs"]:
            del snapshots["runs"][key]
    for seed in seeds:
        payload = read_seed(checkpoint_dir, manifest["completed"][str(seed)])
        for name, rows in payload["records"].items():
            records[name].extend(rows)
        snapshots["networks"].update(payload["networks"])
        snapshots["runs"].update(payload["runs"])
    metadata["candidate_pool_is_sampled"] = any(
        row["sampled"] for row in records["candidate_loop_stats"])
    if formal_approved:
        metadata["dataset_status"] = ("FORMAL_APPROXIMATE"
                                      if metadata["candidate_pool_is_sampled"]
                                      else "FORMAL_EXHAUSTIVE")
    records["condition_statistics"] = _aggregate(records["algorithm_summary"])
    records["network_statistics"] = _network_statistics(records["network_summary"])
    records["disturbance_statistics"] = _scenario_statistics(
        records["scenario_summary"])
    records["paired_comparisons"] = _paired_statistics(
        records["algorithm_summary"])
    for name, rows in records.items():
        path = output / f"{name}.csv"
        _write_csv(path, rows, _fields(rows, OUTPUT_FIELDS.get(name, ())))
        if path.stat().st_size > 4 * 1024 * 1024:
            compressed = gzip.compress(path.read_bytes(), compresslevel=6)
            if len(compressed) > 10 * 1024 * 1024:
                raise RuntimeError(f"export part exceeds 10 MB: {path.name}")
            path.with_suffix(".csv.gz").write_bytes(compressed)
            path.unlink()
    write_snapshot_archive(output, snapshots)
    (output / "parameters.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if size > 50 * 1024 * 1024:
        raise RuntimeError(f"dataset exceeds 50 MB ({size} bytes); checkpoints retained")
    return {name: len(rows) for name, rows in records.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/capability_evaluation/main"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1001, 1031)))
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--candidate-limit", type=int, default=256,
                        help="每目标每种循环保留的高效能+蓄水池样本数；报告将标明近似")
    parser.add_argument("--horizon", type=float, default=30)
    parser.add_argument("--phases", nargs="+", default=list("12345"))
    parser.add_argument("--exploratory-budget-resample", action="store_true",
                        help="仅探索用：预算耗尽时记录原因并重新抽样，正式实验不得使用")
    parser.add_argument("--formal-approved", action="store_true",
                        help="仅在候选敏感性和观察窗 pilot 已验收后用于完整严格协议")
    parser.add_argument("--resume", action="store_true",
                        help="仅恢复协议和源码哈希完全一致的逐种子检查点")
    parser.add_argument("--admission-dir", type=Path,
                        help="正式准入三项预检结果的共同父目录")
    args = parser.parse_args()
    counts = run_experiments(args.output, seeds=args.seeds, budget=args.budget,
                             per_type_limit=args.candidate_limit,
                             horizon=args.horizon, phases=tuple(args.phases),
                             exploratory_budget_resample=args.exploratory_budget_resample,
                             formal_approved=args.formal_approved,
                             resume=args.resume, admission_dir=args.admission_dir)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
