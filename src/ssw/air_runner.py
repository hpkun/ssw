"""32 节点环境的配对样本、指标批次赋权和可追溯导出。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from .air_defense import (enumerate_task_paths, load_environment,
                          path_delay_s, task_effectiveness)
from .air_indicators import (AHP_MATRICES, DIMENSIONS, RawEvaluation, ahp_weights,
                             combine_weights, comprehensive, entropy_weights,
                             evaluate_trace, normalize)
from .air_simulation import Fault, affected_tasks, apply_faults, execute_plan
from .air_strategies import NAMES, plan


SCENARIOS = ("S_FAILURE", "D_FAILURE", "I_FAILURE", "SD_LINK_FAILURE", "COMPOUND")


def sample_faults(env, scenario: str, seed: int) -> tuple[Fault, ...]:
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    rng = Random(f"{seed}:{scenario}")
    used = {rid for _, path in env.initial_state.assignments
            if path is not None for rid in path.resources}
    edge_map = env.edge_map()
    used_sd = sorted(edge for edge in env.initial_state.active_edges
                     if edge.startswith("SD:") and
                     edge in env.initial_state.available_edges and
                     edge_map[edge].source in env.initial_state.available_nodes and
                     edge_map[edge].target in env.initial_state.available_nodes)
    if scenario in ("S_FAILURE", "D_FAILURE", "I_FAILURE"):
        kind = scenario[0]
        choices = sorted(rid for rid in used if rid.startswith(kind))
        return (Fault(rng.choice(choices), 1.0),)
    if scenario == "SD_LINK_FAILURE":
        return (Fault(rng.choice(used_sd), 1.0),)
    eligible = [(rid, tuple(edge for edge in used_sd
                            if edge_map[edge].source != rid and
                            edge_map[edge].target != rid))
                for rid in sorted(rid for rid in used if rid.startswith("D"))]
    eligible = [(rid, edges) for rid, edges in eligible if edges]
    if not eligible:
        raise ValueError("COMPOUND unavailable: no independent active SD edge")
    node_id, edges = rng.choice(eligible)
    return (Fault(node_id, 1.0), Fault(rng.choice(edges), 1.0))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def run_batch(output: Path, *, seeds: tuple[int, ...] = (1001,),
              budget: int = 100, horizon_s: float = 30.0,
              alpha: float = .5) -> dict[str, int]:
    """先冻结全部原始指标，再用整批样本一次性求熵权与 Q*。"""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    if output.exists() and any(output.iterdir()):
        raise ValueError("new batch requires an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    env = load_environment()
    records: dict[str, list[dict]] = {name: [] for name in (
        "sample_info", "node_state", "edge_state", "task_state",
        "alternative_resource", "alternative_plan", "event_log", "time_log",
        "cost_log", "resource_load", "indicator_raw", "indicator_normalized",
        "dimension_scores", "evaluation_result", "recovery_timeline")}
    pending: list[tuple[str, RawEvaluation, dict[str, float | None]]] = []
    for seed in seeds:
        for scenario in SCENARIOS:
            faults = sample_faults(env, scenario, seed)
            damaged = apply_faults(env, env.initial_state, faults)
            affected = affected_tasks(env, env.initial_state, damaged)
            if not affected:
                raise ValueError(f"{scenario}/{seed} caused no effectiveness loss")
            for strategy in NAMES:
                sample_id = f"{seed}:{scenario}:{strategy}"
                started = perf_counter()
                chosen = plan(env, damaged, strategy, seed=seed, budget=budget)
                elapsed = perf_counter() - started if strategy != "M0" else None
                trace = execute_plan(env, faults, chosen, horizon_s=horizon_s)
                raw = evaluate_trace(env, trace, attempted=strategy != "M0",
                                     plan_seconds=elapsed)
                baseline = strategy == "M0"
                structural_missing = frozenset(
                    name for name in ("Tresp", "Texec")
                    if raw.metrics[name] is None and not baseline)
                normalized = normalize(raw.metrics, baseline=baseline,
                                       structural_missing=structural_missing)
                pending.append((sample_id, raw, normalized))
                records["sample_info"].append(dict(
                    sample_id=sample_id, environment_id=env.environment_id,
                    seed=seed, scenario=scenario, strategy=strategy,
                    fault_objects="|".join(f.object_id for f in faults),
                    affected="|".join(affected), status=raw.status,
                    plan_json=json.dumps({tid: asdict(path) if path else None
                                          for tid, path in chosen.items()})))
                for node in env.nodes:
                    records["node_state"].append(dict(
                        sample_id=sample_id, node_id=node.node_id, kind=node.kind,
                        available=node.node_id in trace.final.available_nodes,
                        capability=node.capability, capacity=node.capacity))
                for edge in env.edges:
                    records["edge_state"].append(dict(
                        sample_id=sample_id, edge_id=edge.edge_id,
                        relation=edge.relation,
                        available=edge.edge_id in trace.final.available_edges,
                        active=edge.edge_id in trace.final.active_edges,
                        delay_s=edge.delay_s))
                for task in env.tasks:
                    tid = task.task_id
                    final_path = trace.final.assignment_map()[tid]
                    records["task_state"].append(dict(
                        sample_id=sample_id, task_id=tid,
                        E0=task_effectiveness(env, trace.before, tid),
                        Ed=task_effectiveness(env, trace.damaged, tid),
                        Er=task_effectiveness(env, trace.final, tid),
                        affected=tid in affected, recovered=tid in raw.recovered,
                        final_path_json=(json.dumps(asdict(final_path))
                                         if final_path else "")))
                frozen_load = Counter(rid for tid, path in damaged.assignments
                                      if tid not in affected and path is not None
                                      for rid in path.resources)
                node_map = env.node_map()
                initial_map = env.initial_state.assignment_map()
                for tid in affected:
                    task = env.task_map()[tid]
                    for role_index, kind in enumerate("SDI"):
                        for node in env.nodes:
                            if node.kind != kind or node.node_id == initial_map[tid].resources[role_index]:
                                continue
                            records["alternative_resource"].append(dict(
                                sample_id=sample_id, task_id=tid, role=kind,
                                resource_id=node.node_id,
                                healthy=node.node_id in damaged.available_nodes,
                                ability_match=node.capability >= task.min_capability[role_index],
                                remaining_capacity=node.capacity - frozen_load[node.node_id],
                                eligible=(node.node_id in damaged.available_nodes and
                                          node.capability >= task.min_capability[role_index] and
                                          node.capacity > frozen_load[node.node_id])))
                    for candidate in enumerate_task_paths(env, tid, damaged):
                        records["alternative_plan"].append(dict(
                            sample_id=sample_id, task_id=tid,
                            sensor=candidate.sensor, decision=candidate.decision,
                            interceptor=candidate.interceptor,
                            delay_s=path_delay_s(env, candidate),
                            feasible=all(frozen_load[rid] < node_map[rid].capacity
                                         for rid in candidate.resources)))
                final_load = Counter(rid for tid, path in trace.final.assignments
                                     if path is not None and
                                     task_effectiveness(env, trace.final, tid) > 0
                                     for rid in path.resources)
                for node in env.nodes:
                    if node.kind in "SDI":
                        records["resource_load"].append(dict(
                            sample_id=sample_id, resource_id=node.node_id,
                            kind=node.kind,
                            available=node.node_id in trace.final.available_nodes,
                            capacity=node.capacity, load=final_load[node.node_id],
                            utilization=final_load[node.node_id] / node.capacity))
                for operation in trace.operations:
                    records["event_log"].append(dict(
                        sample_id=sample_id, **{key: value for key, value in
                                              asdict(operation).items() if key != "path"},
                        path_json=json.dumps(asdict(operation.path))
                        if operation.path else ""))
                first = trace.operations[0].time_s if trace.operations else None
                last = trace.operations[-1].time_s if trace.operations else None
                records["time_log"].append(dict(
                    sample_id=sample_id, t0=trace.faults[0].time_s,
                    t_first=first, t_ps=trace.faults[0].time_s,
                    Tplan_wall_s=elapsed, t_es=trace.faults[0].time_s,
                    t_f=last if trace.completed else None,
                    t_h=trace.snapshots[-1].time_s, completed=trace.completed))
                for name, kinds in (("C_act", {"RESOURCE_ACTIVATE"}),
                                    ("C_bind", {"TASK_BIND", "TASK_UNBIND"}),
                                    ("C_link", {"SD_LINK_ENABLE", "SD_LINK_DISABLE"})):
                    records["cost_log"].append(dict(
                        sample_id=sample_id, cost_type=name,
                        amount=sum(op.cost for op in trace.operations if op.kind in kinds)))
                for snapshot in trace.snapshots:
                    records["recovery_timeline"].append(dict(
                        sample_id=sample_id, time_s=snapshot.time_s,
                        cause=snapshot.cause, P=snapshot.P))
                records["indicator_raw"].append(dict(
                    sample_id=sample_id, status=raw.status, P0=raw.P0,
                    Pd=raw.Pd, Pr=raw.Pr, **raw.metrics))
                records["indicator_normalized"].append(dict(
                    sample_id=sample_id, **normalized))
    strategies = {row["sample_id"]: row["strategy"]
                  for row in records["sample_info"]}
    objective = entropy_weights(dict(sample_id=sample_id,
                                     strategy=strategies[sample_id], **normalized)
                                for sample_id, _, normalized in pending)
    combined = combine_weights(objective, alpha)
    for sample_id, raw, normalized in pending:
        result = comprehensive(raw, normalized, combined,
                               baseline=strategies[sample_id] == "M0")
        records["dimension_scores"].append(dict(sample_id=sample_id,
                                                  **result["dimensions"]))
        records["evaluation_result"].append(dict(
            sample_id=sample_id, Q=result["Q"], Q_star=result["Q_star"],
            gate=result["gate"], status=raw.status))
    source_root = Path(__file__).resolve().parents[2]
    source_hash = {str(path.relative_to(source_root)).replace("\\", "/"):
                   hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted((source_root / "src" / "ssw").glob("air_*.py"))}
    manifest = dict(environment_id=env.environment_id, seeds=seeds,
                    scenarios=SCENARIOS, strategies=NAMES, budget=budget,
                    horizon_s=horizon_s, alpha=alpha,
                    source_sha256=source_hash,
                    environment_sha256=hashlib.sha256(
                        (source_root / "data" / "air_defense_32.json").read_bytes()).hexdigest())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "experiment_config.json").write_text(json.dumps(dict(
        seeds=seeds, scenarios=SCENARIOS, strategies=NAMES, budget=budget,
        horizon_s=horizon_s, alpha=alpha), indent=2), encoding="utf-8")
    (output / "environment_snapshot.json").write_bytes(
        (source_root / "data" / "air_defense_32.json").read_bytes())
    (output / "weight_record.json").write_text(json.dumps(dict(
        matrices=AHP_MATRICES,
        consistency={key: ahp_weights(matrix)[1]
                     for key, matrix in AHP_MATRICES.items()},
        entropy=objective, combined=combined, alpha=alpha), indent=2),
        encoding="utf-8")
    for name, rows in records.items():
        _write_csv(output / f"{name}.csv", rows)
    return {name: len(rows) for name, rows in records.items()}
