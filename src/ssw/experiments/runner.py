"""固定环境下五扰动、五策略的配对批次评价和导出。"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
from time import perf_counter_ns

from ..constraints import path_delay_s
from ..disturbances import affected_tasks, apply_faults
from ..effectiveness import task_effectiveness
from ..environment import (environment_file, evaluation_config_file,
                           load_environment, load_evaluation_config)
from ..evaluation.comprehensive import comprehensive
from ..evaluation.indicators import RawEvaluation, evaluate_trace
from ..evaluation.normalization import normalize
from ..evaluation.weighting import (ahp_local, ahp_weights, combine_weights,
                                    entropy_detail)
from ..paths import enumerate_task_paths
from ..reconstruction.strategies import NAMES, plan_with_diagnostics
from .scenarios import SCENARIOS, sample_faults
from .statistics import summarize
from .storage import platform_record, sha256, source_hashes, write_csv, write_json


TABLES = ("sample_info", "node_state", "edge_state", "task_state",
          "alternative_resource", "alternative_plan", "event_log", "time_log",
          "cost_log", "resource_load", "indicator_raw", "indicator_normalized",
          "dimension_scores", "evaluation_result", "recovery_timeline")


def _path_json(path) -> dict | None:
    return asdict(path) if path is not None else None


def run_batch(output: Path, *, seeds: tuple[int, ...] = (1001,),
              budget: int = 100, horizon_s: float = 100.0,
              alpha: float = .5) -> dict[str, int]:
    if not seeds or len(set(seeds)) != len(seeds) or budget < 1:
        raise ValueError("seeds must be unique and budget positive")
    if output.exists() and any(output.iterdir()):
        raise ValueError("new batch requires an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    env, config = load_environment(), load_evaluation_config()
    records: dict[str, list[dict]] = {name: [] for name in TABLES}
    pending: list[tuple[str, str, RawEvaluation, dict[str, float | None]]] = []
    tasks, nodes = env.task_map(), env.node_map()
    original = env.initial_state.assignment_map()
    for seed in seeds:
        for scenario in SCENARIOS:
            faults = sample_faults(env, scenario, seed)
            damaged = apply_faults(env, env.initial_state, faults)
            affected = affected_tasks(env, env.initial_state, damaged)
            if not affected:
                raise ValueError(f"{scenario}/{seed} caused no effectiveness loss")
            for strategy in NAMES:
                sid = f"{seed}:{scenario}:{strategy}"
                baseline = strategy == "M0"
                if baseline:
                    selected, planning_s = None, None
                    diagnostics = dict(total_evaluations=0, greedy_task_checks={})
                else:
                    started = perf_counter_ns()
                    selected, diagnostics = plan_with_diagnostics(
                        env, damaged, strategy, seed=seed, budget=budget)
                    planning_s = (perf_counter_ns() - started) / 1_000_000_000
                from ..simulation import execute_plan
                trace = execute_plan(env, faults, selected, horizon_s=horizon_s,
                                     planning_s=planning_s)
                raw = evaluate_trace(env, trace)
                structural = frozenset({"Texec"} if not baseline and
                                       raw.metrics["Texec"] is None else ())
                normalized = normalize(raw.metrics, config=config, baseline=baseline,
                                       structural_missing=structural)
                pending.append((sid, strategy, raw, normalized))
                records["sample_info"].append(dict(
                    sample_id=sid, environment_id=env.environment_id,
                    evaluation_schema_version=config["evaluation_schema_version"],
                    seed=seed, scenario=scenario, strategy=strategy,
                    fault_objects="|".join(fault.object_id for fault in faults),
                    affected="|".join(affected), status=raw.status,
                    search_evaluations=diagnostics["total_evaluations"],
                    greedy_task_checks_json=json.dumps(
                        diagnostics["greedy_task_checks"], sort_keys=True),
                    plan_json=(_path_json_map(selected.assignment_map())
                               if selected is not None else "")))
                for node in env.nodes:
                    records["node_state"].append(dict(
                        sample_id=sid, node_id=node.node_id, kind=node.kind,
                        available=node.node_id in trace.final.available_nodes,
                        capability=node.capability, capacity=node.capacity))
                for edge in env.edges:
                    records["edge_state"].append(dict(
                        sample_id=sid, edge_id=edge.edge_id, relation=edge.relation,
                        available=edge.edge_id in trace.final.available_edges,
                        active=edge.edge_id in trace.final.active_edges,
                        delay_s=edge.delay_s))
                for task in env.tasks:
                    tid = task.task_id
                    final_path = trace.final.assignment_map()[tid]
                    records["task_state"].append(dict(
                        sample_id=sid, task_id=tid,
                        E0=task_effectiveness(env, trace.before, tid),
                        Ed=task_effectiveness(env, trace.damaged, tid),
                        Er=task_effectiveness(env, trace.final, tid),
                        affected=tid in affected, recovered=tid in raw.recovered,
                        final_path_json=_path_json_map({tid: final_path})))
                    background = Counter(rid for other, path in damaged.assignments
                                         if other != tid and path is not None and
                                         task_effectiveness(env, damaged, other) > 0
                                         for rid in path.resources)
                    for index, kind in enumerate("SDI"):
                        for node in env.nodes:
                            if node.kind != kind or node.node_id == original[tid].resources[index]:
                                continue
                            records["alternative_resource"].append(dict(
                                sample_id=sid, task_id=tid, role=kind,
                                resource_id=node.node_id,
                                healthy=node.node_id in damaged.available_nodes,
                                ability_match=node.capability >= task.min_capability[index],
                                remaining_capacity=node.capacity - background[node.node_id],
                                eligible=(node.node_id in damaged.available_nodes and
                                          node.capability >= task.min_capability[index] and
                                          background[node.node_id] < node.capacity)))
                    for candidate in enumerate_task_paths(env, tid, damaged):
                        records["alternative_plan"].append(dict(
                            sample_id=sid, task_id=tid, sensor=candidate.sensor,
                            decision=candidate.decision, interceptor=candidate.interceptor,
                            delay_s=path_delay_s(env, candidate),
                            feasible=all(background[rid] < nodes[rid].capacity
                                         for rid in candidate.resources)))
                load = Counter(rid for tid, path in trace.final.assignments
                               if path is not None and
                               task_effectiveness(env, trace.final, tid) > 0
                               for rid in path.resources)
                for node in env.nodes:
                    if node.kind in "SDI":
                        records["resource_load"].append(dict(
                            sample_id=sid, resource_id=node.node_id, kind=node.kind,
                            available=node.node_id in trace.final.available_nodes,
                            capacity=node.capacity, load=load[node.node_id],
                            utilization=load[node.node_id] / node.capacity))
                for operation in trace.operations:
                    record = asdict(operation)
                    record["sample_id"] = sid
                    record["related_tasks"] = "|".join(operation.related_tasks)
                    record["path_json"] = _path_json_map({"path": operation.path})
                    del record["path"]
                    records["event_log"].append(record)
                texec = raw.metrics["Texec"]
                records["time_log"].append(dict(
                    sample_id=sid, t0=faults[0].time_s, t_ps=trace.t_ps,
                    t_pe=trace.t_pe, t_es=trace.t_es, t_min=raw.t_min,
                    t_r=raw.t_r, t_f=trace.t_f,
                    t_h=trace.snapshots[-1].time_s, Tplan=planning_s,
                    Texec=texec,
                    Ttotal=(planning_s + texec if planning_s is not None and
                            texec is not None else None),
                    Vrec=raw.metrics["Vrec"], completed=trace.completed,
                    incomplete_reason=trace.incomplete_reason))
                for cost_name, kinds in (("C_act", {"RESOURCE_ACTIVATE"}),
                                         ("C_bind", {"TASK_BIND", "TASK_UNBIND"}),
                                         ("C_link", {"SD_LINK_ENABLE", "SD_LINK_DISABLE"})):
                    records["cost_log"].append(dict(
                        sample_id=sid, cost_type=cost_name,
                        amount=sum(op.cost for op in trace.operations
                                   if op.operation_type in kinds)))
                for snapshot in trace.snapshots:
                    records["recovery_timeline"].append(dict(
                        sample_id=sid, time_s=snapshot.time_s,
                        cause=snapshot.cause, P=snapshot.P))
                records["indicator_raw"].append(dict(
                    sample_id=sid, status=raw.status, P0=raw.P0, Pd=raw.Pd,
                    Pr=raw.Pr, Pmin=raw.Pmin,
                    ATR_unclipped=raw.ATR_unclipped,
                    NER_unclipped=raw.NER_unclipped, **raw.metrics))
                records["indicator_normalized"].append(dict(
                    sample_id=sid, **normalized))
    entropy = entropy_detail((dict(sample_id=sid, strategy=strategy, **normalized)
                              for sid, strategy, _, normalized in pending),
                             config=config)
    weights = combine_weights({name: value["weights"] for name, value in
                               entropy.items()}, alpha=alpha, config=config)
    for sid, strategy, raw, normalized in pending:
        result = comprehensive(raw, normalized, weights,
                               baseline=strategy == "M0", config=config)
        records["dimension_scores"].append(dict(sample_id=sid,
                                                 **result["dimensions"]))
        records["evaluation_result"].append(dict(
            sample_id=sid, Q=result["Q"], Q_star=result["Q_star"],
            gate=result["gate"], status=raw.status))
    root = Path(__file__).resolve().parents[3]
    (output / "environment_snapshot.json").write_bytes(environment_file().read_bytes())
    (output / "evaluation_config_snapshot.json").write_bytes(
        evaluation_config_file().read_bytes())
    write_json(output / "experiment_config.json", dict(
        seeds=seeds, scenarios=SCENARIOS, strategies=NAMES,
        budget=budget, horizon_s=horizon_s, alpha=alpha))
    write_json(output / "weight_record.json", dict(
        matrices=config["ahp_matrices"],
        consistency={name: ahp_weights(tuple(tuple(row) for row in matrix))[1]
                     for name, matrix in config["ahp_matrices"].items()},
        ahp_local=ahp_local(config), entropy=entropy, combined=weights,
        alpha=alpha, sample_count=4 * len(seeds) * len(SCENARIOS)))
    for name, rows in records.items():
        empty_event_fields = ("event_id", "operation_type", "object_id",
                              "related_tasks", "start_time_s", "end_time_s",
                              "duration_s", "cost", "status", "sample_id",
                              "path_json")
        write_csv(output / "tables" / f"{name}.csv", rows,
                  empty_event_fields if name == "event_log" and not rows else None)
    summary, paired = summarize(records, config)
    write_csv(output / "tables" / "metric_summary.csv", summary)
    write_csv(output / "tables" / "paired_comparison.csv", paired)
    write_json(output / "manifest.json", dict(
        environment_id=env.environment_id,
        evaluation_schema_version=config["evaluation_schema_version"],
        seeds=seeds, scenarios=SCENARIOS, strategies=NAMES,
        budget=budget, horizon_s=horizon_s, alpha=alpha,
        environment_sha256=sha256(environment_file()),
        evaluation_config_sha256=sha256(evaluation_config_file()),
        source_sha256=source_hashes(root), hardware=platform_record(),
        run_status="COMPLETED"))
    return {name: len(rows) for name, rows in records.items()}


def _path_json_map(paths: dict) -> str:
    import json
    return json.dumps({tid: _path_json(path) for tid, path in paths.items()},
                      sort_keys=True)
