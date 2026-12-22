"""从导出事件独立复算关键状态、成本和效能，并保存校验报告。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from math import isclose, prod
from pathlib import Path

from .air_defense import (TaskPath, load_environment, path_edges,
                          validate_configuration)
from .air_indicators import (DIMENSIONS, combine_weights, comprehensive,
                             entropy_weights, evaluate_trace, normalize)
from .air_simulation import (Fault, Operation, Snapshot, Trace, apply_faults,
                             proposed_state)


CHECKS = ("sample_completeness", "fault_legality", "event_order",
          "operation_cost", "final_assignment", "capacity_and_deadline",
          "effectiveness_replay", "export_consistency", "weight_and_score")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _same(actual: object, recorded: str, context: str) -> None:
    if actual is None:
        assert recorded == "", context
    elif isinstance(actual, bool):
        assert recorded.lower() == str(actual).lower(), context
    elif isinstance(actual, (int, float)):
        assert recorded != "" and isclose(float(actual), float(recorded),
                                           rel_tol=1e-9, abs_tol=1e-10), context
    else:
        assert actual == recorded, context


def _task_value(env, state, task_id: str) -> float:
    """仅供校验使用，不调用正式任务效能函数。"""
    path = state.assignment_map()[task_id]
    if path is None:
        return 0.0
    if any(rid not in state.available_nodes or rid not in state.prepared_resources
           for rid in path.resources):
        return 0.0
    if any(edge not in state.available_edges or edge not in state.active_edges
           for edge in path_edges(path, env.task_map()[task_id])):
        return 0.0
    nodes = env.node_map()
    return prod(nodes[rid].capability for rid in path.resources)


def _network_value(env, state) -> float:
    return (sum(task.weight * _task_value(env, state, task.task_id)
                for task in env.tasks) / sum(task.weight for task in env.tasks))


def _check_faults(env, before, faults: tuple[Fault, ...]) -> None:
    assert faults and len(faults) <= 2, "fault count"
    assert len({fault.object_id for fault in faults}) == len(faults), "duplicate fault"
    assert len({fault.time_s for fault in faults}) == 1, "fault times differ"
    nodes, edges = env.node_map(), env.edge_map()
    node_faults, edge_faults = [], []
    for fault in faults:
        obj = fault.object_id
        if obj in nodes:
            assert nodes[obj].kind in {"S", "D", "I"} and obj in before.available_nodes, obj
            node_faults.append(obj)
        else:
            assert obj in edges and edges[obj].relation == "SD", obj
            edge = edges[obj]
            assert (obj in before.available_edges and obj in before.active_edges and
                    edge.source in before.available_nodes and
                    edge.target in before.available_nodes), obj
            edge_faults.append(obj)
    if len(faults) == 2:
        assert len(node_faults) == len(edge_faults) == 1, "invalid compound fault"
        edge = edges[edge_faults[0]]
        assert nodes[node_faults[0]].kind == "D" and node_faults[0] not in (
            edge.source, edge.target), "dependent compound fault"


def _expected_operation(env, damaged, state, operation: Operation,
                        plan: dict[str, TaskPath | None], switched: set[str]
                        ) -> tuple[float, float]:
    """按操作前状态独立核对对象、前置条件、单价和持续时间。"""
    kind, obj, tid = operation.kind, operation.object_id, operation.task_id
    nodes, edges, tasks = env.node_map(), env.edge_map(), env.task_map()
    assert tid in plan and tid in tasks, f"operation task: {tid}"
    desired = plan[tid]
    current = state.assignment_map()[tid]
    activate_s, bind_s, link_s = env.operation_durations_s
    bind_cost, unbind_cost, link_cost = env.operation_costs
    if kind == "RESOURCE_ACTIVATE":
        assert (obj in nodes and desired is not None and obj in desired.resources and
                obj in state.available_nodes and obj not in state.prepared_resources), obj
        return activate_s, nodes[obj].activation_cost
    if kind == "SD_LINK_ENABLE":
        assert (obj in edges and edges[obj].relation == "SD" and desired is not None and
                obj == path_edges(desired, tasks[tid])[1] and
                obj in state.available_edges and obj not in state.active_edges and
                edges[obj].source in state.available_nodes and
                edges[obj].target in state.available_nodes), obj
        return link_s, link_cost
    if kind == "TASK_UNBIND":
        assert current is not None and obj in current.resources and tid not in switched, obj
        role = current.resources.index(obj)
        assert desired is None or desired.resources[role] != obj, obj
        return bind_s, unbind_cost if obj in damaged.available_nodes else 0.0
    if kind == "TASK_BIND":
        assert desired is not None and obj in desired.resources and tid not in switched, obj
        role = desired.resources.index(obj)
        assert (current is None or current.resources[role] != obj) and obj in state.prepared_resources, obj
        return bind_s, bind_cost
    if kind == "TASK_SWITCH":
        assert obj == tid and tid not in switched and operation.path == desired, tid
        if desired is not None:
            assert all(rid in state.available_nodes and rid in state.prepared_resources
                       for rid in desired.resources), tid
            assert all(edge in state.available_edges and edge in state.active_edges
                       for edge in path_edges(desired, tasks[tid])), tid
        return 0.0, 0.0
    if kind == "SD_LINK_DISABLE":
        assert obj in edges and edges[obj].relation == "SD" and obj in state.active_edges, obj
        assert tid in switched, tid
        assert not any(path is not None and path_edges(path, tasks[task_id])[1] == obj and
                       _task_value(env, state, task_id) > 0
                       for task_id, path in state.assignments), obj
        return link_s, link_cost
    raise AssertionError(f"unknown operation: {kind}")


def _verify(directory: Path, progress: dict) -> dict[str, int]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "experiment_config.json").read_text(encoding="utf-8"))
    for key in ("seeds", "scenarios", "strategies", "budget", "horizon_s", "alpha"):
        assert config[key] == manifest[key], f"experiment config: {key}"
    source_root = Path(__file__).resolve().parents[2]
    for relative, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((source_root / relative).read_bytes()).hexdigest() == expected, relative
    assert hashlib.sha256((directory / "environment_snapshot.json").read_bytes()).hexdigest() == manifest["environment_sha256"]
    env = load_environment(directory / "environment_snapshot.json")
    assert manifest["environment_id"] == env.environment_id
    names = ("sample_info", "node_state", "edge_state", "task_state", "resource_load",
             "event_log", "time_log", "cost_log", "indicator_raw",
             "indicator_normalized", "dimension_scores", "evaluation_result",
             "recovery_timeline")
    tables = {name: _read(directory / f"{name}.csv") for name in names}
    samples = tables["sample_info"]
    ids = [row["sample_id"] for row in samples]
    expected_ids = {f"{seed}:{scenario}:{strategy}"
                    for seed in manifest["seeds"] for scenario in manifest["scenarios"]
                    for strategy in manifest["strategies"]}
    assert len(ids) == len(set(ids)) == len(expected_ids) and set(ids) == expected_ids, "sample IDs"
    progress["sample_count"] = len(samples)
    progress["event_count"] = len(tables["event_log"])
    progress["task_state_count"] = len(tables["task_state"])
    grouped = {}
    for name, rows in tables.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row["sample_id"]].append(row)
        assert set(groups) <= set(ids), f"{name}: unexpected sample"
        if name not in {"event_log"}:
            assert set(groups) == set(ids), f"{name}: missing sample"
        grouped[name] = groups
    progress["checks"]["sample_completeness"] = True

    replayed = []
    for sample in samples:
        sid = sample["sample_id"]
        progress["sample_id"] = sid
        progress["check"] = "fault_legality"
        assert sample["scenario"] in manifest["scenarios"] and sample["strategy"] in manifest["strategies"]
        faults = tuple(Fault(obj, 1.0) for obj in sample["fault_objects"].split("|"))
        _check_faults(env, env.initial_state, faults)
        damaged = apply_faults(env, env.initial_state, faults)
        before = env.initial_state
        affected = tuple(task.task_id for task in env.tasks if
                         _task_value(env, before, task.task_id) >
                         _task_value(env, damaged, task.task_id) + 1e-12)
        assert sample["affected"] == "|".join(affected), f"{sid}: affected"
        plan = {tid: TaskPath(**path) if path else None
                for tid, path in json.loads(sample["plan_json"]).items()}
        assert set(plan) <= set(affected), f"{sid}: plan tasks"
        plan_valid = validate_configuration(env, proposed_state(env, damaged, plan)).valid
        assert plan_valid, f"{sid}: plan invalid"
        progress["check"] = "event_order"
        state = damaged
        snapshots = [Snapshot(1.0, state, "FAULT", _network_value(env, state))]
        operations = []
        switched: set[str] = set()
        seen: set[tuple[str, str, str | None]] = set()
        previous = faults[0].time_s
        horizon = float(manifest["horizon_s"])
        for item in grouped["event_log"].get(sid, []):
            path = TaskPath(**json.loads(item["path_json"])) if item["path_json"] else None
            op = Operation(item["kind"], item["object_id"], item["task_id"] or None,
                           float(item["time_s"]), float(item["duration_s"]),
                           float(item["cost"]), path)
            assert (op.kind, op.object_id, op.task_id) not in seen, f"{sid}: repeated operation"
            seen.add((op.kind, op.object_id, op.task_id))
            assert op.duration_s >= 0 and isclose(op.time_s, previous + op.duration_s,
                                                  abs_tol=1e-10), f"{sid}: event time"
            assert faults[0].time_s <= op.time_s <= faults[0].time_s + horizon, f"{sid}: event outside window"
            previous = op.time_s
            progress["check"] = "operation_cost"
            duration, cost = _expected_operation(env, damaged, state, op, plan, switched)
            _same(duration, item["duration_s"], f"{sid}: duration")
            _same(cost, item["cost"], f"{sid}: cost")
            progress["check"] = "final_assignment"
            if op.kind == "RESOURCE_ACTIVATE":
                state = replace(state, prepared_resources=state.prepared_resources | {op.object_id})
            elif op.kind == "SD_LINK_ENABLE":
                state = replace(state, active_edges=state.active_edges | {op.object_id})
            elif op.kind == "SD_LINK_DISABLE":
                state = replace(state, active_edges=state.active_edges - {op.object_id})
            elif op.kind == "TASK_SWITCH":
                assignments = state.assignment_map()
                assignments[op.task_id] = path
                state = replace(state, assignments=tuple(sorted(assignments.items())))
                switched.add(op.task_id)
            state = replace(state, time_s=op.time_s)
            operations.append(op)
            snapshots.append(Snapshot(op.time_s, state, "OPERATION", _network_value(env, state)))
            progress["check"] = "event_order"
        time_row = grouped["time_log"][sid]
        assert len(time_row) == 1, f"{sid}: time rows"
        time_row = time_row[0]
        completed = time_row["completed"].lower() == "true"
        _same(faults[0].time_s, time_row["t0"], f"{sid}: t0")
        _same(operations[0].time_s if operations else None, time_row["t_first"], f"{sid}: first")
        _same(operations[-1].time_s if operations and completed else None,
              time_row["t_f"], f"{sid}: final time")
        _same(faults[0].time_s + horizon, time_row["t_h"], f"{sid}: horizon")
        snapshots.append(Snapshot(1.0 + horizon, replace(state, time_s=1.0 + horizon),
                                  "HORIZON", _network_value(env, state)))
        progress["check"] = "final_assignment"
        task_rows = grouped["task_state"][sid]
        assert len(task_rows) == len(env.tasks), f"{sid}: task row count"
        task_by_id = {row["task_id"]: row for row in task_rows}
        assert set(task_by_id) == set(env.task_map()), f"{sid}: task IDs"
        for tid, row in task_by_id.items():
            final_path = state.assignment_map()[tid]
            exported_path = TaskPath(**json.loads(row["final_path_json"])) if row["final_path_json"] else None
            assert exported_path == final_path, f"{sid}:{tid}: final path"
            for field, snapshot in (("E0", before), ("Ed", damaged), ("Er", state)):
                _same(_task_value(env, snapshot, tid), row[field], f"{sid}:{tid}:{field}")
            _same(tid in affected, row["affected"], f"{sid}:{tid}: affected")
            _same(_task_value(env, state, tid) > _task_value(env, damaged, tid) + 1e-12,
                  row["recovered"], f"{sid}:{tid}: recovered")
        progress["check"] = "capacity_and_deadline"
        live_assignments = {tid: path if _task_value(env, state, tid) > 0 else None
                            for tid, path in state.assignments}
        assert validate_configuration(env, replace(
            state, assignments=tuple(sorted(live_assignments.items())))).valid, f"{sid}: final constraints"
        progress["check"] = "effectiveness_replay"
        raw_row = grouped["indicator_raw"][sid]
        assert len(raw_row) == 1, f"{sid}: raw rows"
        raw_row = raw_row[0]
        p0, pd, pr = (_network_value(env, snapshot) for snapshot in (before, damaged, state))
        for name, value in (("P0", p0), ("Pd", pd), ("Pr", pr)):
            _same(value, raw_row[name], f"{sid}:{name}")
        restored = sum(_task_value(env, state, tid) > _task_value(env, damaged, tid) + 1e-12
                       for tid in affected)
        _same(restored / len(affected) if affected else None, raw_row["TCR"], f"{sid}: TCR")
        ner = min(1.0, max(0.0, (pr - pd) / (p0 - pd))) if p0 > pd + 1e-12 else None
        _same(ner, raw_row["NER"], f"{sid}: NER")
        progress["check"] = "operation_cost"
        costs = {name: sum(op.cost for op in operations if op.kind in kinds)
                 for name, kinds in (("C_act", {"RESOURCE_ACTIVATE"}),
                                     ("C_bind", {"TASK_BIND", "TASK_UNBIND"}),
                                     ("C_link", {"SD_LINK_ENABLE", "SD_LINK_DISABLE"}))}
        cost_rows = grouped["cost_log"][sid]
        assert len(cost_rows) == 3 and {row["cost_type"] for row in cost_rows} == set(costs), sid
        for row in cost_rows:
            _same(costs[row["cost_type"]], row["amount"], f"{sid}: {row['cost_type']}")
        progress["check"] = "export_consistency"
        timeline = grouped["recovery_timeline"][sid]
        assert len(timeline) == len(snapshots), f"{sid}: timeline count"
        for snapshot, row in zip(snapshots, timeline):
            _same(snapshot.time_s, row["time_s"], f"{sid}: timeline time")
            _same(snapshot.P, row["P"], f"{sid}: timeline P")
            _same(snapshot.cause, row["cause"], f"{sid}: timeline cause")
        node_rows = grouped["node_state"][sid]
        assert len(node_rows) == len(env.nodes) and {row["node_id"] for row in node_rows} == set(env.node_map()), sid
        for row in node_rows:
            node = env.node_map()[row["node_id"]]
            _same(node.node_id in state.available_nodes, row["available"], f"{sid}: node")
            _same(node.kind, row["kind"], f"{sid}: node kind")
            _same(node.capacity, row["capacity"], f"{sid}: node capacity")
        edge_rows = grouped["edge_state"][sid]
        assert len(edge_rows) == len(env.edges) and {row["edge_id"] for row in edge_rows} == set(env.edge_map()), sid
        for row in edge_rows:
            edge = env.edge_map()[row["edge_id"]]
            _same(edge.relation, row["relation"], f"{sid}: edge relation")
            _same(edge.edge_id in state.available_edges, row["available"], f"{sid}: edge available")
            _same(edge.edge_id in state.active_edges, row["active"], f"{sid}: edge active")
        load = Counter(rid for tid, path in state.assignments
                       if path is not None and _task_value(env, state, tid) > 0
                       for rid in path.resources)
        load_rows = grouped["resource_load"][sid]
        resource_ids = {node.node_id for node in env.nodes if node.kind in "SDI"}
        assert len(load_rows) == len(resource_ids) and {row["resource_id"] for row in load_rows} == resource_ids, sid
        for row in load_rows:
            node = env.node_map()[row["resource_id"]]
            _same(load[node.node_id], row["load"], f"{sid}: load")
            _same(load[node.node_id] / node.capacity, row["utilization"], f"{sid}: utilization")
            _same(node.node_id in state.available_nodes, row["available"], f"{sid}: resource available")
        trace = Trace(before, damaged, state, faults, tuple(operations),
                      tuple(snapshots), plan_valid, completed)
        raw = evaluate_trace(env, trace, attempted=sample["strategy"] != "M0",
                             plan_seconds=(float(time_row["Tplan_wall_s"])
                                           if time_row["Tplan_wall_s"] else None))
        for field, value in raw.metrics.items():
            _same(value, raw_row[field], f"{sid}:{field}")
        _same(raw.status, sample["status"], f"{sid}: status")
        baseline = sample["strategy"] == "M0"
        structural = frozenset(name for name in ("Tresp", "Texec")
                               if raw.metrics[name] is None and not baseline)
        normalized = normalize(raw.metrics, baseline=baseline,
                               structural_missing=structural)
        norm_row = grouped["indicator_normalized"][sid]
        assert len(norm_row) == 1, f"{sid}: normalized rows"
        for field, value in normalized.items():
            _same(value, norm_row[0][field], f"{sid}:{field}")
        replayed.append((sid, sample["strategy"], raw, normalized))
    progress["checks"] = {name: name != "weight_and_score" for name in CHECKS}
    progress["check"] = "weight_and_score"
    entropy = entropy_weights(dict(sample_id=sid, strategy=strategy, **normalized)
                              for sid, strategy, _, normalized in replayed)
    weights = combine_weights(entropy, float(manifest["alpha"]))
    recorded_weights = json.loads((directory / "weight_record.json").read_text(encoding="utf-8"))
    for dimension in DIMENSIONS:
        for kind, values in (("entropy", entropy[dimension]),
                             ("combined", weights[dimension])):
            for actual, recorded in zip(values, recorded_weights[kind][dimension]):
                assert isclose(actual, recorded, rel_tol=1e-10, abs_tol=1e-12), f"{dimension}:{kind}"
    for sid, strategy, raw, normalized in replayed:
        progress["sample_id"] = sid
        result = comprehensive(raw, normalized, weights,
                               baseline=strategy == "M0")
        score_rows = grouped["evaluation_result"][sid]
        dimension_rows = grouped["dimension_scores"][sid]
        assert len(score_rows) == len(dimension_rows) == 1, f"{sid}: score rows"
        for field in ("Q", "Q_star", "gate"):
            _same(result[field], score_rows[0][field], f"{sid}:{field}")
        for dimension, value in result["dimensions"].items():
            _same(value, dimension_rows[0][dimension], f"{sid}:{dimension}")
        if strategy == "M0":
            assert result["Q"] is None and result["Q_star"] == 0, sid
    progress["checks"]["weight_and_score"] = True
    return dict(samples=len(samples), events=len(tables["event_log"]),
                replayed=len(replayed), target_rows=len(tables["task_state"]))


def verify_batch(directory: Path) -> dict[str, int]:
    """校验失败时写入含样本和检查项的报告，并继续抛出异常。"""
    progress = dict(sample_count=0, event_count=0, task_state_count=0,
                    sample_id=None, check="sample_completeness",
                    checks={name: False for name in CHECKS})
    try:
        counts = _verify(directory, progress)
    except Exception as exc:
        report = dict(passed=False, sample_count=progress["sample_count"],
                      event_count=progress["event_count"],
                      task_state_count=progress["task_state_count"],
                      checks=progress["checks"],
                      errors=[dict(sample_id=progress["sample_id"],
                                   check=progress["check"], reason=str(exc))])
        (directory / "verification_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise AssertionError(f"{progress['sample_id']}: {progress['check']}: {exc}") from exc
    report = dict(passed=True, sample_count=counts["samples"],
                  event_count=counts["events"],
                  task_state_count=counts["target_rows"],
                  checks=progress["checks"], errors=[])
    (directory / "verification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts
