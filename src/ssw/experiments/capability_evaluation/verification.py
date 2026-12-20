"""独立复核第四章导出表的事件成本、时间积分与样本关联。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.models import (INFO_RELATIONS, CombatLoop, DirectedEdge, NetworkDefinition, NetworkState,
                        ResourceNode, TargetNode)
from ssw.operations import OperationEvent, apply_operation


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    return float(value) if value not in ("", None) else None


def _loop(data: dict | None) -> CombatLoop | None:
    return (CombatLoop(**data) if data is not None else None)


def _state(data: dict) -> NetworkState:
    return NetworkState(
        data["time"], frozenset(data["available_nodes"]),
        frozenset(data["prepared_resources"]),
        frozenset(data["configured_info_edges"]),
        frozenset(data["available_edges"]),
        tuple((tid, _loop(loop)) for tid, loop in data["assignments"].items()),
        frozenset(tuple(pair) for pair in data["staged_bindings"]),
        frozenset(tuple(pair) for pair in data["released_bindings"]),
        tuple((tid, _loop(loop)) for tid, loop in data["pending_loops"].items()))


def _network(data: dict) -> NetworkDefinition:
    nodes = tuple((TargetNode if node["node_type"] == "T" else ResourceNode)(
        **{**node, "position": tuple(node["position"])})
        for node in data["nodes"])
    return NetworkDefinition(nodes, tuple(DirectedEdge(**edge)
                                          for edge in data["allowed_edges"]),
                             frozenset(data["E0"]))


def _state_fingerprint(state: NetworkState) -> str:
    data = dict(time=state.time,
                available_nodes=sorted(state.available_nodes),
                prepared_resources=sorted(state.prepared_resources),
                configured_info_edges=sorted(state.configured_info_edges),
                available_edges=sorted(state.available_edges),
                assignments={tid: asdict(loop) if loop else None
                             for tid, loop in state.assignments},
                staged_bindings=sorted(map(list, state.staged_bindings)),
                released_bindings=sorted(map(list, state.released_bindings)),
                pending_loops={tid: asdict(loop) for tid, loop in state.pending_loops})
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _check_saved_state(state: NetworkState, saved: dict, run_id: str) -> None:
    if "state" in saved:  # 兼容完整逐事件快照。
        assert state == _state(saved["state"]), run_id
    else:
        assert _state_fingerprint(state) == saved["state_sha256"], run_id
    assert {tid: loop.loop_id if loop else None for tid, loop in state.assignments
            } == saved["X"], run_id


def verify_exports(directory: Path) -> dict[str, int]:
    """发现不一致即抛 AssertionError；不依赖实验运行时的内存对象。"""
    parameters = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
    rows = _read(directory / "algorithm_summary.csv")
    scenarios = _read(directory / "scenario_summary.csv")
    events = _read(directory / "event_log.csv")
    timeline = _read(directory / "recovery_timeline.csv")
    candidates = _read(directory / "candidate_loop_stats.csv")
    snapshot_path = directory / "network_snapshots.json"
    snapshots = (json.loads(snapshot_path.read_text(encoding="utf-8"))
                 if snapshot_path.exists() else None)
    networks = ({key: (_network(item), _state(item["initial_state"]))
                 for key, item in snapshots["networks"].items()}
                if snapshots is not None else {})
    by_scenario = {(row["phase"], row["seed"], row["scenario"]): row
                   for row in scenarios}
    assert len(by_scenario) == len(scenarios), "duplicate scenario identifiers"
    assert len({row["run_id"] for row in rows}) == len(rows), "duplicate run identifiers"
    by_event: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_time: dict[str, list[dict[str, str]]] = defaultdict(list)
    for event in events:
        by_event[event["run_id"]].append(event)
    for point in timeline:
        by_time[point["run_id"]].append(point)
    identifiers = {row["run_id"] for row in rows}
    assert set(by_event) <= identifiers and set(by_time) == identifiers
    tolerance = dict(rel_tol=1e-9, abs_tol=1e-10)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        run_id = row["run_id"]
        counts[row["status"]] += 1
        source_key = (row["phase"], row["seed"], row["scenario"])
        if source_key not in by_scenario and row["phase"].startswith("capacity_"):
            # 兼容早期试跑：容量配对沿用同一种子 B 场景的故障对象。
            source_key = ("main", row["seed"], "B")
            counts["missing_capacity_scenario_rows"] += 1
        source = by_scenario[source_key]
        assert row["fault_seed"] == source["fault_seed"]
        for field in ("P0", "Pd"):
            assert isclose(float(row[field]), float(source[field]), **tolerance), run_id
        assert float(row["P0"]) > float(row["Pd"])
        assert int(row["seed"]) in parameters["network_seeds"]
        assert int(row["evaluations"]) <= int(parameters["budget"]), run_id
        if not parameters["candidate_pool_is_sampled"]:
            assert row["candidate_sampled"].lower() == "false"
        cost = sum(float(event["cost"]) for event in by_event[run_id])
        assert all(event["status"] in ("APPLIED", "SKIPPED")
                   for event in by_event[run_id])
        assert all(float(event["cost"]) == 0
                   for event in by_event[run_id] if event["status"] == "SKIPPED")
        assert isclose(cost, float(row["Cr"]), **tolerance), run_id
        assert isclose(sum(float(row[field]) for field in
                           ("C_activation", "C_assignment", "C_link")),
                       float(row["Cr"]), **tolerance), run_id
        points = by_time[run_id]
        times = [float(point["time"]) for point in points]
        assert times == sorted(times), run_id
        assert points[0]["cause"] == "FAULT" and points[-1]["cause"] == "HORIZON"
        assert isclose(times[-1] - times[0], float(parameters["horizon"]),
                       **tolerance), run_id
        fault_points = [point for point in points if point["cause"] == "FAULT"]
        assert fault_points and isclose(float(fault_points[-1]["P"]),
                                        float(row["Pd"]), **tolerance), run_id
        assert isclose(float(points[-1]["P"]), float(row["Pr"]), **tolerance)
        assert all(float(event["end_time"]) <= times[-1] + 1e-10
                   for event in by_event[run_id]), run_id
        if row["status"] in ("VALID", "NO_RECOVERY", "WINDOW_LIMITED"):
            area = sum((float(point["P"]) - float(row["Pd"]))
                       * (times[index + 1] - times[index])
                       for index, point in enumerate(points[:-1]))
            expected_rb = area / ((float(row["P0"]) - float(row["Pd"]))
                                  * float(parameters["horizon"]))
            assert isclose(expected_rb, float(row["Rb"]), **tolerance), run_id
            expected_q = expected_rb * float(row["Cref"]) / (
                float(row["Cref"]) + float(row["Cr"]))
            assert isclose(expected_q, float(row["Q"]), **tolerance), run_id
        else:
            assert row["Q"] == "" and row["Rb"] == "", run_id
            assert row["exclusion_reason"], run_id
        if row["any_recovery"].lower() == "false":
            assert row["Tr"] == "" and row["Teq"] == "", run_id
        assert isclose(float(row["P_H"]), float(row["Pr"]), **tolerance)
        if row["plan_completed"].lower() == "false":
            assert row["Tr"] == "", run_id
        # 轻量旧格式只有 CSV 时仅复核成本和积分。
        if snapshots is None:
            continue
        # 从完整网络和事件重新推进状态；不使用导出曲线作为回放输入。
        run_snapshot = snapshots["runs"][run_id]
        network, state = networks[run_snapshot["network_key"]]
        recorded = run_snapshot["event_snapshots"]
        fault_records = [item for item in recorded if item["cause"] == "FAULT"]
        operation_records = [item for item in recorded if item["cause"] == "OPERATION"]
        assert len(fault_records) == len(run_snapshot["faults"])
        assert len(operation_records) == len(by_event[run_id])
        point_by_event = {point["event_id"]: point for point in points[:-1]}
        for fault_data, saved in zip(run_snapshot["faults"], fault_records):
            state = apply_fault(network, state, FaultEvent(**fault_data))
            _check_saved_state(state, saved, run_id)
            assert isclose(evaluate_network(network, state).network_effectiveness,
                           float(point_by_event[saved["event_id"]]["P"]),
                           **tolerance), run_id
        if "plan" in run_snapshot:
            planned = {tid: _loop(loop) for tid, loop in run_snapshot["plan"].items()}
            assignments = state.assignment_map()
            assignments.update(planned)
            planned_loops = [loop for loop in planned.values() if loop is not None]
            info_edges = {edge.edge_id for edge in network.allowed_edges
                          if edge.relation in INFO_RELATIONS}
            hypothetical = replace(
                state, assignments=tuple(assignments.items()),
                prepared_resources=state.prepared_resources | frozenset(
                    rid for loop in planned_loops for rid in loop.resources),
                configured_info_edges=state.configured_info_edges | frozenset(
                    eid for loop in planned_loops for eid in loop.edge_ids
                    if eid in info_edges))
            assert isclose(evaluate_network(network, hypothetical).network_effectiveness,
                           float(row["P_plan"]), **tolerance), run_id
        for event_data, saved in zip(by_event[run_id], operation_records):
            event = OperationEvent(event_data["event_id"], event_data["type"],
                                   event_data["object_id"],
                                   float(event_data["start_time"]),
                                   float(event_data["duration"]),
                                   float(event_data["end_time"]),
                                   float(event_data["cost"]),
                                   "PENDING" if event_data["status"] == "APPLIED"
                                   else "SKIPPED",
                                   _loop(json.loads(event_data["loop_json"]))
                                   if event_data["loop_json"] else None,
                                   event_data["resource_id"] or None)
            state, applied = apply_operation(network, state, event)
            assert applied.status == event_data["status"], run_id
            _check_saved_state(state, saved, run_id)
            assert isclose(evaluate_network(network, state).network_effectiveness,
                           float(point_by_event[saved["event_id"]]["P"]),
                           **tolerance), run_id
        assert isclose(evaluate_network(network, state).network_effectiveness,
                       float(row["P_H"]), **tolerance), run_id
        counts["replayed_runs"] += 1
    for item in candidates:
        assert 0 <= int(item["retained_count"]) <= int(item["candidate_count"])
        assert int(item["examined_count"]) == int(item["candidate_count"])
        assert item["truncated"].lower() == "false"
    return {"runs": len(rows), "scenarios": len(scenarios),
            "events": len(events), "candidate_groups": len(candidates),
            **dict(sorted(counts.items()))}
