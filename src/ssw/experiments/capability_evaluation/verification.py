"""独立复核第四章导出表的事件成本、时间积分与样本关联。"""

from __future__ import annotations

import csv
import gzip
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
from ssw.operations import OperationEvent, apply_operation, summarize_costs
from ssw.parameters import ModelParameters, RelationParameters
from .storage import read_snapshot_archive


def _read(path: Path) -> list[dict[str, str]]:
    stream_path = path if path.exists() else path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if stream_path.suffix == ".gz" else open
    with opener(stream_path, "rt", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _parameters(data: dict) -> ModelParameters:
    values = dict(data)
    for name in ("counts", "plane_size", "capability_levels", "resource_capacity",
                 "activation_costs", "bind_costs"):
        values[name] = tuple(values[name])
    values["relations"] = tuple(RelationParameters(**item) for item in values["relations"])
    return ModelParameters(**values)


def _reference_cost(network: NetworkDefinition, params: ModelParameters,
                    affected: int) -> float:
    by_type = {kind: [node for node in network.nodes
                      if isinstance(node, ResourceNode) and node.node_type == kind]
               for kind in ("S", "D", "I")}
    if any(not nodes for nodes in by_type.values()):
        raise ValueError("reference cost requires S, D and I resources")
    activation = sum(sum(node.activation_cost for node in nodes) / len(nodes)
                     for nodes in by_type.values()) / 3
    binding = sum(sum(node.bind_cost for node in nodes) / len(nodes)
                  for nodes in by_type.values()) / 3
    link = sum(params.relation(kind).base_link_cost
               for kind in sorted(INFO_RELATIONS)) / len(INFO_RELATIONS)
    return affected * (activation + binding
                       + link * (1 + params.link_distance_beta / 2))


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
    targets_path = directory / "target_effectiveness.csv"
    targets = (_read(targets_path) if targets_path.exists() or
               targets_path.with_suffix(".csv.gz").exists() else [])
    by_target: dict[str, list[dict]] = defaultdict(list)
    for item in targets:
        by_target[item["run_id"]].append(item)
    snapshots = read_snapshot_archive(directory)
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
    if targets:
        assert set(by_target) == identifiers, "missing target effectiveness runs"
        assert len({(item["run_id"], item["target_id"]) for item in targets}) == len(targets)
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
        network_snapshot = snapshots["networks"][run_snapshot["network_key"]]
        params = (_parameters(network_snapshot["parameters"])
                  if "parameters" in network_snapshot else None)
        initial_effect = evaluate_network(network, state)
        assert isclose(initial_effect.network_effectiveness, float(row["P0"]),
                       **tolerance), run_id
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
        damaged_effect = evaluate_network(network, state)
        assert isclose(damaged_effect.network_effectiveness, float(row["Pd"]),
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
            planned_effect = evaluate_network(network, hypothetical)
        else:
            planned_effect = damaged_effect
        replayed = [(state.time, damaged_effect.network_effectiveness)]
        applied_events = []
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
            applied_events.append(applied)
            assert applied.status == event_data["status"], run_id
            _check_saved_state(state, saved, run_id)
            assert isclose(evaluate_network(network, state).network_effectiveness,
                           float(point_by_event[saved["event_id"]]["P"]),
                           **tolerance), run_id
            replayed.append((state.time,
                             evaluate_network(network, state).network_effectiveness))
        final_effect = evaluate_network(network, state)
        replayed.append((float(points[-1]["time"]),
                         final_effect.network_effectiveness))
        if params is not None:
            affected = sum(damaged_effect.target_effectiveness[tid]
                           < initial_effect.target_effectiveness[tid]
                           for tid in initial_effect.target_effectiveness)
            cref = _reference_cost(network, params, affected)
            replay_costs = summarize_costs(tuple(applied_events))
            for field, value in (("C_activation", replay_costs.resource_activation),
                                 ("C_assignment", replay_costs.task_assignment),
                                 ("C_link", replay_costs.communication_links),
                                 ("Cr", replay_costs.total), ("Cref", cref)):
                assert isclose(float(row[field]), value, **tolerance), (run_id, field)
            if row["status"] in ("VALID", "NO_RECOVERY", "WINDOW_LIMITED"):
                p0, pd, pr = (initial_effect.network_effectiveness,
                              damaged_effect.network_effectiveness,
                              final_effect.network_effectiveness)
                h = float(parameters["horizon"])
                area = sum((value - pd) * (right_time - time)
                           for (time, value), (right_time, _) in zip(replayed, replayed[1:]))
                rb = area / ((p0 - pd) * h)
                restored = pr - pd
                er = restored / (p0 - pd) if restored else 0.0
                teq = (sum((pr - value) * (right_time - time)
                           for (time, value), (right_time, _) in zip(replayed, replayed[1:]))
                       / restored if restored else None)
                et = 1 - teq / h if teq is not None else 0.0
                uc = cref / (cref + replay_costs.total)
                tf = max((event.effective_time for event in applied_events
                          if event.status == "APPLIED"), default=replayed[0][0])
                tr = (tf - replayed[0][0] if row["plan_completed"].lower() == "true"
                      and restored > 1e-12 else None)
                for field, value in (("Er", er), ("Tr", tr), ("Teq", teq),
                                     ("Et", et), ("Rb", rb), ("Uc", uc),
                                     ("Q", rb * uc)):
                    exported = _number(row, field)
                    assert (exported is None and value is None or
                            exported is not None and value is not None and
                            isclose(exported, value, **tolerance)), (run_id, field)
            if run_id in by_target:
                observed = {item["target_id"]: item for item in by_target[run_id]}
                assert set(observed) == set(initial_effect.target_effectiveness)
                for field, effect in (("E0", initial_effect), ("Ed", damaged_effect),
                                      ("Eplan", planned_effect), ("EH", final_effect)):
                    for tid, item in observed.items():
                        assert isclose(float(item[field]),
                                       effect.target_effectiveness[tid],
                                       **tolerance), (run_id, tid, field)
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
