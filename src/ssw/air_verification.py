"""仅从环境快照和导出事件重建运行状态并复核指标。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from math import isclose
from pathlib import Path

from .air_defense import (TaskPath, load_environment, network_effectiveness,
                          validate_configuration)
from .air_indicators import combine_weights, comprehensive, entropy_weights, evaluate_trace, normalize
from .air_simulation import (Fault, Operation, Snapshot, Trace, apply_faults,
                             proposed_state)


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


def verify_batch(directory: Path) -> dict[str, int]:
    """按事件逐项重建状态；任何关联、指标或权重不一致即失败。"""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "experiment_config.json").read_text(encoding="utf-8"))
    for key in ("seeds", "scenarios", "strategies", "budget", "horizon_s", "alpha"):
        assert config[key] == manifest[key], f"experiment config mismatch: {key}"
    source_root = Path(__file__).resolve().parents[2]
    for relative, expected in manifest["source_sha256"].items():
        assert (hashlib.sha256((source_root / relative).read_bytes()).hexdigest()
                == expected), f"source changed since run: {relative}"
    assert hashlib.sha256((directory / "environment_snapshot.json").read_bytes()).hexdigest() == manifest["environment_sha256"]
    env = load_environment(directory / "environment_snapshot.json")
    assert manifest["environment_id"] == env.environment_id
    tables = {name: _read(directory / f"{name}.csv") for name in (
        "sample_info", "event_log", "time_log", "indicator_raw",
        "indicator_normalized", "dimension_scores", "evaluation_result",
        "recovery_timeline", "task_state", "cost_log")}
    samples = tables["sample_info"]
    ids = [row["sample_id"] for row in samples]
    assert len(ids) == len(set(ids))
    by_table = {}
    for name, rows in tables.items():
        if name == "sample_info":
            continue
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            groups[row["sample_id"]].append(row)
        if name == "event_log":
            assert set(groups) <= set(ids), (name, "unexpected sample")
        else:
            assert set(groups) == set(ids), (name, "missing or unexpected sample")
        by_table[name] = groups
    recorded_normalized = []
    replayed = []
    for sample in samples:
        sid = sample["sample_id"]
        faults = tuple(Fault(object_id, 1.0)
                       for object_id in sample["fault_objects"].split("|"))
        damaged = apply_faults(env, env.initial_state, faults)
        plan = {tid: TaskPath(**path) if path else None
                for tid, path in json.loads(sample["plan_json"]).items()}
        plan_valid = validate_configuration(env, proposed_state(env, damaged, plan)).valid
        state = damaged
        snapshots = [Snapshot(1.0, state, "FAULT", network_effectiveness(env, state))]
        operations = []
        for item in by_table["event_log"].get(sid, []):
            path = TaskPath(**json.loads(item["path_json"])) if item["path_json"] else None
            operation = Operation(item["kind"], item["object_id"],
                                  item["task_id"] or None, float(item["time_s"]),
                                  float(item["duration_s"]), float(item["cost"]), path)
            if operation.kind == "RESOURCE_ACTIVATE":
                state = replace(state,
                                prepared_resources=state.prepared_resources | {operation.object_id})
            elif operation.kind == "SD_LINK_ENABLE":
                state = replace(state, active_edges=state.active_edges | {operation.object_id})
            elif operation.kind == "SD_LINK_DISABLE":
                state = replace(state, active_edges=state.active_edges - {operation.object_id})
            elif operation.kind == "TASK_SWITCH":
                assignments = state.assignment_map()
                assignments[operation.task_id] = path
                state = replace(state, assignments=tuple(sorted(assignments.items())))
            state = replace(state, time_s=operation.time_s)
            operations.append(operation)
            snapshots.append(Snapshot(state.time_s, state, "OPERATION",
                                      network_effectiveness(env, state)))
        time_record = by_table["time_log"][sid][0]
        horizon = float(manifest["horizon_s"])
        snapshots.append(Snapshot(1.0 + horizon, replace(state, time_s=1.0 + horizon),
                                  "HORIZON", network_effectiveness(env, state)))
        exported_timeline = by_table["recovery_timeline"][sid]
        assert len(snapshots) == len(exported_timeline), sid
        for actual, exported in zip(snapshots, exported_timeline):
            _same(actual.time_s, exported["time_s"], sid)
            _same(actual.P, exported["P"], sid)
            _same(actual.cause, exported["cause"], sid)
        trace = Trace(env.initial_state, damaged, state, faults, tuple(operations),
                      tuple(snapshots), plan_valid,
                      time_record["completed"].lower() == "true")
        raw = evaluate_trace(env, trace, attempted=sample["strategy"] != "M0",
                             plan_seconds=(float(time_record["Tplan_wall_s"])
                                           if time_record["Tplan_wall_s"] else None))
        raw_row = by_table["indicator_raw"][sid][0]
        for field in ("P0", "Pd", "Pr"):
            _same(getattr(raw, field), raw_row[field], f"{sid}:{field}")
        for field, value in raw.metrics.items():
            _same(value, raw_row[field], f"{sid}:{field}")
        _same(raw.status, sample["status"], sid)
        normalized = normalize(raw.metrics)
        norm_row = by_table["indicator_normalized"][sid][0]
        for field, value in normalized.items():
            _same(value, norm_row[field], f"{sid}:{field}")
        task_rows = {item["task_id"]: item for item in by_table["task_state"][sid]}
        assert set(task_rows) == {task.task_id for task in env.tasks}
        from .air_defense import task_effectiveness
        for tid, item in task_rows.items():
            for field, current in (("E0", trace.before), ("Ed", trace.damaged),
                                   ("Er", trace.final)):
                _same(task_effectiveness(env, current, tid), item[field], f"{sid}:{tid}:{field}")
        costs = {name: sum(op.cost for op in operations if op.kind in kinds)
                 for name, kinds in (("C_act", {"RESOURCE_ACTIVATE"}),
                                     ("C_bind", {"TASK_BIND", "TASK_UNBIND"}),
                                     ("C_link", {"SD_LINK_ENABLE", "SD_LINK_DISABLE"}))}
        for item in by_table["cost_log"][sid]:
            _same(costs[item["cost_type"]], item["amount"], sid)
        recorded_normalized.append(normalized)
        replayed.append((sid, raw, normalized))
    entropy = entropy_weights(recorded_normalized)
    weights = combine_weights(entropy, float(manifest["alpha"]))
    weight_record = json.loads((directory / "weight_record.json").read_text(encoding="utf-8"))
    for dimension, values in weights.items():
        for a, b in zip(values, weight_record["combined"][dimension]):
            assert isclose(a, b, rel_tol=1e-10), dimension
    for sid, raw, normalized in replayed:
        result = comprehensive(raw, normalized, weights)
        output = by_table["evaluation_result"][sid][0]
        _same(result["Q"], output["Q"], sid)
        _same(result["Q_star"], output["Q_star"], sid)
        for dimension, value in result["dimensions"].items():
            _same(value, by_table["dimension_scores"][sid][0][dimension], sid)
    return dict(samples=len(samples), events=len(tables["event_log"]),
                replayed=len(replayed), target_rows=len(tables["task_state"]))
