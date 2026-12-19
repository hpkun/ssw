"""独立复核第四章导出表的事件成本、时间积分与样本关联。"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    return float(value) if value not in ("", None) else None


def verify_exports(directory: Path) -> dict[str, int]:
    """发现不一致即抛 AssertionError；不依赖实验运行时的内存对象。"""
    parameters = json.loads((directory / "parameters.json").read_text(encoding="utf-8"))
    rows = _read(directory / "algorithm_summary.csv")
    scenarios = _read(directory / "scenario_summary.csv")
    events = _read(directory / "event_log.csv")
    timeline = _read(directory / "recovery_timeline.csv")
    candidates = _read(directory / "candidate_loop_stats.csv")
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
        assert row["candidate_sampled"].lower() == str(
            parameters["candidate_pool_is_sampled"]).lower()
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
        if row["status"] in ("VALID", "NO_RECOVERY"):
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
    for item in candidates:
        assert 0 <= int(item["retained_count"]) <= int(item["candidate_count"])
    return {"runs": len(rows), "scenarios": len(scenarios),
            "events": len(events), "candidate_groups": len(candidates),
            **dict(sorted(counts.items()))}
