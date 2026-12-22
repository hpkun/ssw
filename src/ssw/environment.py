"""固定 32 节点环境和来源信息加载。"""

from __future__ import annotations

import json
from math import isfinite
from collections import Counter
from pathlib import Path
from types import MappingProxyType

from .constraints import validate_configuration
from .models import Environment, Node, State, Task, TaskPath
from .topology import build_edges, edge_id


def environment_file() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "air_defense_32.json"


def evaluation_config_file() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "evaluation_config.json"


def load_evaluation_config(path: str | Path | None = None) -> dict:
    data = json.loads(Path(path or evaluation_config_file()).read_text(encoding="utf-8"))
    names = [name for group in data["dimensions"].values() for name in group]
    if len(names) != len(set(names)) or len(names) != 16:
        raise ValueError("evaluation config must define 16 unique indicators")
    if data["dimensions"]["efficiency"] != ["Tplan", "Texec", "Vrec"]:
        raise ValueError("evaluation schema efficiency indicators invalid")
    if (set(data["references"]) != {"NAR", "ALN", "Tplan", "Texec", "Vrec",
                                     "CAI", "CBI", "CLI"} or
            any(not isinstance(value, (int, float)) or not isfinite(value) or value <= 0
                for value in data["references"].values())):
        raise ValueError("evaluation references must be finite and positive")
    weights = data["top_weights"]
    if (set(weights) != set(data["dimensions"]) or
            any(not isinstance(value, (int, float)) or not isfinite(value) or value < 0
                for value in weights.values()) or
            abs(sum(weights.values()) - 1) > 1e-10):
        raise ValueError("top weights must be nonnegative and sum to one")
    return data


def load_environment(path: str | Path | None = None) -> Environment:
    filename = Path(path) if path is not None else environment_file()
    data = json.loads(filename.read_text(encoding="utf-8"))
    if data["spatial_unit"] != "km" or data["time_unit"] != "s":
        raise ValueError("environment units must be km and s")
    sources = {"literature", "derived", "scenario_assumption"}
    for item in data["nodes"]:
        required = {"position_km"}
        if item["type"] != "T":
            required |= {"capability", "capacity", "processing_time_s", "activation_cost"}
        if item["type"] in ("S", "I"):
            required.add("range_km")
        provenance = item.get("parameter_sources", {})
        if not required <= provenance.keys() or any(
            provenance[key].get("source_type") not in sources or
            not provenance[key].get("source_reference") or
            not provenance[key].get("unit") for key in required
        ):
            raise ValueError(f"missing parameter provenance: {item['id']}")
    for item in data["tasks"]:
        if not {"weight", "deadline_s", "min_capability", "initial"} <= item.get(
            "parameter_sources", {}
        ).keys():
            raise ValueError(f"missing task provenance: {item['id']}")
    nodes = tuple(Node(item["id"], item["type"], item["equipment"],
                       tuple(item["position_km"]), item.get("capability", 0.0),
                       item.get("capacity", 0), item.get("processing_time_s", 0.0),
                       item.get("range_km", 0.0), item.get("activation_cost", 0.0))
                  for item in data["nodes"])
    tasks = tuple(Task(item["id"], item["target_id"], item["weight"], item["threat"],
                       item["deadline_s"], tuple(item["min_capability"][kind]
                                                  for kind in "SDI"),
                       tuple(item["initial"])) for item in data["tasks"])
    permissions = MappingProxyType({key: tuple(value) for key, value in
                                    data["command_permissions"].items()})
    if (Counter(node.kind for node in nodes) != Counter(S=7, D=5, I=8, T=12) or
            len({node.node_id for node in nodes}) != 32 or len(tasks) != 12 or
            len({task.task_id for task in tasks}) != 12):
        raise ValueError("32-node environment counts or IDs invalid")
    if any(not 0 <= x <= data["width_km"] or not 0 <= y <= data["height_km"]
           for node in nodes for x, y in (node.position_km,)):
        raise ValueError("node outside fixed region")
    edges = build_edges(nodes, permissions, data["relation_rules"])
    active = {edge.edge_id for edge in edges if edge.relation != "SD"}
    assignments = []
    for task in tasks:
        selected = TaskPath(task.task_id, *task.initial)
        active.add(edge_id("SD", selected.sensor, selected.decision))
        assignments.append((task.task_id, selected))
    prepared = frozenset(rid for _, path in assignments for rid in path.resources)
    settings = data["assumptions"]
    initial = State(0.0, frozenset(node.node_id for node in nodes),
                    frozenset(edge.edge_id for edge in edges), frozenset(active),
                    prepared, tuple(assignments))
    env = Environment(data["environment_id"], data["width_km"], data["height_km"],
                      nodes, tasks, edges, permissions,
                      (settings["activation_duration_s"],
                       settings["task_bind_duration_s"],
                       settings["link_adjustment_duration_s"]),
                      (settings["task_bind_cost"], settings["task_unbind_cost"],
                       settings["sd_link_adjustment_cost"]),
                      MappingProxyType(data["parameter_sources"]), initial)
    result = validate_configuration(env, initial)
    if not result.valid:
        raise ValueError("initial assignment invalid: " + "; ".join(result.reasons))
    return env
