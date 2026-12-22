"""固定区域联合防空 SDIT 环境的独立模型与严格约束口径。"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from math import dist
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class Node:
    node_id: str
    kind: str
    equipment: str
    position_km: tuple[float, float]
    capability: float = 0.0
    capacity: int = 0
    processing_time_s: float = 0.0
    range_km: float = 0.0
    activation_cost: float = 0.0


@dataclass(frozen=True)
class Task:
    task_id: str
    target_id: str
    weight: float
    threat: int
    deadline_s: float
    min_capability: tuple[float, float, float]
    initial: tuple[str, str, str]


@dataclass(frozen=True)
class Edge:
    edge_id: str
    source: str
    target: str
    relation: str
    delay_s: float


@dataclass(frozen=True)
class TaskPath:
    task_id: str
    sensor: str
    decision: str
    interceptor: str

    @property
    def resources(self) -> tuple[str, str, str]:
        return self.sensor, self.decision, self.interceptor


@dataclass(frozen=True)
class State:
    time_s: float
    available_nodes: frozenset[str]
    available_edges: frozenset[str]
    active_edges: frozenset[str]
    prepared_resources: frozenset[str]
    assignments: tuple[tuple[str, TaskPath | None], ...]

    def assignment_map(self) -> dict[str, TaskPath | None]:
        return dict(self.assignments)


@dataclass(frozen=True)
class Environment:
    environment_id: str
    width_km: float
    height_km: float
    nodes: tuple[Node, ...]
    tasks: tuple[Task, ...]
    edges: tuple[Edge, ...]
    command_permissions: Mapping[str, tuple[str, ...]]
    operation_durations_s: tuple[float, float, float]
    operation_costs: tuple[float, float, float]
    parameter_sources: Mapping[str, str]
    initial_state: State

    def node_map(self) -> dict[str, Node]:
        return {node.node_id: node for node in self.nodes}

    def edge_map(self) -> dict[str, Edge]:
        return {edge.edge_id: edge for edge in self.edges}

    def task_map(self) -> dict[str, Task]:
        return {task.task_id: task for task in self.tasks}


def _edge_id(relation: str, source: str, target: str) -> str:
    return f"{relation}:{source}:{target}"


def path_edges(path: TaskPath, task: Task) -> tuple[str, str, str, str]:
    return (_edge_id("TS", task.target_id, path.sensor),
            _edge_id("SD", path.sensor, path.decision),
            _edge_id("DI", path.decision, path.interceptor),
            _edge_id("IT", path.interceptor, task.target_id))


def _build_edges(nodes: tuple[Node, ...], permissions: Mapping[str, tuple[str, ...]],
                 rules: dict) -> tuple[Edge, ...]:
    by_kind = {kind: [n for n in nodes if n.kind == kind] for kind in "SDIT"}
    edges = []
    for target in by_kind["T"]:
        for sensor in by_kind["S"]:
            if dist(target.position_km, sensor.position_km) <= sensor.range_km:
                edges.append(Edge(_edge_id("TS", target.node_id, sensor.node_id),
                                  target.node_id, sensor.node_id, "TS", 0.0))
    for sensor in by_kind["S"]:
        for decision in by_kind["D"]:
            distance = dist(sensor.position_km, decision.position_km)
            limit = rules["SD"][sensor.equipment + "_km"]
            if distance <= limit:
                edges.append(Edge(_edge_id("SD", sensor.node_id, decision.node_id),
                                  sensor.node_id, decision.node_id, "SD",
                                  rules["SD"]["latency_base_s"] +
                                  distance * rules["SD"]["latency_per_km_s"]))
    for decision in by_kind["D"]:
        for interceptor in by_kind["I"]:
            distance = dist(decision.position_km, interceptor.position_km)
            limit = rules["DI"]["fighter_km" if interceptor.equipment.startswith("fighter")
                                  else "sam_km"]
            if interceptor.node_id in permissions[decision.node_id] and distance <= limit:
                edges.append(Edge(_edge_id("DI", decision.node_id, interceptor.node_id),
                                  decision.node_id, interceptor.node_id, "DI",
                                  rules["DI"]["latency_base_s"] +
                                  distance * rules["DI"]["latency_per_km_s"]))
    for interceptor in by_kind["I"]:
        for target in by_kind["T"]:
            if dist(interceptor.position_km, target.position_km) <= interceptor.range_km:
                edges.append(Edge(_edge_id("IT", interceptor.node_id, target.node_id),
                                  interceptor.node_id, target.node_id, "IT", 0.0))
    return tuple(sorted(edges, key=lambda edge: edge.edge_id))


def load_environment(path: str | Path | None = None) -> Environment:
    """从唯一 JSON 数据源加载并验证 32 节点基准环境。"""
    filename = Path(path) if path is not None else Path(__file__).resolve().parents[2] / "data" / "air_defense_32.json"
    data = json.loads(filename.read_text(encoding="utf-8"))
    if data["spatial_unit"] != "km" or data["time_unit"] != "s":
        raise ValueError("environment units must be km and s")
    valid_sources = {"literature", "derived", "scenario_assumption"}
    for item in data["nodes"]:
        required = {"position_km"}
        if item["type"] != "T":
            required |= {"capability", "capacity", "processing_time_s",
                         "activation_cost"}
        if item["type"] in ("S", "I"):
            required.add("range_km")
        provenance = item.get("parameter_sources", {})
        if not required <= provenance.keys() or any(
            provenance[key].get("source_type") not in valid_sources or
            not provenance[key].get("source_reference") or
            not provenance[key].get("unit") for key in required):
            raise ValueError(f"missing parameter provenance: {item['id']}")
    for item in data["tasks"]:
        if not {"weight", "deadline_s", "min_capability", "initial"} <= \
                item.get("parameter_sources", {}).keys():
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
    if (Counter(node.kind for node in nodes) != Counter(S=7, D=5, I=8, T=12)
            or len({node.node_id for node in nodes}) != 32 or len(tasks) != 12
            or len({task.task_id for task in tasks}) != 12):
        raise ValueError("32-node environment counts or IDs invalid")
    if any(not 0 <= x <= data["width_km"] or not 0 <= y <= data["height_km"]
           for node in nodes for x, y in (node.position_km,)):
        raise ValueError("node outside fixed region")
    edges = _build_edges(nodes, permissions, data["relation_rules"])
    active = {edge.edge_id for edge in edges if edge.relation != "SD"}
    assignments = []
    for task in tasks:
        selected = TaskPath(task.task_id, *task.initial)
        active.add(_edge_id("SD", selected.sensor, selected.decision))
        assignments.append((task.task_id, selected))
    resources = frozenset(rid for _, path in assignments for rid in path.resources)
    durations = data["assumptions"]
    initial = State(0.0, frozenset(node.node_id for node in nodes),
                    frozenset(edge.edge_id for edge in edges), frozenset(active),
                    resources, tuple(assignments))
    env = Environment(data["environment_id"], data["width_km"], data["height_km"],
                      nodes, tasks, edges, permissions,
                      (durations["activation_duration_s"],
                       durations["task_bind_duration_s"],
                       durations["link_adjustment_duration_s"]),
                      (durations["task_bind_cost"], durations["task_unbind_cost"],
                       durations["sd_link_adjustment_cost"]),
                      MappingProxyType(data["parameter_sources"]), initial)
    check = validate_configuration(env, initial)
    if not check.valid:
        raise ValueError("initial assignment invalid: " + "; ".join(check.reasons))
    return env


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reasons: tuple[str, ...]


def path_delay_s(env: Environment, path: TaskPath) -> float:
    task = env.task_map()[path.task_id]
    nodes, edges = env.node_map(), env.edge_map()
    return (sum(nodes[rid].processing_time_s for rid in path.resources) +
            sum(edges[eid].delay_s for eid in path_edges(path, task)))


def validate_configuration(env: Environment, state: State) -> ValidationResult:
    nodes, tasks, edges = env.node_map(), env.task_map(), env.edge_map()
    assignments = state.assignment_map()
    reasons = []
    if set(assignments) != set(tasks):
        reasons.append("task assignment set differs from environment")
    usage: Counter[str] = Counter()
    for task_id, path in assignments.items():
        if path is None:
            continue
        task = tasks.get(task_id)
        if task is None or path.task_id != task_id:
            reasons.append(f"{task_id}: unknown task or path task mismatch")
            continue
        if any(rid not in nodes or nodes[rid].kind != kind
               for rid, kind in zip(path.resources, "SDI")):
            reasons.append(f"{task_id}: wrong resource role")
            continue
        if any(rid not in state.available_nodes or rid not in state.prepared_resources
               or nodes[rid].capability < minimum
               for rid, minimum in zip(path.resources, task.min_capability)):
            reasons.append(f"{task_id}: unhealthy, unprepared or underqualified resource")
        required_edges = path_edges(path, task)
        if any(eid not in edges or eid not in state.available_edges
               or eid not in state.active_edges for eid in required_edges):
            reasons.append(f"{task_id}: missing active necessary relation")
        elif any(edges[eid].source not in state.available_nodes or
                 edges[eid].target not in state.available_nodes for eid in required_edges):
            reasons.append(f"{task_id}: relation endpoint unavailable")
        if all(eid in edges for eid in required_edges) and path_delay_s(env, path) > task.deadline_s:
            reasons.append(f"{task_id}: deadline exceeded")
        usage.update(path.resources)
    for rid, count in usage.items():
        if count > nodes[rid].capacity:
            reasons.append(f"{rid}: capacity {count}>{nodes[rid].capacity}")
    return ValidationResult(not reasons, tuple(reasons))


def enumerate_task_paths(env: Environment, task_id: str,
                         state: State | None = None) -> tuple[TaskPath, ...]:
    """完整枚举单任务简单 T→S→D→I→T 路径，不截断候选。"""
    state = state or env.initial_state
    task = env.task_map()[task_id]
    nodes = env.node_map()
    allowed = env.edge_map()
    output = []
    for sensor in (n for n in env.nodes if n.kind == "S"):
        for decision in (n for n in env.nodes if n.kind == "D"):
            for interceptor in (n for n in env.nodes if n.kind == "I"):
                path = TaskPath(task_id, sensor.node_id, decision.node_id,
                                interceptor.node_id)
                required = path_edges(path, task)
                if any(eid not in allowed or eid not in state.available_edges
                       for eid in required):
                    continue
                if any(rid not in state.available_nodes or
                       nodes[rid].capability < minimum for rid, minimum in
                       zip(path.resources, task.min_capability)):
                    continue
                if path_delay_s(env, path) <= task.deadline_s:
                    output.append(path)
    return tuple(output)


def task_effectiveness(env: Environment, state: State, task_id: str) -> float:
    path = state.assignment_map()[task_id]
    if path is None:
        return 0.0
    task = env.task_map()[task_id]
    if any(rid not in state.available_nodes or
           rid not in state.prepared_resources for rid in path.resources):
        return 0.0
    if any(eid not in state.available_edges or eid not in state.active_edges
           for eid in path_edges(path, task)):
        return 0.0
    nodes = env.node_map()
    return nodes[path.sensor].capability * nodes[path.decision].capability * nodes[path.interceptor].capability


def network_effectiveness(env: Environment, state: State) -> float:
    return sum(task.weight * task_effectiveness(env, state, task.task_id)
               for task in env.tasks) / sum(task.weight for task in env.tasks)
