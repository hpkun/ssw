"""依据空间距离和指挥权限生成四类必要有向关系。"""

from __future__ import annotations

from math import dist
from typing import Mapping

from .models import Edge, Node, Task, TaskPath


def edge_id(relation: str, source: str, target: str) -> str:
    return f"{relation}:{source}:{target}"


def path_edges(path: TaskPath, task: Task) -> tuple[str, str, str, str]:
    return (edge_id("TS", task.target_id, path.sensor),
            edge_id("SD", path.sensor, path.decision),
            edge_id("DI", path.decision, path.interceptor),
            edge_id("IT", path.interceptor, task.target_id))


def build_edges(nodes: tuple[Node, ...],
                permissions: Mapping[str, tuple[str, ...]], rules: dict
                ) -> tuple[Edge, ...]:
    by_kind = {kind: [node for node in nodes if node.kind == kind] for kind in "SDIT"}
    edges: list[Edge] = []
    for target in by_kind["T"]:
        for sensor in by_kind["S"]:
            if dist(target.position_km, sensor.position_km) <= sensor.range_km:
                edges.append(Edge(edge_id("TS", target.node_id, sensor.node_id),
                                  target.node_id, sensor.node_id, "TS", 0.0))
    for sensor in by_kind["S"]:
        for decision in by_kind["D"]:
            distance = dist(sensor.position_km, decision.position_km)
            if distance <= rules["SD"][sensor.equipment + "_km"]:
                edges.append(Edge(edge_id("SD", sensor.node_id, decision.node_id),
                                  sensor.node_id, decision.node_id, "SD",
                                  rules["SD"]["latency_base_s"] +
                                  distance * rules["SD"]["latency_per_km_s"]))
    for decision in by_kind["D"]:
        for interceptor in by_kind["I"]:
            distance = dist(decision.position_km, interceptor.position_km)
            limit = rules["DI"]["fighter_km" if interceptor.equipment.startswith("fighter")
                                 else "sam_km"]
            if interceptor.node_id in permissions[decision.node_id] and distance <= limit:
                edges.append(Edge(edge_id("DI", decision.node_id, interceptor.node_id),
                                  decision.node_id, interceptor.node_id, "DI",
                                  rules["DI"]["latency_base_s"] +
                                  distance * rules["DI"]["latency_per_km_s"]))
    for interceptor in by_kind["I"]:
        for target in by_kind["T"]:
            if dist(interceptor.position_km, target.position_km) <= interceptor.range_km:
                edges.append(Edge(edge_id("IT", interceptor.node_id, target.node_id),
                                  interceptor.node_id, target.node_id, "IT", 0.0))
    return tuple(sorted(edges, key=lambda edge: edge.edge_id))
