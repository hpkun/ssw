"""外部节点和连接故障；损伤不删除任务配置也不产生成本。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from random import Random
from typing import Literal

from .models import NetworkDefinition, NetworkState
from .topology import edge_status


@dataclass(frozen=True)
class FaultEvent:
    event_id: str
    fault_type: Literal["NODE_FAILURE", "LINK_FAILURE"]
    object_id: str
    time: float
    cost: float = 0.0

    def __post_init__(self) -> None:
        if (not self.event_id or not self.object_id
                or self.fault_type not in ("NODE_FAILURE", "LINK_FAILURE")
                or not isfinite(self.time) or self.time < 0 or self.cost != 0):
            raise ValueError("invalid zero-cost external fault")


def generate_resource_failures(network: NetworkDefinition, ratio: float,
                               *, seed: int, mode: str = "random", time: float = 0.0
                               ) -> tuple[FaultEvent, ...]:
    if not 0 <= ratio <= 1 or mode not in ("random", "key"):
        raise ValueError("invalid failure ratio or mode")
    resources = [node.node_id for node in network.nodes if node.node_type != "T"]
    count = round(len(resources) * ratio)
    if mode == "random":
        selected = Random(seed).sample(resources, count)
    else:
        degree = {rid: 0 for rid in resources}
        for edge in network.allowed_edges:
            if edge.edge_id in network.initial_edge_ids:
                if edge.source in degree:
                    degree[edge.source] += 1
                if edge.target in degree:
                    degree[edge.target] += 1
        selected = sorted(resources, key=lambda rid: (-degree[rid], rid))[:count]
    return tuple(FaultEvent(f"FAULT:{mode}:{index}:{rid}", "NODE_FAILURE", rid, time)
                 for index, rid in enumerate(selected))


def link_failure(edge_id: str, *, time: float = 0.0) -> FaultEvent:
    return FaultEvent(f"FAULT:link:{edge_id}", "LINK_FAILURE", edge_id, time)


def apply_fault(network: NetworkDefinition, state: NetworkState,
                event: FaultEvent) -> NetworkState:
    if event.time < state.time:
        raise ValueError("fault time precedes current state")
    if event.fault_type == "NODE_FAILURE":
        nodes = {node.node_id: node for node in network.nodes if node.node_type != "T"}
        if event.object_id not in nodes:
            raise ValueError("fault must identify a resource node")
        if event.object_id not in state.available_nodes:
            raise ValueError("resource is already unavailable")
        return replace(state, time=event.time,
                       available_nodes=state.available_nodes - {event.object_id})
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    if event.object_id not in edges:
        raise ValueError("link failure must identify a candidate edge")
    configured, _, _ = edge_status(network, state, event.object_id)
    if not configured:
        raise ValueError("link failure requires a currently configured relation")
    if event.object_id not in state.available_edges:
        raise ValueError("connection is already unavailable")
    return replace(state, time=event.time,
                   available_edges=state.available_edges - {event.object_id})
