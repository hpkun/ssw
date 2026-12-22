"""第二章的静态 SDIT 图、作战循环与独立运行状态。"""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, isclose, isfinite
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .parameters import ModelParameters

ResourceType = Literal["S", "D", "I"]
NodeType = Literal["S", "D", "I", "T"]
RelationType = Literal["TS", "SD", "DS", "DI", "IT", "SS", "DD"]
LoopType = Literal["CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7"]
INFO_RELATIONS = frozenset(("SD", "DS", "DI", "SS", "DD"))
RELATION_TYPES: dict[str, tuple[str, str]] = {
    "TS": ("T", "S"), "SD": ("S", "D"), "DS": ("D", "S"),
    "DI": ("D", "I"), "IT": ("I", "T"), "SS": ("S", "S"),
    "DD": ("D", "D"),
}
LOOP_TEMPLATES: dict[str, tuple[str, ...]] = {
    "CL1": ("T", "S", "D", "I", "T"),
    "CL2": ("T", "S", "S", "D", "I", "T"),
    "CL3": ("T", "S", "D", "D", "I", "T"),
    "CL4": ("T", "S", "S", "D", "D", "I", "T"),
    "CL5": ("T", "S", "D", "S", "D", "I", "T"),
    "CL6": ("T", "S", "S", "D", "S", "D", "I", "T"),
    "CL7": ("T", "S", "D", "D", "S", "D", "I", "T"),
}


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("ID must be a nonempty string")


def _nonnegative(value: float, name: str, *, strict: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < 0 or strict and value == 0):
        raise ValueError(f"{name} must be a finite {'positive' if strict else 'nonnegative'} number")


def _position(value: tuple[float, float]) -> None:
    if (not isinstance(value, tuple) or len(value) != 2
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not isfinite(x) for x in value)):
        raise ValueError("position must be a finite (x, y) tuple")


@dataclass(frozen=True)
class ResourceNode:
    node_id: str
    node_type: ResourceType
    position: tuple[float, float]
    capability: float
    effective_range: float
    capacity: int
    activation_cost: float
    bind_cost: float
    unbind_cost: float
    control_range: float | None = None

    def __post_init__(self) -> None:
        _identifier(self.node_id)
        if self.node_type not in ("S", "D", "I"):
            raise ValueError("invalid resource node type")
        _position(self.position)
        _nonnegative(self.capability, "capability")
        if self.capability > 1:
            raise ValueError("capability must be <= 1")
        _nonnegative(self.effective_range, "effective_range", strict=True)
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be a positive integer")
        for name in ("activation_cost", "bind_cost", "unbind_cost"):
            _nonnegative(getattr(self, name), name)
        if self.control_range is not None:
            _nonnegative(self.control_range, "control_range", strict=True)
        if self.node_type == "D" and self.control_range is None:
            raise ValueError("D node requires control_range")
        if self.node_type != "D" and self.control_range is not None:
            raise ValueError("control_range belongs only to D nodes")


@dataclass(frozen=True)
class TargetNode:
    node_id: str
    position: tuple[float, float]
    task_weight: float = 1.0
    node_type: Literal["T"] = "T"

    def __post_init__(self) -> None:
        _identifier(self.node_id)
        _position(self.position)
        _nonnegative(self.task_weight, "task_weight", strict=True)
        if self.node_type != "T":
            raise ValueError("target node must have type T")


Node = ResourceNode | TargetNode


@dataclass(frozen=True)
class DirectedEdge:
    edge_id: str
    source: str
    target: str
    relation: RelationType
    distance: float
    reliability: float | None
    allowed: bool = True

    def __post_init__(self) -> None:
        for value in (self.edge_id, self.source, self.target):
            _identifier(value)
        if self.relation not in RELATION_TYPES:
            raise ValueError("invalid relation type")
        if self.source == self.target or not self.allowed:
            raise ValueError("self-loop or noncandidate edge")
        _nonnegative(self.distance, "distance")
        if self.relation in INFO_RELATIONS:
            if self.reliability is None or not 0 < self.reliability <= 1:
                raise ValueError("communication edge requires reliability in (0,1]")
        elif self.reliability is not None:
            raise ValueError("TS/IT do not have communication reliability")


@dataclass(frozen=True)
class CombatLoop:
    loop_id: str
    target_id: str
    loop_type: LoopType
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.loop_id)
        _identifier(self.target_id)
        if self.loop_type not in LOOP_TEMPLATES:
            raise ValueError("unknown loop type")
        object.__setattr__(self, "node_ids", tuple(self.node_ids))
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        if (len(self.node_ids) != len(LOOP_TEMPLATES[self.loop_type])
                or len(self.edge_ids) != len(self.node_ids) - 1
                or self.node_ids[0] != self.target_id
                or self.node_ids[-1] != self.target_id
                or len(set(self.node_ids[1:-1])) != len(self.node_ids) - 2):
            raise ValueError("invalid loop sequence or repeated resource")

    @property
    def resources(self) -> tuple[str, ...]:
        return self.node_ids[1:-1]


@dataclass(frozen=True)
class NetworkDefinition:
    nodes: tuple[Node, ...]
    allowed_edges: tuple[DirectedEdge, ...]
    initial_edge_ids: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "allowed_edges", tuple(self.allowed_edges))
        object.__setattr__(self, "initial_edge_ids", frozenset(self.initial_edge_ids))
        node_ids = [n.node_id for n in self.nodes]
        edge_ids = [e.edge_id for e in self.allowed_edges]
        triples = [(e.relation, e.source, e.target) for e in self.allowed_edges]
        if (len(set(node_ids)) != len(node_ids) or len(set(edge_ids)) != len(edge_ids)
                or len(set(triples)) != len(triples)):
            raise ValueError("duplicate node or edge ID")
        nodes = {n.node_id: n for n in self.nodes}
        for edge in self.allowed_edges:
            if edge.source not in nodes or edge.target not in nodes:
                raise ValueError("unknown edge endpoint")
            if (nodes[edge.source].node_type, nodes[edge.target].node_type
                    ) != RELATION_TYPES[edge.relation]:
                raise ValueError("edge direction/type mismatch")
            source, target = nodes[edge.source], nodes[edge.target]
            if not isclose(edge.distance, dist(source.position, target.position),
                           rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("edge distance disagrees with node coordinates")
            if (edge.relation == "TS" and edge.distance > target.effective_range
                    or edge.relation == "IT" and edge.distance > source.effective_range
                    or edge.relation == "DI" and edge.distance > source.control_range):
                raise ValueError("functional spatial range exceeded")
        if not self.initial_edge_ids <= set(edge_ids):
            raise ValueError("initial edges must be candidates")


@dataclass(frozen=True)
class NetworkState:
    time: float
    available_nodes: frozenset[str]
    prepared_resources: frozenset[str]
    configured_info_edges: frozenset[str]
    available_edges: frozenset[str]
    assignments: tuple[tuple[str, CombatLoop | None], ...]
    staged_bindings: frozenset[tuple[str, str]] = frozenset()
    released_bindings: frozenset[tuple[str, str]] = frozenset()
    pending_loops: tuple[tuple[str, CombatLoop], ...] = ()

    def __post_init__(self) -> None:
        _nonnegative(self.time, "time")
        for field in ("available_nodes", "prepared_resources", "configured_info_edges",
                      "available_edges"):
            object.__setattr__(self, field, frozenset(getattr(self, field)))
        object.__setattr__(self, "assignments", tuple(self.assignments))
        object.__setattr__(self, "staged_bindings", frozenset(self.staged_bindings))
        object.__setattr__(self, "released_bindings", frozenset(self.released_bindings))
        object.__setattr__(self, "pending_loops", tuple(self.pending_loops))
        ids = [target_id for target_id, _ in self.assignments]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate target assignment")
        pending_ids = [target_id for target_id, _ in self.pending_loops]
        if len(pending_ids) != len(set(pending_ids)):
            raise ValueError("duplicate pending loop")

    def assigned_loop(self, target_id: str) -> CombatLoop | None:
        return dict(self.assignments)[target_id]

    def assignment_map(self) -> dict[str, CombatLoop | None]:
        return dict(self.assignments)

    def active_bindings(self) -> frozenset[tuple[str, str]]:
        """已配置任务关系；包括准备中的新增绑定，排除已解除旧绑定。"""
        assigned = {(tid, rid) for tid, loop in self.assignments if loop is not None
                    for rid in loop.resources}
        return frozenset((assigned - self.released_bindings) | self.staged_bindings)


@dataclass(frozen=True)
class GeneratedNetwork:
    network: NetworkDefinition
    initial_state: NetworkState
    seed: int
    attempt: int
    parameters: ModelParameters
