"""固定区域 SDIT 杀伤网的不可变数据对象。"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Fault:
    object_id: str
    time_s: float


@dataclass(frozen=True)
class OperationEvent:
    event_id: str
    operation_type: str
    object_id: str
    related_tasks: tuple[str, ...]
    start_time_s: float
    end_time_s: float
    duration_s: float
    cost: float
    status: str
    path: TaskPath | None = None


@dataclass(frozen=True)
class Snapshot:
    time_s: float
    state: State
    cause: str
    P: float


@dataclass(frozen=True)
class Trace:
    before: State
    damaged: State
    final: State
    faults: tuple[Fault, ...]
    operations: tuple[OperationEvent, ...]
    snapshots: tuple[Snapshot, ...]
    plan_valid: bool
    completed: bool
    t_ps: float | None
    t_pe: float | None
    t_es: float | None
    t_f: float | None
    planning_s: float | None
    incomplete_reason: str | None = None
