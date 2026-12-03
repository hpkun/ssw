"""不可变的网络、任务与配置数据模型。"""

from dataclasses import dataclass, replace
from math import hypot, isfinite
from numbers import Real
from typing import Literal

FunctionType = Literal["S", "D", "A"]
REQUIRED_FUNCTIONS = ("S", "D", "A")


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class Node:
    node_id: str
    alive: bool = True
    position: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _nonempty(self.node_id, "node_id")
        if self.position is not None:
            if (not isinstance(self.position, (tuple, list)) or len(self.position) != 2
                    or any(isinstance(value, bool) or not isinstance(value, Real)
                           or not isfinite(value) for value in self.position)):
                raise ValueError("position must contain two finite real coordinates")
            object.__setattr__(self, "position", tuple(float(value) for value in self.position))


def node_distance(left: Node, right: Node) -> float:
    """两节点均有坐标时返回欧氏距离；无坐标时沿用零空间代价。"""
    if left.position is None or right.position is None:
        return 0.0
    return hypot(left.position[0] - right.position[0],
                 left.position[1] - right.position[1])


@dataclass(frozen=True)
class Resource:
    resource_id: str
    node_id: str
    function_type: FunctionType
    capacity: int = 1
    available: bool = True
    effective_range: float | None = None

    def __post_init__(self) -> None:
        _nonempty(self.resource_id, "resource_id")
        _nonempty(self.node_id, "node_id")
        if self.function_type not in REQUIRED_FUNCTIONS:
            raise ValueError("function_type must be S, D or A")
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if self.effective_range is not None:
            value = self.effective_range
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
                raise ValueError("effective_range must be a positive finite real number")
            object.__setattr__(self, "effective_range", float(value))


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    enabled: bool = True

    def __post_init__(self) -> None:
        _nonempty(self.source, "source")
        _nonempty(self.target, "target")


@dataclass(frozen=True)
class Task:
    task_id: str
    required_functions: tuple[str, str, str] = REQUIRED_FUNCTIONS
    demand: int = 1
    weight: float = 1.0
    target_position: tuple[float, float] | None = None
    mission_type: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.task_id, "task_id")
        object.__setattr__(self, "required_functions", tuple(self.required_functions))
        if tuple(self.required_functions) != REQUIRED_FUNCTIONS:
            raise ValueError("phase one requires S->D->A")
        if type(self.demand) is not int or self.demand < 1:
            raise ValueError("demand must be a positive integer")
        if isinstance(self.weight, bool) or not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("weight must be finite and positive")
        if self.target_position is not None:
            position = self.target_position
            if (not isinstance(position, (tuple, list)) or len(position) != 2
                    or any(isinstance(value, bool) or not isinstance(value, Real)
                           or not isfinite(value) for value in position)):
                raise ValueError("target_position must contain two finite real coordinates")
            object.__setattr__(self, "target_position", tuple(float(value) for value in position))
        if self.mission_type is not None:
            _nonempty(self.mission_type, "mission_type")


def coverage_violation_reason(node: Node, resource: Resource, task: Task) -> str | None:
    """空间任务 S/A 槽位的唯一闭边界覆盖判据。"""
    if task.target_position is None or resource.function_type == "D":
        return None
    if node.position is None:
        return "missing host node coordinates"
    if resource.effective_range is None:
        return "missing resource effective_range"
    if hypot(node.position[0] - task.target_position[0],
             node.position[1] - task.target_position[1]) > resource.effective_range:
        return "target outside resource effective_range"
    return None


def resource_covers_task(node: Node, resource: Resource, task: Task) -> bool:
    return coverage_violation_reason(node, resource, task) is None


@dataclass(frozen=True)
class Assignment:
    task_id: str
    s: str
    d: str
    a: str

    def __post_init__(self) -> None:
        for name in ("task_id", "s", "d", "a"):
            _nonempty(getattr(self, name), name)

    @property
    def resource_ids(self) -> tuple[str, str, str]:
        return self.s, self.d, self.a


@dataclass(frozen=True)
class Disturbance:
    failed_resources: tuple[str, ...] = ()
    failed_nodes: tuple[str, ...] = ()
    failed_links: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("failed_resources", "failed_nodes"):
            if isinstance(getattr(self, field_name), str):
                raise ValueError(f"{field_name} must be a collection of identifiers")
            values = tuple(getattr(self, field_name))
            for value in values:
                _nonempty(value, field_name)
            object.__setattr__(self, field_name, tuple(sorted(set(values))))
        if isinstance(self.failed_links, str):
            raise ValueError("failed_links must be a collection of directed pairs")
        links = tuple(self.failed_links)
        for link in links:
            if not isinstance(link, (tuple, list)) or len(link) != 2:
                raise ValueError("failed_links entries must be source-target pairs")
            _nonempty(link[0], "link source")
            _nonempty(link[1], "link target")
        object.__setattr__(self, "failed_links", tuple(sorted(set(tuple(link) for link in links))))


@dataclass(frozen=True)
class DisturbanceWave:
    time: float
    disturbance: Disturbance

    def __post_init__(self) -> None:
        if isinstance(self.time, bool) or not isinstance(self.time, (int, float)) or not isfinite(self.time) or self.time < 0:
            raise ValueError("wave time must be finite and nonnegative")
        if not isinstance(self.disturbance, Disturbance):
            raise TypeError("wave disturbance must be a Disturbance")
        if not (self.disturbance.failed_resources or self.disturbance.failed_nodes
                or self.disturbance.failed_links):
            raise ValueError("wave disturbance must not be empty")


@dataclass(frozen=True)
class Network:
    nodes: tuple[Node, ...]
    resources: tuple[Resource, ...]
    links: tuple[Link, ...]
    tasks: tuple[Task, ...]

    def __post_init__(self) -> None:
        # 转为元组，避免调用方传入可变列表后修改网络。
        for name in ("nodes", "resources", "links", "tasks"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for values, key, label in (
            (self.nodes, lambda x: x.node_id, "node"),
            (self.resources, lambda x: x.resource_id, "resource"),
            (self.tasks, lambda x: x.task_id, "task"),
            (self.links, lambda x: (x.source, x.target), "link"),
        ):
            ids = [key(x) for x in values]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {label} identifier")
        node_ids = {n.node_id for n in self.nodes}
        if any(r.node_id not in node_ids for r in self.resources):
            raise ValueError("resource refers to unknown node")
        if any(l.source not in node_ids or l.target not in node_ids for l in self.links):
            raise ValueError("link refers to unknown node")

    def with_failed_resource(self, resource_id: str) -> "Network":
        if resource_id not in {r.resource_id for r in self.resources}:
            raise ValueError(f"unknown resource: {resource_id}")
        return self.apply_disturbance(Disturbance(failed_resources=(resource_id,)))

    def apply_disturbance(self, disturbance: Disturbance) -> "Network":
        """验证所有引用后，返回施加三类故障的新网络。"""
        if not isinstance(disturbance, Disturbance):
            raise TypeError("disturbance must be a Disturbance")
        if set(disturbance.failed_resources) - {r.resource_id for r in self.resources}:
            raise ValueError("unknown resource in disturbance")
        if set(disturbance.failed_nodes) - {n.node_id for n in self.nodes}:
            raise ValueError("unknown node in disturbance")
        if set(disturbance.failed_links) - {(l.source, l.target) for l in self.links}:
            raise ValueError("unknown directed link in disturbance")
        return Network(
            tuple(replace(n, alive=False) if n.node_id in disturbance.failed_nodes else n
                  for n in self.nodes),
            tuple(replace(r, available=False) if r.resource_id in disturbance.failed_resources else r
                  for r in self.resources),
            tuple(replace(l, enabled=False) if (l.source, l.target) in disturbance.failed_links else l
                  for l in self.links),
            self.tasks,
        )
