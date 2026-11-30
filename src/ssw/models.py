"""不可变的网络、任务与配置数据模型。"""

from dataclasses import dataclass
from math import isfinite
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

    def __post_init__(self) -> None:
        _nonempty(self.node_id, "node_id")


@dataclass(frozen=True)
class Resource:
    resource_id: str
    node_id: str
    function_type: FunctionType
    capacity: int = 1
    available: bool = True

    def __post_init__(self) -> None:
        _nonempty(self.resource_id, "resource_id")
        _nonempty(self.node_id, "node_id")
        if self.function_type not in REQUIRED_FUNCTIONS:
            raise ValueError("function_type must be S, D or A")
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be a positive integer")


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

    def __post_init__(self) -> None:
        _nonempty(self.task_id, "task_id")
        object.__setattr__(self, "required_functions", tuple(self.required_functions))
        if tuple(self.required_functions) != REQUIRED_FUNCTIONS:
            raise ValueError("phase one requires S->D->A")
        if type(self.demand) is not int or self.demand < 1:
            raise ValueError("demand must be a positive integer")
        if isinstance(self.weight, bool) or not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("weight must be finite and positive")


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
        return Network(
            self.nodes,
            tuple(Resource(r.resource_id, r.node_id, r.function_type, r.capacity,
                           False if r.resource_id == resource_id else r.available)
                  for r in self.resources),
            self.links,
            self.tasks,
        )
