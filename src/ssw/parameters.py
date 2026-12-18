"""第二章基准参数；空间阈值、概率、成本与时间集中定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from .models import INFO_RELATIONS, RELATION_TYPES, RelationType, ResourceType


@dataclass(frozen=True)
class RelationParameters:
    relation: RelationType
    probability: float
    max_distance: float | None = None
    characteristic_distance: float | None = None
    eta: float = 2.0
    base_link_cost: float = 1.0

    def __post_init__(self) -> None:
        if self.relation not in RELATION_TYPES:
            raise ValueError("unknown relation type")
        if (not isinstance(self.probability, (int, float))
                or not isfinite(self.probability) or not 0 <= self.probability <= 1):
            raise ValueError("probability outside [0,1]")
        if self.relation in INFO_RELATIONS:
            if any(value is None or not isinstance(value, (int, float))
                   or not isfinite(value) or value <= 0 for value in (
                       self.max_distance, self.characteristic_distance)):
                raise ValueError("information relation needs separate positive range and reliability scale")
        elif self.max_distance is not None or self.characteristic_distance is not None:
            raise ValueError("TS/IT do not use communication range or reliability distance")
        if (any(not isinstance(value, (int, float)) or not isfinite(value)
                for value in (self.eta, self.base_link_cost))
                or self.eta <= 0 or self.base_link_cost < 0):
            raise ValueError("invalid relation exponent/cost")


def _relation_defaults() -> tuple[RelationParameters, ...]:
    return (
        RelationParameters("TS", .50),
        RelationParameters("SD", .60, 150.0, 85.0),
        RelationParameters("DS", .30, 150.0, 85.0),
        RelationParameters("DI", .50, 150.0, 85.0),
        RelationParameters("IT", .50),
        RelationParameters("SS", .30, 135.0, 75.0),
        RelationParameters("DD", .30, 135.0, 75.0),
    )


@dataclass(frozen=True)
class ModelParameters:
    counts: tuple[int, int, int, int] = (27, 13, 18, 10)
    plane_size: tuple[float, float] = (200.0, 200.0)
    capability_levels: tuple[float, ...] = (.65, .75, .85, .95)
    s_range: float = 130.0
    d_range: float = 150.0
    i_range: float = 130.0
    resource_capacity: tuple[int, int, int] = (3, 3, 3)
    activation_costs: tuple[float, float, float] = (2.0, 4.0, 3.0)
    bind_costs: tuple[float, float, float] = (1.0, 2.0, 1.5)
    unbind_multiplier: float = 1.5
    link_distance_beta: float = .5
    link_disable_gamma: float = 1.2
    activation_duration: float = 2.0
    assignment_duration: float = 1.0
    link_duration: float = 1.0
    relations: tuple[RelationParameters, ...] = field(default_factory=_relation_defaults)
    max_attempts: int = 20
    initial_candidate_limit: int = 400
    initial_search_budget: int = 100_000

    def __post_init__(self) -> None:
        if (len(self.counts) != 4 or any(type(n) is not int or n < 1 for n in self.counts)
                or len(self.resource_capacity) != 3
                or any(type(n) is not int or n < 1 for n in self.resource_capacity)):
            raise ValueError("positive integer node counts/capacities required")
        if any(not isfinite(x) or x <= 0 for x in self.plane_size):
            raise ValueError("plane dimensions must be positive")
        if not self.capability_levels or any(not 0 <= c <= 1 for c in self.capability_levels):
            raise ValueError("capability levels must be within [0,1]")
        numeric = (self.s_range, self.d_range, self.i_range, self.unbind_multiplier,
                   self.link_distance_beta, self.link_disable_gamma,
                   self.activation_duration, self.assignment_duration, self.link_duration,
                   *self.activation_costs, *self.bind_costs)
        if any(not isfinite(x) or x < 0 for x in numeric):
            raise ValueError("invalid model cost/range/time")
        if not self.s_range or not self.d_range or not self.i_range:
            raise ValueError("functional ranges must be positive")
        if len(self.activation_costs) != 3 or len(self.bind_costs) != 3:
            raise ValueError("S/D/I cost triples required")
        if {r.relation for r in self.relations} != set(RELATION_TYPES) or len(self.relations) != 7:
            raise ValueError("all seven relation parameters required once")
        if (type(self.max_attempts) is not int or self.max_attempts < 1
                or type(self.initial_candidate_limit) is not int
                or self.initial_candidate_limit < 1
                or type(self.initial_search_budget) is not int
                or self.initial_search_budget < 1):
            raise ValueError("search limits must be positive integers")

    def relation(self, name: RelationType) -> RelationParameters:
        return next(item for item in self.relations if item.relation == name)

    def resource_costs(self, kind: ResourceType) -> tuple[float, float, float]:
        index = ("S", "D", "I").index(kind)
        bind = self.bind_costs[index]
        return self.activation_costs[index], bind, bind * self.unbind_multiplier
