"""离散事件仿真：扰动、决策、新配置生效分别记录。"""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping

from .metrics import quality
from .models import Assignment, Network
from .policies import ReconfigurationPolicy
from .validation import validate_configuration


class EventKind(str, Enum):
    INITIAL = "INITIAL"
    DISTURBANCE = "DISTURBANCE"
    DECISION = "DECISION"
    ACTIVATION = "ACTIVATION"


@dataclass(frozen=True)
class TimeSample:
    time: float
    kind: EventKind
    q: float
    task_satisfaction: Mapping[str, int]
    assignments: tuple[Assignment, ...]

    def __post_init__(self) -> None:
        # 每条记录单独复制，并阻止外部改写已生成的满足状态。
        object.__setattr__(self, "task_satisfaction",
                           MappingProxyType(dict(self.task_satisfaction)))


@dataclass(frozen=True)
class SimulationResult:
    network: Network
    post_disturbance_network: Network
    initial_assignments: tuple[Assignment, ...]
    disturbance_time: float
    horizon: float
    samples: tuple[TimeSample, ...]

    @property
    def final_assignments(self) -> tuple[Assignment, ...]:
        return self.samples[-1].assignments


def run_simulation(
    network: Network,
    initial_assignments: Iterable[Assignment],
    failed_resource_id: str,
    policy: ReconfigurationPolicy,
    *,
    disturbance_time: float = 0.0,
    horizon: float = 10.0,
    decision_delay: float = 1.0,
    transition_delay: float = 1.0,
) -> SimulationResult:
    """策略在扰动后规划；只有 ACTIVATION 事件才替换正在运行的配置。"""
    if horizon <= 0 or not 0 <= disturbance_time <= horizon:
        raise ValueError("invalid horizon or disturbance time")
    if decision_delay < 0 or transition_delay < 0:
        raise ValueError("delays must be nonnegative")
    initial = tuple(sorted(initial_assignments, key=lambda a: a.task_id))
    if not validate_configuration(network, initial).valid:
        raise ValueError("initial configuration must be valid")
    samples: list[TimeSample] = []

    def record(time: float, kind: EventKind, state: Network, assignments: tuple[Assignment, ...]) -> None:
        q = quality(state, assignments)
        samples.append(TimeSample(time, kind, q.value, q.task_satisfaction, assignments))

    record(0.0, EventKind.INITIAL, network, initial)
    disturbed_network = network.with_failed_resource(failed_resource_id)
    record(disturbance_time, EventKind.DISTURBANCE, disturbed_network, initial)
    plan = policy.plan(disturbed_network, initial)
    if plan is not None:
        plan = tuple(sorted(plan, key=lambda a: a.task_id))
        if plan != initial and validate_configuration(disturbed_network, plan).valid:
            decision_time = disturbance_time + decision_delay
            activation_time = decision_time + transition_delay
            if decision_time <= horizon:
                record(decision_time, EventKind.DECISION, disturbed_network, initial)
            if activation_time <= horizon:
                record(activation_time, EventKind.ACTIVATION, disturbed_network, plan)
    return SimulationResult(network, disturbed_network, initial, disturbance_time, horizon, tuple(samples))
