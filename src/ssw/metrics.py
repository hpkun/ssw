"""五项核心评价量及分段恒定积分。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

from .feasibility import FeasibilityStatus, find_feasible_configuration
from .models import Assignment, Network
from .validation import validate_configuration

if TYPE_CHECKING:
    from .simulation import SimulationResult


@dataclass(frozen=True)
class Quality:
    value: float
    task_satisfaction: dict[str, int]


def quality(network: Network, assignments: Iterable[Assignment]) -> Quality:
    checked = validate_configuration(network, assignments)
    total = sum(task.weight for task in network.tasks)
    if total <= 0:
        raise ValueError("network must have tasks with positive total weight")
    states = {task.task_id: int(checked.task_valid[task.task_id]) for task in network.tasks}
    return Quality(sum(task.weight * states[task.task_id] for task in network.tasks) / total, states)


def scenario_feasibility(network: Network, original: Iterable[Assignment], budget: int = 100_000) -> FeasibilityStatus:
    return find_feasible_configuration(network, original, budget).status


def piecewise_constant_integral(samples: Iterable[tuple[float, float]], horizon: float) -> float:
    """样本表示事件发生后状态；同一时刻按输入顺序处理。"""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    area = 0.0
    previous_time = 0.0
    current_value = 0.0
    for time, value in samples:
        if time < previous_time or time > horizon:
            raise ValueError("sample times must be ordered within the horizon")
        if not 0 <= value <= 1:
            raise ValueError("quality must be within [0, 1]")
        area += (time - previous_time) * current_value
        previous_time = time
        current_value = value
    area += (horizon - previous_time) * current_value
    return area


def resilience(result: "SimulationResult") -> float:
    return piecewise_constant_integral(
        ((sample.time, sample.q) for sample in result.samples), result.horizon
    ) / result.horizon


def actual_reconfiguration_result(result: "SimulationResult") -> bool:
    """仅在主动配置变化实际生效且恢复扰动中断任务时为真。"""
    from .simulation import EventKind

    initial = result.samples[0].task_satisfaction
    disturbed = next(s.task_satisfaction for s in result.samples if s.kind == EventKind.DISTURBANCE)
    affected = {task_id for task_id, valid in initial.items() if valid and not disturbed[task_id]}
    if not affected:
        return False
    return any(
        s.kind == EventKind.ACTIVATION
        and s.assignments != result.initial_assignments
        and all(s.task_satisfaction[task_id] == 1 for task_id in affected)
        and validate_configuration(result.post_disturbance_network, s.assignments).valid
        for s in result.samples
    )


def reconfiguration_time(result: "SimulationResult") -> float | None:
    if not actual_reconfiguration_result(result):
        return None
    from .simulation import EventKind
    activation = next(s.time for s in result.samples if s.kind == EventKind.ACTIVATION)
    return activation - result.disturbance_time


@dataclass(frozen=True)
class Comparison:
    r_rec: float
    r_no: float
    delta_r: float


def compare_runs(reconfigured: "SimulationResult", baseline: "SimulationResult") -> Comparison:
    if (reconfigured.horizon != baseline.horizon
            or reconfigured.network != baseline.network
            or reconfigured.initial_assignments != baseline.initial_assignments
            or reconfigured.disturbance_time != baseline.disturbance_time
            or reconfigured.post_disturbance_network != baseline.post_disturbance_network):
        raise ValueError("runs must share initial state, disturbance and horizon")
    r_rec, r_no = resilience(reconfigured), resilience(baseline)
    return Comparison(r_rec, r_no, r_rec - r_no)
