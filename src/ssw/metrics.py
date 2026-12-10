"""单场景与多场景评价量及分段恒定积分。"""

from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING, Iterable

from .feasibility import FeasibilityStatus, find_feasible_configuration
from .models import Assignment, Network
from .validation import validate_configuration

if TYPE_CHECKING:
    from .policies import ReconfigurationPolicy
    from .scenarios import Scenario
    from .simulation import SimulationResult, TimeSample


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


def _affected_ids(result: "SimulationResult") -> tuple[str, ...]:
    from .simulation import EventKind

    initial = result.samples[0].task_satisfaction
    disturbed = next(s.task_satisfaction for s in result.samples if s.kind == EventKind.DISTURBANCE)
    return tuple(tid for tid, valid in initial.items() if valid and not disturbed[tid])


def _activation(result: "SimulationResult") -> "TimeSample | None":
    from .simulation import EventKind

    return next((sample for sample in result.samples if sample.kind == EventKind.ACTIVATION), None)


def affected_recovery_ratio(result: "SimulationResult", *, enforce_time_limit: bool = True) -> float:
    """受扰任务加权恢复比例；若没有受扰任务，抛出 ValueError。"""
    affected = _affected_ids(result)
    if not affected:
        raise ValueError("no tasks were affected by the disturbance")
    activation = _activation(result)
    if activation is None or (enforce_time_limit and result.max_reconfig_time is not None
                              and activation.time - result.disturbance_time > result.max_reconfig_time):
        return 0.0
    weights = {task.task_id: task.weight for task in result.network.tasks}
    return (sum(weights[tid] * activation.task_satisfaction[tid] for tid in affected)
            / sum(weights[tid] for tid in affected))


def actual_reconfiguration_result(result: "SimulationResult") -> bool:
    """Y：主动生效、在时限内完整恢复全部受扰任务及全配置。"""
    activation = _activation(result)
    if activation is None or not _affected_ids(result):
        return False
    return (activation.assignments != result.initial_assignments
            and affected_recovery_ratio(result) == 1.0
            and validate_configuration(result.post_disturbance_network, activation.assignments).valid)


def reconfiguration_time(result: "SimulationResult") -> float | None:
    if not _affected_ids(result) or affected_recovery_ratio(result) <= 0:
        return None
    activation = _activation(result)
    return activation.time - result.disturbance_time if activation is not None else None


@dataclass(frozen=True)
class Comparison:
    r_rec: float
    r_no: float
    delta_r: float


def compare_runs(reconfigured: "SimulationResult", baseline: "SimulationResult") -> Comparison:
    if (reconfigured.horizon != baseline.horizon
            or reconfigured.network != baseline.network
            or reconfigured.initial_assignments != baseline.initial_assignments
            or reconfigured.disturbance != baseline.disturbance
            or reconfigured.disturbance_time != baseline.disturbance_time
            or reconfigured.max_reconfig_time != baseline.max_reconfig_time
            or reconfigured.post_disturbance_network != baseline.post_disturbance_network):
        raise ValueError("runs must share initial state, disturbance and horizon")
    r_rec, r_no = resilience(reconfigured), resilience(baseline)
    return Comparison(r_rec, r_no, r_rec - r_no)


@dataclass(frozen=True)
class MultiScenarioSummary:
    total_scenarios: int
    feasible_count: int
    infeasible_count: int
    unknown_count: int
    p_pot_lower: float
    p_pot_upper: float
    p_unk: float
    p_act: float
    mean_affected_recovery: float
    mean_reconfig_time: float | None
    mean_r_rec: float
    mean_r_no: float
    mean_delta_r: float


def evaluate_scenarios(
    scenarios: Iterable["Scenario"], policy: "ReconfigurationPolicy", *,
    feasibility_budget: int = 100_000,
) -> MultiScenarioSummary:
    """独立运行并等权汇总场景；空集或无受扰任务场景抛出 ValueError。"""
    from .policies import NoReconfiguration
    from .simulation import run_simulation

    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("scenarios must not be empty")
    counts = {status: 0 for status in FeasibilityStatus}
    successful = 0
    ratios: list[float] = []
    times: list[float] = []
    rec_values: list[float] = []
    no_values: list[float] = []
    deltas: list[float] = []
    for scenario in scenarios:
        disturbed = scenario.network.apply_disturbance(scenario.disturbance)
        status = scenario_feasibility(disturbed, scenario.initial_assignments, feasibility_budget)
        counts[status] += 1
        kwargs = dict(disturbance_time=scenario.disturbance_time, horizon=scenario.horizon,
                      decision_delay=scenario.decision_delay, transition_delay=scenario.transition_delay,
                      max_reconfig_time=scenario.max_reconfig_time,
                      transition_delay_model=scenario.transition_delay_model)
        rec = run_simulation(scenario.network, scenario.initial_assignments,
                             scenario.disturbance, policy, **kwargs)
        no = run_simulation(scenario.network, scenario.initial_assignments,
                            scenario.disturbance, NoReconfiguration(), **kwargs)
        ratios.append(affected_recovery_ratio(rec))
        successful += int(actual_reconfiguration_result(rec))
        duration = reconfiguration_time(rec)
        if duration is not None:
            times.append(duration)
        comparison = compare_runs(rec, no)
        rec_values.append(comparison.r_rec)
        no_values.append(comparison.r_no)
        deltas.append(comparison.delta_r)
    total = len(scenarios)
    feasible = counts[FeasibilityStatus.FEASIBLE]
    unknown = counts[FeasibilityStatus.UNKNOWN]
    return MultiScenarioSummary(
        total, feasible, counts[FeasibilityStatus.INFEASIBLE], unknown,
        feasible / total, (feasible + unknown) / total, unknown / total,
        successful / total, fmean(ratios), fmean(times) if times else None,
        fmean(rec_values), fmean(no_values), fmean(deltas),
    )
