"""离散事件仿真：扰动、决策、新配置生效分别记录。"""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real
from statistics import fmean
from types import MappingProxyType
from typing import Iterable, Mapping

from .metrics import quality
from .models import Assignment, Disturbance, DisturbanceWave, Network, node_distance
from .policies import ReconfigurationPolicy
from .validation import validate_configuration


class EventKind(str, Enum):
    INITIAL = "INITIAL"
    DISTURBANCE = "DISTURBANCE"
    DECISION = "DECISION"
    ACTIVATION = "ACTIVATION"
    CANCELLED = "CANCELLED"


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
    disturbance: Disturbance = Disturbance()
    max_reconfig_time: float | None = None

    @property
    def final_assignments(self) -> tuple[Assignment, ...]:
        return self.samples[-1].assignments


@dataclass(frozen=True)
class TransitionDelayModel:
    """参数化假设模型（非实测装备延迟）：槽位变更与平均空间位移增加切换耗时。"""

    base_delay: float = 1.0
    per_changed_slot: float = 0.0
    per_distance_unit: float = 0.0

    def __post_init__(self) -> None:
        for name in ("base_delay", "per_changed_slot", "per_distance_unit"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a finite nonnegative real number")

    def compute(self, network: Network, before: tuple[Assignment, ...],
                after: tuple[Assignment, ...]) -> float:
        """按 task_id 对齐配置；仅有坐标的改接槽位参与平均空间位移。"""
        previous = {assignment.task_id: assignment for assignment in before}
        current = {assignment.task_id: assignment for assignment in after}
        resources = {resource.resource_id: resource for resource in network.resources}
        nodes = {node.node_id: node for node in network.nodes}
        changed = 0
        shifts = []
        for task_id in previous.keys() | current.keys():
            old, new = previous.get(task_id), current.get(task_id)
            if old is None or new is None:
                changed += 3
                continue
            for old_id, new_id in zip(old.resource_ids, new.resource_ids):
                if old_id == new_id:
                    continue
                changed += 1
                old_node = nodes[resources[old_id].node_id]
                new_node = nodes[resources[new_id].node_id]
                if old_node.position is not None and new_node.position is not None:
                    shifts.append(node_distance(old_node, new_node))
        return (self.base_delay + self.per_changed_slot * changed
                + self.per_distance_unit * (fmean(shifts) if shifts else 0.0))


def run_simulation(
    network: Network,
    initial_assignments: Iterable[Assignment],
    disturbance: str | Disturbance,
    policy: ReconfigurationPolicy,
    *,
    disturbance_time: float = 0.0,
    horizon: float = 10.0,
    decision_delay: float = 1.0,
    transition_delay: float = 1.0,
    max_reconfig_time: float | None = None,
    transition_delay_model: TransitionDelayModel | None = None,
) -> SimulationResult:
    """策略在扰动后规划；只有 ACTIVATION 事件才替换正在运行的配置。"""
    if not isfinite(horizon) or horizon <= 0 or not isfinite(disturbance_time) or not 0 <= disturbance_time <= horizon:
        raise ValueError("invalid horizon or disturbance time")
    if not isfinite(decision_delay) or not isfinite(transition_delay) or decision_delay < 0 or transition_delay < 0:
        raise ValueError("delays must be finite and nonnegative")
    if max_reconfig_time is not None and (not isfinite(max_reconfig_time) or max_reconfig_time < 0):
        raise ValueError("max_reconfig_time must be finite and nonnegative")
    if transition_delay_model is not None and not isinstance(transition_delay_model, TransitionDelayModel):
        raise TypeError("transition_delay_model must be a TransitionDelayModel")
    if isinstance(disturbance, str):
        disturbance = Disturbance(failed_resources=(disturbance,))
    if not isinstance(disturbance, Disturbance):
        raise TypeError("disturbance must be a resource ID or Disturbance")
    initial = tuple(sorted(initial_assignments, key=lambda a: a.task_id))
    if not validate_configuration(network, initial).valid:
        raise ValueError("initial configuration must be valid")
    samples: list[TimeSample] = []

    def record(time: float, kind: EventKind, state: Network, assignments: tuple[Assignment, ...]) -> None:
        q = quality(state, assignments)
        samples.append(TimeSample(time, kind, q.value, q.task_satisfaction, assignments))

    record(0.0, EventKind.INITIAL, network, initial)
    disturbed_network = network.apply_disturbance(disturbance)
    record(disturbance_time, EventKind.DISTURBANCE, disturbed_network, initial)
    before = validate_configuration(disturbed_network, initial)
    affected = {tid for tid, valid in before.task_valid.items() if not valid}
    healthy = {tid for tid, valid in before.task_valid.items() if valid}
    plan = policy.plan(disturbed_network, initial)
    if plan is not None:
        plan = tuple(sorted(plan, key=lambda a: a.task_id))
        checked = validate_configuration(disturbed_network, plan)
        if (plan != initial and checked.consistent
                and all(checked.task_valid[tid] for tid in healthy)
                and any(checked.task_valid[tid] for tid in affected)):
            decision_time = disturbance_time + decision_delay
            actual_transition_delay = (transition_delay_model.compute(network, initial, plan)
                                       if transition_delay_model is not None else transition_delay)
            activation_time = decision_time + actual_transition_delay
            if decision_time <= horizon:
                record(decision_time, EventKind.DECISION, disturbed_network, initial)
            if activation_time <= horizon:
                record(activation_time, EventKind.ACTIVATION, disturbed_network, plan)
    return SimulationResult(network, disturbed_network, initial, disturbance_time, horizon,
                            tuple(samples), disturbance, max_reconfig_time)


@dataclass(frozen=True)
class WaveRecord:
    wave_index: int
    time: float
    disturbance: Disturbance
    pre_q: float
    post_disturbance_q: float
    newly_affected_task_ids: tuple[str, ...]
    unsatisfied_task_ids: tuple[str, ...]
    preempted_previous_wave: int | None
    plan_status: str
    decision_time: float | None
    activation_time: float | None
    cancelled_time: float | None
    wave_affected_recovery: float | None
    wave_full_recovery: bool | None
    wave_reconfig_time: float | None


@dataclass(frozen=True)
class MultiWaveSimulationResult:
    network: Network
    final_network: Network
    post_wave_networks: tuple[Network, ...]
    initial_assignments: tuple[Assignment, ...]
    waves: tuple[DisturbanceWave, ...]
    horizon: float
    samples: tuple[TimeSample, ...]
    wave_records: tuple[WaveRecord, ...]
    max_reconfig_time: float | None = None

    @property
    def final_assignments(self) -> tuple[Assignment, ...]:
        return self.samples[-1].assignments


@dataclass
class _PendingPlan:
    origin_wave_index: int
    decision_time: float
    activation_time: float
    target: tuple[Assignment, ...]
    decision_recorded: bool = False


@dataclass
class _WaveProgress:
    wave_index: int
    time: float
    disturbance: Disturbance
    pre_q: float
    post_disturbance_q: float
    newly_affected_task_ids: tuple[str, ...]
    unsatisfied_task_ids: tuple[str, ...]
    preempted_previous_wave: int | None = None
    plan_status: str = "NO_ACTION"
    decision_time: float | None = None
    activation_time: float | None = None
    cancelled_time: float | None = None
    interval_activation: TimeSample | None = None


def _valid_time(value: float, *, positive: bool = False) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and isfinite(value) and (value > 0 if positive else value >= 0))


def run_multi_wave_simulation(
    network: Network,
    initial_assignments: Iterable[Assignment],
    waves: Iterable[DisturbanceWave],
    policy: ReconfigurationPolicy,
    *,
    horizon: float = 10.0,
    decision_delay: float = 1.0,
    transition_delay: float = 1.0,
    max_reconfig_time: float | None = None,
    transition_delay_model: TransitionDelayModel | None = None,
) -> MultiWaveSimulationResult:
    """累积损毁下的单在途方案仿真；新波先打击，再复核同刻生效。"""
    if not _valid_time(horizon, positive=True):
        raise ValueError("horizon must be finite and positive")
    if not _valid_time(decision_delay) or not _valid_time(transition_delay):
        raise ValueError("delays must be finite and nonnegative")
    if max_reconfig_time is not None and not _valid_time(max_reconfig_time):
        raise ValueError("max_reconfig_time must be finite and nonnegative")
    if transition_delay_model is not None and not isinstance(transition_delay_model, TransitionDelayModel):
        raise TypeError("transition_delay_model must be a TransitionDelayModel")
    waves = tuple(waves)
    if not waves:
        raise ValueError("waves must not be empty")
    previous_time = -1.0
    for wave in waves:
        if not isinstance(wave, DisturbanceWave):
            raise TypeError("waves must contain DisturbanceWave instances")
        if wave.time <= previous_time or wave.time > horizon:
            raise ValueError("wave times must increase strictly within horizon")
        previous_time = wave.time
    initial = tuple(sorted(initial_assignments, key=lambda a: a.task_id))
    if not validate_configuration(network, initial).valid:
        raise ValueError("initial configuration must be valid")

    current_net = network
    current_assignments = initial
    samples: list[TimeSample] = []
    progress: list[_WaveProgress] = []
    snapshots: list[Network] = []
    pending: _PendingPlan | None = None

    def record(time: float, kind: EventKind) -> TimeSample:
        q = quality(current_net, current_assignments)
        sample = TimeSample(time, kind, q.value, q.task_satisfaction, current_assignments)
        samples.append(sample)
        return sample

    def activate(plan: _PendingPlan, interval_index: int) -> None:
        nonlocal current_assignments
        current_assignments = plan.target
        sample = record(plan.activation_time, EventKind.ACTIVATION)
        origin = progress[plan.origin_wave_index - 1]
        origin.plan_status = "ACTIVATED"
        origin.activation_time = plan.activation_time
        progress[interval_index].interval_activation = sample

    record(0.0, EventKind.INITIAL)
    for index, wave in enumerate(waves, 1):
        time = wave.time
        # 同刻事件暂不推进：本波打击应先于旧方案复核和可能的生效。
        if pending is not None:
            if not pending.decision_recorded and pending.decision_time < time:
                record(pending.decision_time, EventKind.DECISION)
                progress[pending.origin_wave_index - 1].decision_time = pending.decision_time
                pending.decision_recorded = True
            if pending.activation_time < time:
                activate(pending, index - 2)
                pending = None

        before = quality(current_net, current_assignments)
        current_net = current_net.apply_disturbance(wave.disturbance)
        snapshots.append(current_net)
        disturbed = record(time, EventKind.DISTURBANCE)
        newly_affected = tuple(task.task_id for task in network.tasks
                               if before.task_satisfaction[task.task_id]
                               and not disturbed.task_satisfaction[task.task_id])
        unsatisfied = tuple(task.task_id for task in network.tasks
                            if not disturbed.task_satisfaction[task.task_id])
        healthy = tuple(task.task_id for task in network.tasks
                        if disturbed.task_satisfaction[task.task_id])
        state = _WaveProgress(index, time, wave.disturbance, before.value, disturbed.q,
                              newly_affected, unsatisfied)
        progress.append(state)

        if pending is not None:
            recheck = validate_configuration(current_net, pending.target)
            keep = (recheck.consistent
                    and all(recheck.task_valid[tid] for tid in healthy)
                    and any(recheck.task_valid[tid] for tid in unsatisfied)
                    and pending.target != current_assignments)
            if keep:
                if not pending.decision_recorded and pending.decision_time == time:
                    record(time, EventKind.DECISION)
                    progress[pending.origin_wave_index - 1].decision_time = time
                    pending.decision_recorded = True
                if pending.activation_time == time:
                    activate(pending, index - 1)
                    pending = None
            else:
                record(time, EventKind.CANCELLED)
                origin = progress[pending.origin_wave_index - 1]
                origin.plan_status = "CANCELLED"
                origin.cancelled_time = time
                state.preempted_previous_wave = pending.origin_wave_index
                pending = None

        if (pending is None and unsatisfied
                and (newly_affected or state.preempted_previous_wave is not None)):
            plan = policy.plan(current_net, current_assignments)
            if plan is not None:
                plan = tuple(sorted(plan, key=lambda assignment: assignment.task_id))
                checked = validate_configuration(current_net, plan)
                if (plan != current_assignments and checked.consistent
                        and all(checked.task_valid[tid] for tid in healthy)
                        and any(checked.task_valid[tid] for tid in unsatisfied)):
                    decision_time = time + decision_delay
                    actual_transition_delay = (
                        transition_delay_model.compute(current_net, current_assignments, plan)
                        if transition_delay_model is not None else transition_delay)
                    activation_time = decision_time + actual_transition_delay
                    pending = _PendingPlan(index, decision_time, activation_time, plan)
                    if decision_time == time:
                        record(time, EventKind.DECISION)
                        state.decision_time = time
                        pending.decision_recorded = True
                    if activation_time == time:
                        activate(pending, index - 1)
                        pending = None

    if pending is not None:
        if not pending.decision_recorded and pending.decision_time <= horizon:
            record(pending.decision_time, EventKind.DECISION)
            progress[pending.origin_wave_index - 1].decision_time = pending.decision_time
            pending.decision_recorded = True
        if pending.activation_time <= horizon:
            activate(pending, len(waves) - 1)
        else:
            progress[pending.origin_wave_index - 1].plan_status = "OUTSIDE_HORIZON"

    weights = {task.task_id: task.weight for task in network.tasks}
    records = []
    for state, post_net in zip(progress, snapshots):
        affected = state.unsatisfied_task_ids
        activation = state.interval_activation
        if not affected:
            ratio = full = duration = None
        elif (activation is None or (max_reconfig_time is not None
                                      and activation.time - state.time > max_reconfig_time)):
            ratio, full, duration = 0.0, False, None
        else:
            ratio = (sum(weights[tid] * activation.task_satisfaction[tid] for tid in affected)
                     / sum(weights[tid] for tid in affected))
            full = validate_configuration(post_net, activation.assignments).valid
            duration = activation.time - state.time if ratio > 0 else None
        records.append(WaveRecord(
            state.wave_index, state.time, state.disturbance, state.pre_q,
            state.post_disturbance_q, state.newly_affected_task_ids,
            state.unsatisfied_task_ids, state.preempted_previous_wave,
            state.plan_status, state.decision_time, state.activation_time,
            state.cancelled_time, ratio, full, duration))
    return MultiWaveSimulationResult(
        network, current_net, tuple(snapshots), initial, waves, horizon,
        tuple(samples), tuple(records), max_reconfig_time)
