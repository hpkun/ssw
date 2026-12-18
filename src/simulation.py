"""分段精确轨迹与逐链 BBM/MBB 容量安全切换。"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import dist, isfinite
from time import perf_counter
from types import MappingProxyType
from typing import Mapping

from .models import (ChainAssignment, DisturbanceWave, KillWebNetwork, SlotChange)
from .policies import ReconfigurationPolicy
from .topology import build_topology
from .validation import validate_assignments


@dataclass(frozen=True)
class ServiceInterval:
    start: float
    end: float
    active: int


@dataclass(frozen=True)
class ActivatedRebindEvent:
    time: float
    target_id: str
    old: ChainAssignment | None
    new: ChainAssignment
    changes: tuple[SlotChange, ...]
    handover_mode: str


@dataclass(frozen=True)
class CapacitySnapshot:
    time: float
    network: KillWebNetwork
    assignments: tuple[ChainAssignment, ...]
    reserved_resources: tuple[str, ...]


@dataclass(frozen=True)
class ReconfigDelayConfig:
    mode: str = "physical"
    decision_delay: float = 0.40
    base_setup: float = 0.20
    intra_host_delay: float = 0.15
    inter_host_delay: float = 0.45
    distance_coeff: float = 0.25
    setup_delay: float = 1.0
    handover_delay: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("physical", "uniform"):
            raise ValueError("unknown delay mode")
        if any(not isfinite(value) or value < 0 for value in (
                self.decision_delay, self.base_setup, self.intra_host_delay,
                self.inter_host_delay, self.distance_coeff, self.setup_delay,
                self.handover_delay)):
            raise ValueError("delays must be finite and nonnegative")

    def chain_setup(self, network: KillWebNetwork, new: ChainAssignment,
                    old: ChainAssignment | None) -> float:
        if self.mode == "uniform":
            return self.setup_delay + self.handover_delay
        _, intra, inter = new.change_counts(old, network)
        nodes = {n.node_id: n for n in network.nodes}
        resources = {r.resource_id: r for r in network.resources}
        hosts = [nodes[resources[rid].host_id] for rid in new.resources]
        ratios = [dist(a.position, b.position) / a.comm_radius_km
                  for a, b in zip(hosts, hosts[1:]) if a.node_id != b.node_id
                  and a.position is not None and b.position is not None
                  and a.comm_radius_km and a.comm_radius_km > 0]
        normalized = sum(ratios) / len(ratios) if ratios else 0.0
        return (self.base_setup + intra * self.intra_host_delay
                + inter * self.inter_host_delay + self.distance_coeff * normalized)


@dataclass(frozen=True)
class SimulationResult:
    horizon: float
    policy_name: str
    trajectories: Mapping[str, tuple[ServiceInterval, ...]]
    activated_rebinds: tuple[ActivatedRebindEvent, ...]
    capacity_snapshots: tuple[CapacitySnapshot, ...]
    planning_ms: tuple[float, ...]
    preempted_events: int
    final_assignments: tuple[ChainAssignment, ...]
    final_network: KillWebNetwork

    def q_at(self, time: float) -> float:
        if not 0 <= time <= self.horizon:
            raise ValueError("time outside observation window")
        if not self.trajectories:
            return 0.0
        if time == self.horizon:
            return len(self.final_assignments) / len(self.trajectories)
        return sum(next((interval.active for interval in intervals
                         if interval.start <= time < interval.end), 0)
                   for intervals in self.trajectories.values()) / len(self.trajectories)

    def resilience(self) -> float:
        if self.horizon <= 0 or not self.trajectories:
            return 0.0
        return sum((interval.end - interval.start) * interval.active
                   for intervals in self.trajectories.values()
                   for interval in intervals) / (len(self.trajectories) * self.horizon)


def simulate(network: KillWebNetwork, initial_assignments: tuple[ChainAssignment, ...],
             waves: tuple[DisturbanceWave, ...], policy: ReconfigurationPolicy,
             *, horizon: float, delays: ReconfigDelayConfig | None = None) -> SimulationResult:
    if not isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be positive")
    if any(w.time > horizon for w in waves) or any(a.time >= b.time for a, b in zip(waves, waves[1:])):
        raise ValueError("waves must be ordered within horizon")
    if not validate_assignments(network, initial_assignments).is_legal:
        raise ValueError("initial assignments are illegal")
    delays = delays or ReconfigDelayConfig()
    original = {a.target_id: a for a in initial_assignments}
    active = dict(original)
    state = network
    histories: dict[str, list[tuple[float, int]]] = {
        t.target_id: [(0.0, int(t.target_id in active))] for t in network.targets}
    queue: list[tuple[float, int, int, str, object]] = []
    event_serial = 0
    epoch = 0
    reservations: dict[str, list[str]] = {}
    snapshots: list[CapacitySnapshot] = []
    rebinds: list[ActivatedRebindEvent] = []
    planning_ms: list[float] = []
    preempted = 0

    def record(time: float) -> None:
        snapshots.append(CapacitySnapshot(time, state, tuple(active.values()),
                                          tuple(rid for tid, ids in reservations.items()
                                                if reservation_ready.get(tid, 0.0) <= time
                                                for rid in ids)))

    def set_active(tid: str, chain: ChainAssignment | None, time: float) -> None:
        if chain is None:
            active.pop(tid, None)
        else:
            active[tid] = chain
        value = int(chain is not None)
        history = histories[tid]
        if history[-1][1] != value:
            history.append((time, value))

    def schedule(time: float, kind: str, payload: object) -> None:
        nonlocal event_serial
        event_serial += 1
        heappush(queue, (time, event_serial, epoch, kind, payload))

    def handle_decision(time: float, planned: tuple[ChainAssignment, ...]) -> None:
        nonlocal free, decision_time
        decision_time = time
        planned_map = {a.target_id: a for a in planned}
        if not validate_assignments(state, planned).is_legal:
            raise ValueError("policy produced illegal configuration")
        stayed = {tid: chain for tid, chain in active.items()
                  if planned_map.get(tid) == chain}
        moving = [(tid, chain, planned_map[tid]) for tid, chain in active.items()
                  if tid in planned_map and planned_map[tid] != chain]
        dropping = [tid for tid in active if tid not in planned_map]
        repaired = [(tid, chain) for tid, chain in planned_map.items() if tid not in active]
        capacities = {r.resource_id: r.capacity for r in state.resources}
        demands = {t.target_id: t.demand for t in state.targets}
        # MBB 首先占用新链独有的空闲缓冲通道。
        occupied: dict[str, int] = {}
        for tid, chain in active.items():
            for rid in chain.resources:
                occupied[rid] = occupied.get(rid, 0) + demands[tid]
        mbb: list[tuple[str, ChainAssignment, ChainAssignment, float]] = []
        bbm: list[tuple[str, ChainAssignment, ChainAssignment]] = []
        for tid, old, new in sorted(moving, key=lambda row: row[0]):
            extra = tuple(rid for rid in new.resources if rid not in old.resources)
            if (policy.handover_mode == "MBB" and all(
                    occupied.get(rid, 0) + demands[tid] <= capacities[rid] for rid in extra)):
                for rid in extra:
                    occupied[rid] = occupied.get(rid, 0) + demands[tid]
                release = time + delays.chain_setup(state, new, old)
                mbb.append((tid, old, new, release))
                reservations[tid] = list(extra) * demands[tid]
                schedule(release, "switch", (tid, old, new))
            else:
                bbm.append((tid, old, new))
        for tid in dropping:
            set_active(tid, None, time)
        for tid, old, _ in bbm:
            set_active(tid, None, time)
        # 对每种资源建立最早可用通道池，未来 MBB 释放的旧通道带时间戳。
        occupied = {}
        for tid, chain in active.items():
            for rid in chain.resources:
                occupied[rid] = occupied.get(rid, 0) + demands[tid]
        for ids in reservations.values():
            for rid in ids:
                occupied[rid] = occupied.get(rid, 0) + 1
        free = {
            rid: [time] * max(0, cap - occupied.get(rid, 0))
            for rid, cap in capacities.items()}
        for tid, old, new, release in mbb:
            for rid in old.resources:
                if rid not in new.resources:
                    free[rid].extend([release] * demands[tid])
        for rid in free:
            free[rid].sort()
        for tid, old, new in bbm:
            schedule_new(tid, new, old, "BBM")
        for tid, new in repaired:
            schedule_new(tid, new, original.get(tid), "BBM")

        record(time)

    # 由 handle_decision 在建好 free 池后调用；用局部闭包延迟绑定。
    free: dict[str, list[float]] = {}

    def schedule_new(tid: str, new: ChainAssignment,
                     old: ChainAssignment | None, mode: str) -> None:
        demand = next(t.demand for t in state.targets if t.target_id == tid)
        if any(len(free[rid]) < demand for rid in new.resources):
            return
        taken = [free[rid].pop(0) for rid in new.resources for _ in range(demand)]
        ready = max(taken, default=0.0)
        activation = ready + delays.chain_setup(state, new, old)
        schedule(activation, "activate", (tid, old, new, mode))
        # 从 ready 到 activation 预留通道，若 ready 在未来，则届时才计物理占用。
        reservations[tid] = list(new.resources) * demand
        reservation_ready[tid] = ready
        if ready > decision_time:
            schedule(ready, "reserve", tid)

    reservation_ready: dict[str, float] = {}
    decision_time = 0.0

    def process(until: float) -> None:
        while queue and queue[0][0] <= until:
            time, _, generation, kind, payload = heappop(queue)
            if generation != epoch:
                continue
            if kind == "decision":
                handle_decision(time, payload)
            elif kind == "reserve":
                record(time)
            elif kind == "switch":
                tid, old, new = payload
                reservations.pop(tid, None)
                reservation_ready.pop(tid, None)
                set_active(tid, new, time)
                rebinds.append(ActivatedRebindEvent(
                    time, tid, old, new, new.change_details(old, state), "MBB"))
                record(time)
            elif kind == "activate":
                tid, old, new, mode = payload
                reservations.pop(tid, None)
                reservation_ready.pop(tid, None)
                set_active(tid, new, time)
                rebinds.append(ActivatedRebindEvent(
                    time, tid, old, new, new.change_details(old, state), mode))
                record(time)

    record(0.0)
    for wave in waves:
        process(wave.time)
        preempted += sum(generation == epoch and time > wave.time
                         for time, _, generation, _, _ in queue)
        epoch += 1
        queue.clear()
        reservations.clear()
        reservation_ready.clear()
        state = state.apply_disturbance(wave.disturbance)
        topology = build_topology(state)
        for tid, chain in tuple(active.items()):
            if not topology.closed(tid, *chain.resources):
                set_active(tid, None, wave.time)
        record(wave.time)
        started = perf_counter()
        planned = tuple(policy.plan(state, tuple(active.values()),
                                    tuple(original.values()), topology))
        planning_ms.append((perf_counter() - started) * 1000)
        if not validate_assignments(state, planned, topology).is_legal:
            raise ValueError("policy planned illegal assignments")
        schedule(wave.time + delays.decision_delay, "decision", planned)
    process(horizon)
    trajectories = {}
    for tid, history in histories.items():
        intervals = tuple(ServiceInterval(time, history[index + 1][0]
                                          if index + 1 < len(history) else horizon, value)
                          for index, (time, value) in enumerate(history)
                          if time < horizon and (index + 1 == len(history)
                                                 or history[index + 1][0] > time))
        trajectories[tid] = intervals
    result = SimulationResult(horizon, policy.name, MappingProxyType(trajectories), tuple(rebinds),
                              tuple(snapshots), tuple(planning_ms), preempted,
                              tuple(active.values()), state)
    verify_trajectory_capacity_legality(result)
    return result


def verify_trajectory_capacity_legality(result: SimulationResult) -> bool:
    topologies = {}
    for snapshot in result.capacity_snapshots:
        key = id(snapshot.network)
        if key not in topologies:
            topologies[key] = build_topology(snapshot.network)
        validation = validate_assignments(snapshot.network, snapshot.assignments,
                                          topologies[key])
        if not validation.is_legal:
            raise AssertionError(f"illegal active configuration at {snapshot.time}")
        capacities = {r.resource_id: r.capacity for r in snapshot.network.resources}
        usage = dict(validation.resource_usage)
        for rid in snapshot.reserved_resources:
            usage[rid] = usage.get(rid, 0) + 1
        if any(count > capacities[rid] for rid, count in usage.items()):
            raise AssertionError(f"capacity exceeded at {snapshot.time}")
    return True
