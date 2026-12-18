"""冻结、局部和深度至多 2 的协调重构参考策略。"""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from typing import Literal

from .models import ChainAssignment, KillWebNetwork
from .topology import SDITTopology, build_topology
from .validation import validate_assignments


def _distance(a, b) -> float:
    return dist(a, b) if a is not None and b is not None else 0.0


def _candidates(network: KillWebNetwork, topology: SDITTopology, target_id: str,
                old: ChainAssignment | None, kind: str,
                limit: int = 6000, used: dict[str, int] | None = None) -> list[ChainAssignment]:
    resources = {r.resource_id: r for r in network.resources}
    nodes = {n.node_id: n for n in network.nodes}
    target = next(t for t in network.targets if t.target_id == target_id)

    def has_capacity(rid: str) -> bool:
        return used is None or used.get(rid, 0) + target.demand <= resources[rid].capacity

    def position(rid: str):
        return nodes[resources[rid].host_id].position

    def ordered(ids: tuple[str, ...], old_id: str | None,
                anchor) -> list[str]:
        return sorted(ids, key=lambda rid: (
            0 if kind == "change" and rid == old_id else 1,
            _distance(position(rid), anchor), rid))

    ordered_i = ordered(topology.i_for_target[target_id], old.i_id if old else None,
                        target.position)
    result = []
    for s in ordered(topology.s_for_target[target_id], old.s_id if old else None,
                     target.position):
        if not has_capacity(s):
            continue
        for d in ordered(topology.d_for_s[s], old.d_id if old else None, position(s)):
            if not has_capacity(d):
                continue
            reachable_i = set(topology.i_for_d[d])
            for i in ordered_i:
                if i in reachable_i and has_capacity(i):
                    result.append(ChainAssignment(target_id, s, d, i))
                    if len(result) >= limit:
                        break
            if len(result) >= limit:
                break
        if len(result) >= limit:
            break
    def key(chain: ChainAssignment) -> tuple:
        hosts = [nodes[resources[rid].host_id] for rid in chain.resources]
        length = (_distance(target.position, hosts[0].position)
                  + _distance(hosts[0].position, hosts[1].position)
                  + _distance(hosts[1].position, hosts[2].position)
                  + _distance(hosts[2].position, target.position))
        if kind == "nearest":
            return (length, chain.resources)
        changed = chain.changed_slots(old)
        intra = sum(resources[a].host_id == resources[b].host_id
                    for a, b in zip(chain.resources, old.resources) if a != b) if old else 0
        return (changed, -intra, length, chain.resources)

    result.sort(key=key)
    return result


def _fits(network: KillWebNetwork, current: dict[str, ChainAssignment],
          target_id: str, candidate: ChainAssignment) -> bool:
    capacities = {r.resource_id: r.capacity for r in network.resources}
    demands = {t.target_id: t.demand for t in network.targets}
    used = {rid: 0 for rid in candidate.resources}
    for tid, chain in current.items():
        if tid == target_id:
            continue
        for rid in chain.resources:
            if rid in used:
                used[rid] += demands[tid]
    return all(used[rid] + demands[target_id] <= capacities[rid]
               for rid in candidate.resources)


@dataclass(frozen=True)
class ReconfigurationPolicy:
    name: str
    handover_mode: Literal["BBM", "MBB"] = "BBM"
    max_rebinds: int | None = None

    def plan(self, network: KillWebNetwork,
             current: tuple[ChainAssignment, ...],
             original: tuple[ChainAssignment, ...] | None = None,
             topology: SDITTopology | None = None) -> tuple[ChainAssignment, ...]:
        raise NotImplementedError


class FrozenBaseline(ReconfigurationPolicy):
    def __init__(self) -> None:
        super().__init__("FrozenBaseline", "BBM")

    def plan(self, network, current, original=None, topology=None):
        return tuple(current)


class _Local(ReconfigurationPolicy):
    _kind = "change"

    def plan(self, network, current, original=None, topology=None):
        topology = topology or build_topology(network)
        original_map = {a.target_id: a for a in (original or current)}
        current_map = {a.target_id: a for a in current}
        capacities = {r.resource_id: r.capacity for r in network.resources}
        demands = {t.target_id: t.demand for t in network.targets}
        used: dict[str, int] = {}
        for tid, assignment in current_map.items():
            for rid in assignment.resources:
                used[rid] = used.get(rid, 0) + demands[tid]
        changed = sum(a.changed_slots(original_map.get(a.target_id)) for a in current)
        for target in network.targets:
            if target.target_id in current_map:
                continue
            for chain in _candidates(network, topology, target.target_id,
                                     original_map.get(target.target_id), self._kind,
                                     used=used):
                cost = chain.changed_slots(original_map.get(target.target_id))
                if self.max_rebinds is not None and changed + cost > self.max_rebinds:
                    continue
                if all(used.get(rid, 0) + target.demand <= capacities[rid]
                       for rid in chain.resources):
                    current_map[target.target_id] = chain
                    for rid in chain.resources:
                        used[rid] = used.get(rid, 0) + target.demand
                    changed += cost
                    break
        return tuple(current_map.values())


class LocalNearestPolicy(_Local):
    _kind = "nearest"

    def __init__(self) -> None:
        super().__init__("LocalNearestPolicy", "BBM")


class LocalMinChangePolicy(_Local):
    def __init__(self, max_rebinds: int | None = None) -> None:
        if max_rebinds is not None and max_rebinds < 0:
            raise ValueError("max_rebinds must be nonnegative")
        super().__init__("LocalMinChangePolicy", "BBM", max_rebinds)


class _Coordinated(ReconfigurationPolicy):
    def plan(self, network, current, original=None, topology=None):
        topology = topology or build_topology(network)
        original_map = {a.target_id: a for a in (original or current)}
        current_map = {a.target_id: a for a in current}
        local = LocalMinChangePolicy(self.max_rebinds)
        current_map = {a.target_id: a for a in local.plan(
            network, current, original, topology)}
        cap = {r.resource_id: r.capacity for r in network.resources}
        demands = {t.target_id: t.demand for t in network.targets}

        def usage(assignments: dict[str, ChainAssignment]) -> dict[str, int]:
            result: dict[str, int] = {}
            for tid, chain in assignments.items():
                for rid in chain.resources:
                    result[rid] = result.get(rid, 0) + demands[tid]
            return result

        def cost(assignments: dict[str, ChainAssignment]) -> int:
            return sum(chain.changed_slots(original_map.get(tid))
                       for tid, chain in assignments.items())

        def augment(tid: str, assignments: dict[str, ChainAssignment],
                    depth: int, visited: frozenset[str],
                    forbidden: ChainAssignment | None = None
                    ) -> dict[str, ChainAssignment] | None:
            old = original_map.get(tid)
            for candidate in _candidates(network, topology, tid, old, "change", 3000):
                if candidate == forbidden:
                    continue
                test = dict(assignments)
                test[tid] = candidate
                if self.max_rebinds is not None and cost(test) > self.max_rebinds:
                    continue
                if _fits(network, assignments, tid, candidate):
                    return test
                if depth == 0:
                    continue
                counts = usage(test)
                blocked = {rid for rid in candidate.resources if counts.get(rid, 0) > cap[rid]}
                blockers = sorted((other for other, chain in assignments.items()
                                   if other not in visited and other != tid
                                   and any(rid in blocked for rid in chain.resources)),
                                  key=lambda other: other)
                for other in blockers[:8]:
                    without = dict(assignments)
                    without.pop(other)
                    relocated = augment(other, without, depth - 1,
                                        visited | {tid, other}, assignments[other])
                    if relocated is None:
                        continue
                    relocated[tid] = candidate
                    if (self.max_rebinds is None or cost(relocated) <= self.max_rebinds
                            ) and validate_assignments(network, tuple(relocated.values())).is_legal:
                        return relocated
            return None

        for target in network.targets:
            if target.target_id in current_map:
                continue
            found = augment(target.target_id, current_map, 2, frozenset())
            if found is not None:
                current_map = found
        if not validate_assignments(network, tuple(current_map.values())).is_legal:
            raise AssertionError("coordinated policy produced illegal assignments")
        return tuple(current_map.values())


class CoordinatedBBMPolicy(_Coordinated):
    def __init__(self, max_rebinds: int | None = None) -> None:
        super().__init__("CoordinatedBBMPolicy", "BBM", max_rebinds)


class CoordinatedMBBPolicy(_Coordinated):
    def __init__(self, max_rebinds: int | None = None) -> None:
        super().__init__("CoordinatedMBBPolicy", "MBB", max_rebinds)
