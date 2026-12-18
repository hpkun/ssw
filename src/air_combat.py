"""可复现的空战编组、同预算架构和扰动。"""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from random import Random
from typing import Iterable

from .models import (ChainAssignment, DirectedLink, Disturbance, DisturbanceWave,
                     FunctionalResource, KillWebNetwork, PlatformNode, Target)
from .validation import validate_assignments

ARCH_VARIANTS = ("Arch_0_Concentrated", "Arch_1_Dispersed",
                 "Arch_2_CrossLinked", "Arch_3_JointOptimized")


@dataclass(frozen=True)
class AirCombatBundle:
    name: str
    network: KillWebNetwork
    initial_assignments: tuple[ChainAssignment, ...]


_ROLES = ("AEW_C2",) + ("MANNED_MULTI",) * 3 + ("UAV_SENSOR",) * 2 + ("UAV_EDGE_C2",) * 2 + ("UAV_STRIKE",) * 2
_X = {"AEW_C2": (15, 45), "MANNED_MULTI": (85, 120),
      "UAV_SENSOR": (145, 182), "UAV_EDGE_C2": (130, 160),
      "UAV_STRIKE": (145, 182)}
_COMM = {"AEW_C2": 185.0, "MANNED_MULTI": 115.0,
         "UAV_SENSOR": 85.0, "UAV_EDGE_C2": 85.0, "UAV_STRIKE": 80.0}
_HOST_S = (0, 0, 1, 2, 3, 4, 4, 4, 5, 5)
_HOST_D = (0, 0, 1, 2, 3, 6, 6, 6, 7, 7)
_HOST_I = (1, 2, 3, 8, 8, 8, 8, 9, 9, 9)


def _capacities(kind: str, dispersed: bool) -> tuple[int, ...]:
    result = [1] * 10
    indices = ({"S": (0, 3, 6, 8), "D": (0, 3, 5, 7, 9),
                "I": (0, 2, 4, 8)} if dispersed else
               {"S": (0, 2), "D": (0, 2), "I": (0, 3)})[kind]
    for index in indices:
        result[index] = 2 if dispersed else (4 if kind == "D" and index == 0 else 3)
    return tuple(result)


def _nodes_and_targets(num_nodes: int, targets_per_group: int, seed: int
                       ) -> tuple[tuple[PlatformNode, ...], tuple[Target, ...]]:
    rng = Random(seed)
    groups = num_nodes // 10
    step = min(6.0, 160.0 / max(1, groups - 1))
    start = 100.0 - step * (groups - 1) / 2
    nodes: list[PlatformNode] = []
    targets: list[Target] = []
    for g in range(groups):
        y = start + g * step
        for j, role in enumerate(_ROLES):
            lo, hi = _X[role]
            nodes.append(PlatformNode(f"N{g:03d}_{j}",
                                      (rng.uniform(lo, hi), min(199.0, max(1.0, y + rng.uniform(-2, 2)))),
                                      role, g, _COMM[role]))
        for j in range(targets_per_group):
            targets.append(Target(f"T{g:03d}_{j}",
                                  (rng.uniform(172, 196), min(199.0, max(1.0, y + rng.uniform(-3, 3))))))
    return tuple(nodes), tuple(targets)


def _resources(nodes: tuple[PlatformNode, ...], dispersed: bool
               ) -> tuple[FunctionalResource, ...]:
    result = []
    for g in range(len(nodes) // 10):
        for kind, hosts in (("S", _HOST_S), ("D", _HOST_D), ("I", _HOST_I)):
            for j, (host, cap) in enumerate(zip(hosts, _capacities(kind, dispersed))):
                role = _ROLES[host]
                radius = (190 if role == "AEW_C2" else 125 if role == "MANNED_MULTI" else 65
                          if kind == "S" else 120 if role == "MANNED_MULTI" else 65
                          if kind == "I" else None)
                if kind == "D":
                    radius = None
                result.append(FunctionalResource(f"R{g:03d}{kind}{j:02d}",
                                                 f"N{g:03d}_{host}", kind, cap, radius))
    return tuple(result)


def _initial(groups: int, targets_per_group: int) -> tuple[ChainAssignment, ...]:
    result = []
    for g in range(groups):
        for j in range(targets_per_group):
            if j < 3:
                s = d = j + 2  # 三架有人机上的 S/D
                i = j
            else:
                p = j - 3
                s = 5 + p
                d = 5 + p
                i = 3 + p
            result.append(ChainAssignment(f"T{g:03d}_{j}", f"R{g:03d}S{s:02d}",
                                          f"R{g:03d}D{d:02d}", f"R{g:03d}I{i:02d}"))
    return tuple(result)


def _links(nodes: tuple[PlatformNode, ...], initial: tuple[ChainAssignment, ...],
           resources: tuple[FunctionalResource, ...], edges_per_node: int,
           crosslinked: bool) -> tuple[DirectedLink, ...]:
    by_id = {n.node_id: n for n in nodes}
    hosts = {r.resource_id: r.host_id for r in resources}
    mandatory: dict[str, set[str]] = {n.node_id: set() for n in nodes}
    for chain in initial:
        for left, right in ((chain.s_id, chain.d_id), (chain.d_id, chain.i_id)):
            if hosts[left] != hosts[right]:
                mandatory[hosts[left]].add(hosts[right])
    links = []
    for node in nodes:
        assert node.position is not None and node.comm_radius_km is not None
        possible = [other for other in nodes if other.node_id != node.node_id
                    and dist(node.position, other.position) <= node.comm_radius_km]
        same = sorted((n for n in possible if n.group_id == node.group_id),
                      key=lambda n: (dist(node.position, n.position), n.node_id))
        cross = sorted((n for n in possible if n.group_id != node.group_id),
                       key=lambda n: (abs(n.group_id - node.group_id),
                                      0 if (node.role in ("AEW_C2", "UAV_SENSOR")
                                            and n.role in ("MANNED_MULTI", "UAV_EDGE_C2"))
                                      or (node.role in ("MANNED_MULTI", "UAV_EDGE_C2")
                                          and n.role in ("MANNED_MULTI", "UAV_STRIKE")) else 1,
                                      dist(node.position, n.position), n.node_id))
        chosen = sorted(mandatory[node.node_id])
        if len(chosen) > edges_per_node:
            raise ValueError("out-degree budget cannot preserve initial chains")
        for candidate in same:
            if len(chosen) >= (min(edges_per_node, 3) if crosslinked else max(0, edges_per_node - 1)):
                break
            if candidate.node_id not in chosen:
                chosen.append(candidate.node_id)
        cross_limit = max(0, edges_per_node - len(chosen)) if crosslinked else min(1, edges_per_node - len(chosen))
        for candidate in cross:
            if cross_limit == 0:
                break
            if candidate.node_id not in chosen:
                chosen.append(candidate.node_id)
                cross_limit -= 1
        for candidate in same + cross:
            if len(chosen) == edges_per_node:
                break
            if candidate.node_id not in chosen:
                chosen.append(candidate.node_id)
        if len(chosen) != edges_per_node or any(
                dist(node.position, by_id[target].position) > node.comm_radius_km for target in chosen):
            raise ValueError("physical radius or out-degree budget infeasible")
        links.extend(DirectedLink(node.node_id, target) for target in chosen)
    return tuple(links)


def generate_air_combat_architectures(num_nodes: int = 100, *, seed: int = 42,
                                      targets_per_group: int = 8,
                                      edges_per_node: int = 6
                                      ) -> tuple[AirCombatBundle, ...]:
    if type(num_nodes) is not int or num_nodes < 20 or num_nodes % 10:
        raise ValueError("num_nodes must be divisible by 10 and >=20")
    if not 1 <= targets_per_group <= 8 or not 2 <= edges_per_node <= 9:
        raise ValueError("unsupported target/out-degree budget")
    nodes, targets = _nodes_and_targets(num_nodes, targets_per_group, seed)
    initial = _initial(num_nodes // 10, targets_per_group)
    bundles = []
    for index, name in enumerate(ARCH_VARIANTS):
        resources = _resources(nodes, index in (1, 3))
        links = _links(nodes, initial, resources, edges_per_node, index in (2, 3))
        network = KillWebNetwork(nodes, resources, links, targets)
        if not validate_assignments(network, initial).all_targets_satisfied:
            raise AssertionError(f"invalid generated initial assignment: {name}")
        bundles.append(AirCombatBundle(name, network, initial))
    verify_equal_budget(bundles)
    return tuple(bundles)


def verify_equal_budget(bundles: Iterable[AirCombatBundle]) -> None:
    bundles = tuple(bundles)
    if not bundles:
        raise ValueError("empty architecture set")
    def signature(bundle: AirCombatBundle) -> tuple:
        network = bundle.network
        return (network.nodes, network.targets, len(network.resources),
                tuple(sum(r.capacity for r in network.resources if r.resource_type == kind)
                      for kind in ("S", "D", "I")),
                sum(link.enabled for link in network.links))
    first = signature(bundles[0])
    if any(signature(b) != first for b in bundles[1:]):
        raise ValueError("architecture budgets differ")
    for bundle in bundles:
        n = bundle.network
        nodes = {x.node_id: x for x in n.nodes}
        if not validate_assignments(n, bundle.initial_assignments).all_targets_satisfied:
            raise ValueError("invalid initial configuration")
        if any(a.position is None or b.position is None or a.comm_radius_km is None
               or dist(a.position, b.position) > a.comm_radius_km
               for link in n.links if link.enabled
               for a, b in ((nodes[link.source], nodes[link.target]),)):
            raise ValueError("link exceeds sender radius")


def generate_disturbance(network: KillWebNetwork, kind: str, *, intensity: float = 0.1,
                         seed: int = 42, center: tuple[float, float] = (165.0, 100.0),
                         radius_km: float = 25.0) -> Disturbance:
    if not 0 <= intensity <= 1 or radius_km < 0:
        raise ValueError("invalid disturbance intensity/radius")
    rng = Random(seed)
    alive = [n for n in network.nodes if n.alive]
    if kind == "random_node":
        return Disturbance(failed_nodes=tuple(n.node_id for n in rng.sample(
            alive, min(len(alive), round(len(network.nodes) * intensity)))))
    if kind == "hub_targeted":
        load = {n.node_id: 0 for n in alive}
        for resource in network.resources:
            if resource.host_id in load:
                load[resource.host_id] += resource.capacity
        ordered = sorted(alive, key=lambda n: (n.role != "AEW_C2", -load[n.node_id], n.node_id))
        return Disturbance(failed_nodes=tuple(n.node_id for n in ordered[:round(len(network.nodes) * intensity)]))
    area = {n.node_id for n in alive if n.position is not None and dist(n.position, center) <= radius_km}
    if kind == "area_destruction":
        return Disturbance(failed_nodes=tuple(area))
    if kind == "area_jamming":
        return Disturbance(failed_links=tuple((l.source, l.target) for l in network.links
                                             if l.enabled and (l.source in area or l.target in area)))
    raise ValueError("unknown disturbance kind")


def generate_multi_wave_disturbances(network: KillWebNetwork, times: Iterable[float],
                                     kinds: Iterable[str], *, horizon: float,
                                     settle_window: float, intensity: float = 0.05,
                                     seed: int = 42) -> tuple[DisturbanceWave, ...]:
    times, kinds = tuple(times), tuple(kinds)
    if len(times) != len(kinds) or not times or any(t < 0 for t in times) or any(
            b <= a for a, b in zip(times, times[1:])) or horizon - times[-1] < settle_window:
        raise ValueError("invalid wave schedule or settling window")
    snapshot = network
    waves = []
    for index, (time, kind) in enumerate(zip(times, kinds)):
        disturbance = generate_disturbance(snapshot, kind, intensity=intensity,
                                           seed=seed + index, center=(165.0, 70.0 + 30.0 * index))
        waves.append(DisturbanceWave(time, disturbance))
        snapshot = snapshot.apply_disturbance(disturbance)
    return tuple(waves)
