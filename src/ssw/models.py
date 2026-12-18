"""S-D-I-T 杀伤网的不可变实体与外部扰动。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

ResourceType = Literal["S", "D", "I"]


def _id(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("identifier must be a nonempty string")


def _number(value: float, *, positive: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < 0 or positive and value == 0):
        raise ValueError("number must be finite and nonnegative")


def _position(value: tuple[float, float] | None) -> None:
    if value is not None and (
            not isinstance(value, tuple) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not isfinite(v) for v in value)):
        raise ValueError("position must contain two finite coordinates")


@dataclass(frozen=True)
class PlatformNode:
    node_id: str
    position: tuple[float, float] | None = None
    role: str = "GENERIC"
    group_id: int = 0
    comm_radius_km: float | None = None
    alive: bool = True

    def __post_init__(self) -> None:
        _id(self.node_id)
        _id(self.role)
        _position(self.position)
        if type(self.group_id) is not int or self.group_id < 0:
            raise ValueError("invalid group_id")
        if self.comm_radius_km is not None:
            _number(self.comm_radius_km)
        if type(self.alive) is not bool:
            raise ValueError("alive must be bool")


@dataclass(frozen=True)
class FunctionalResource:
    resource_id: str
    host_id: str
    resource_type: ResourceType
    capacity: int = 1
    effective_range_km: float | None = None
    available: bool = True

    def __post_init__(self) -> None:
        _id(self.resource_id)
        _id(self.host_id)
        if self.resource_type not in ("S", "D", "I"):
            raise ValueError("resource_type must be S, D or I")
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if self.effective_range_km is not None:
            _number(self.effective_range_km)
        if type(self.available) is not bool:
            raise ValueError("available must be bool")


@dataclass(frozen=True)
class DirectedLink:
    source: str
    target: str
    enabled: bool = True

    def __post_init__(self) -> None:
        _id(self.source)
        _id(self.target)
        if self.source == self.target or type(self.enabled) is not bool:
            raise ValueError("invalid directed link")


@dataclass(frozen=True)
class Target:
    target_id: str
    position: tuple[float, float] | None = None
    weight: float = 1.0
    demand: int = 1
    mission_type: str = "STANDARD"

    def __post_init__(self) -> None:
        _id(self.target_id)
        _id(self.mission_type)
        _position(self.position)
        _number(self.weight, positive=True)
        if type(self.demand) is not int or self.demand < 1:
            raise ValueError("demand must be a positive integer")


@dataclass(frozen=True)
class SlotChange:
    slot: ResourceType
    old_resource_id: str | None
    new_resource_id: str
    old_host_id: str | None
    new_host_id: str
    intra_host: bool


@dataclass(frozen=True)
class ChainAssignment:
    target_id: str
    s_id: str
    d_id: str
    i_id: str

    def __post_init__(self) -> None:
        for value in (self.target_id, self.s_id, self.d_id, self.i_id):
            _id(value)

    @property
    def resources(self) -> tuple[str, str, str]:
        return self.s_id, self.d_id, self.i_id

    def host_set(self, network: KillWebNetwork) -> frozenset[str]:
        resources = {r.resource_id: r for r in network.resources}
        return frozenset(resources[rid].host_id for rid in self.resources)

    def changed_slots(self, old: ChainAssignment | None) -> int:
        return 3 if old is None else sum(a != b for a, b in zip(self.resources, old.resources))

    def change_details(self, old: ChainAssignment | None,
                       network: KillWebNetwork) -> tuple[SlotChange, ...]:
        resources = {r.resource_id: r for r in network.resources}
        old_ids = old.resources if old is not None else (None, None, None)
        changes = []
        for slot, before, after in zip(("S", "D", "I"), old_ids, self.resources):
            if before == after:
                continue
            old_host = resources[before].host_id if before is not None else None
            new_host = resources[after].host_id
            changes.append(SlotChange(slot, before, after, old_host, new_host,
                                      old_host == new_host if old_host is not None else False))
        return tuple(changes)

    def change_counts(self, old: ChainAssignment | None,
                      network: KillWebNetwork) -> tuple[int, int, int]:
        changes = self.change_details(old, network)
        intra = sum(change.intra_host for change in changes)
        return len(changes), intra, len(changes) - intra


@dataclass(frozen=True)
class Disturbance:
    failed_nodes: tuple[str, ...] = ()
    failed_resources: tuple[str, ...] = ()
    failed_links: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("failed_nodes", "failed_resources", "failed_links"):
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))


@dataclass(frozen=True)
class DisturbanceWave:
    time: float
    disturbance: Disturbance

    def __post_init__(self) -> None:
        _number(self.time)


@dataclass(frozen=True)
class KillWebNetwork:
    nodes: tuple[PlatformNode, ...]
    resources: tuple[FunctionalResource, ...]
    links: tuple[DirectedLink, ...]
    targets: tuple[Target, ...]

    def __post_init__(self) -> None:
        for name in ("nodes", "resources", "links", "targets"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for values, key in ((self.nodes, lambda x: x.node_id),
                            (self.resources, lambda x: x.resource_id),
                            (self.links, lambda x: (x.source, x.target)),
                            (self.targets, lambda x: x.target_id)):
            ids = [key(value) for value in values]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate network identity")
        hosts = {node.node_id for node in self.nodes}
        if any(r.host_id not in hosts for r in self.resources):
            raise ValueError("unknown resource host")
        if any(link.source not in hosts or link.target not in hosts for link in self.links):
            raise ValueError("unknown link endpoint")

    def apply_disturbance(self, disturbance: Disturbance) -> KillWebNetwork:
        if (set(disturbance.failed_nodes) - {n.node_id for n in self.nodes}
                or set(disturbance.failed_resources) - {r.resource_id for r in self.resources}
                or set(disturbance.failed_links) - {(l.source, l.target) for l in self.links}):
            raise ValueError("disturbance references unknown entity")
        return KillWebNetwork(
            tuple(replace(n, alive=False) if n.node_id in disturbance.failed_nodes else n
                  for n in self.nodes),
            tuple(replace(r, available=False) if r.resource_id in disturbance.failed_resources
                  else r for r in self.resources),
            tuple(replace(link, enabled=False)
                  if (link.source, link.target) in disturbance.failed_links else link
                  for link in self.links),
            self.targets,
        )
