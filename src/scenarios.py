"""可手算的瓶颈腾挪边界案例。"""

from __future__ import annotations

from dataclasses import dataclass

from .models import (ChainAssignment, DirectedLink, Disturbance,
                     FunctionalResource, KillWebNetwork, PlatformNode, Target)


@dataclass(frozen=True)
class Scenario:
    network: KillWebNetwork
    initial_assignments: tuple[ChainAssignment, ...]
    disturbance: Disturbance


def bottleneck_relocation_scenario() -> Scenario:
    """失效目标仅能借 D1；正常目标必须由 D1 迁至 D2。"""
    nodes = tuple(PlatformNode(name, position, comm_radius_km=200) for name, position in (
        ("SK", (0, 0)), ("SJ", (100, 0)), ("D0", (30, 0)),
        ("D1", (50, 0)), ("D2", (70, 0)),
        ("IK", (0, 1)), ("IJ", (100, 1))))
    resources = (
        FunctionalResource("S_K", "SK", "S", effective_range_km=2),
        FunctionalResource("S_J", "SJ", "S", effective_range_km=2),
        FunctionalResource("D_0", "D0", "D"),
        FunctionalResource("D_1", "D1", "D"),
        FunctionalResource("D_2", "D2", "D"),
        FunctionalResource("I_K", "IK", "I", effective_range_km=2),
        FunctionalResource("I_J", "IJ", "I", effective_range_km=2),
    )
    links = tuple(DirectedLink(source, target) for source, target in (
        ("SK", "D0"), ("SK", "D1"), ("SJ", "D1"), ("SJ", "D2"),
        ("D0", "IK"), ("D1", "IK"), ("D1", "IJ"), ("D2", "IJ")))
    targets = (Target("K", (0, 0)), Target("J", (100, 0)))
    network = KillWebNetwork(nodes, resources, links, targets)
    initial = (ChainAssignment("K", "S_K", "D_0", "I_K"),
               ChainAssignment("J", "S_J", "D_1", "I_J"))
    return Scenario(network, initial, Disturbance(failed_resources=("D_0",)))
