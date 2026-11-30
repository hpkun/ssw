"""固定的 8 节点、12 资源、2 任务可复现案例。"""

from dataclasses import dataclass

from .models import Assignment, Link, Network, Node, Resource, Task


@dataclass(frozen=True)
class Scenario:
    network: Network
    initial_assignments: tuple[Assignment, ...]
    failed_resource_id: str
    disturbance_time: float = 0.0
    horizon: float = 10.0
    decision_delay: float = 1.0
    transition_delay: float = 1.0


def small_scenario() -> Scenario:
    """R_S1 失效后 T1 可转用 N7 上的 R_S3；T2 保持原配置。"""
    nodes = tuple(Node(f"N{i}") for i in range(1, 9))
    resources = (
        Resource("R_S1", "N1", "S"), Resource("R_D1", "N2", "D"),
        Resource("R_A1", "N3", "A"), Resource("R_S2", "N4", "S"),
        Resource("R_D2", "N5", "D"), Resource("R_A2", "N6", "A"),
        Resource("R_S3", "N7", "S"), Resource("R_D3", "N7", "D"),
        Resource("R_A3", "N7", "A"), Resource("R_S4", "N8", "S"),
        Resource("R_D4", "N8", "D"), Resource("R_A4", "N8", "A"),
    )
    links = (
        Link("N1", "N2"), Link("N2", "N3"),
        Link("N4", "N5"), Link("N5", "N6"),
        Link("N7", "N2"),
    )
    tasks = (Task("T1"), Task("T2"))
    assignments = (
        Assignment("T1", "R_S1", "R_D1", "R_A1"),
        Assignment("T2", "R_S2", "R_D2", "R_A2"),
    )
    return Scenario(Network(nodes, resources, links, tasks), assignments, "R_S1")
