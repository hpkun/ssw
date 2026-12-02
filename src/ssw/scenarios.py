"""第一阶段双任务案例和第二阶段多扰动三任务案例。"""

from dataclasses import dataclass

from .models import Assignment, Disturbance, Link, Network, Node, Resource, Task


@dataclass(frozen=True)
class Scenario:
    network: Network
    initial_assignments: tuple[Assignment, ...]
    failed_resource_id: str | None = None
    disturbance_time: float = 0.0
    horizon: float = 10.0
    decision_delay: float = 1.0
    transition_delay: float = 1.0
    disturbance: Disturbance | None = None
    max_reconfig_time: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_assignments", tuple(self.initial_assignments))
        if self.disturbance is None:
            if self.failed_resource_id is None:
                raise ValueError("scenario requires a disturbance")
            object.__setattr__(self, "disturbance",
                               Disturbance(failed_resources=(self.failed_resource_id,)))
        elif not isinstance(self.disturbance, Disturbance):
            raise TypeError("disturbance must be a Disturbance")
        elif (self.failed_resource_id is not None
              and self.disturbance != Disturbance(failed_resources=(self.failed_resource_id,))):
            raise ValueError("failed_resource_id and disturbance disagree")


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
    return Scenario(Network(nodes, resources, links, tasks), assignments, "R_S1",
                    name="S0_单资源R_S1失效")


def multi_disturbance_scenarios() -> tuple[Scenario, ...]:
    """同一三任务网络上的资源、节点、连接及部分恢复独立场景。"""
    nodes = tuple(Node(f"N{i}") for i in range(1, 10))
    resources = (
        Resource("S1", "N1", "S", 2), Resource("D1", "N2", "D", 2),
        Resource("D4", "N2", "D", 2), Resource("A1", "N3", "A", 2),
        Resource("S2", "N4", "S"), Resource("D2", "N5", "D", 2),
        Resource("A2", "N6", "A"), Resource("S3", "N7", "S"),
        Resource("D3", "N8", "D"), Resource("A3", "N9", "A"),
    )
    links = (
        Link("N1", "N2"), Link("N2", "N3"),
        Link("N4", "N5"), Link("N5", "N6"),
        Link("N7", "N8"), Link("N8", "N9"),
        Link("N1", "N5"), Link("N5", "N3"),
        Link("N4", "N2"), Link("N2", "N6"),
    )
    network = Network(nodes, resources, links,
                      (Task("T1", demand=2), Task("T2"), Task("T3")))
    initial = (
        Assignment("T1", "S1", "D1", "A1"),
        Assignment("T2", "S2", "D2", "A2"),
        Assignment("T3", "S3", "D3", "A3"),
    )
    return (
        Scenario(network, initial, disturbance=Disturbance(failed_resources=("D1",)),
                 name="S1_资源D1失效"),
        Scenario(network, initial, disturbance=Disturbance(failed_nodes=("N2",)),
                 name="S2_节点N2失效"),
        Scenario(network, initial, disturbance=Disturbance(failed_links=(("N1", "N2"),)),
                 name="S3_链路N1_N2失效"),
        Scenario(network, initial,
                 disturbance=Disturbance(failed_resources=("D1", "D4", "S2")),
                 name="S4_多资源失效_部分恢复"),
    )
