"""可复现的小规模扰动场景及阶段 3A 受控验证集。"""

from dataclasses import dataclass, replace
from random import Random

from .models import Assignment, Disturbance, DisturbanceWave, Link, Network, Node, Resource, Task
from .simulation import TransitionDelayModel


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
    transition_delay_model: TransitionDelayModel | None = None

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


def stage3_benchmark_scenarios() -> tuple[Scenario, ...]:
    """同一 12 节点、15 资源、4 任务网络上的六类固定扰动。"""
    nodes = tuple(Node(f"N{i}") for i in range(1, 13))
    resources = (
        Resource("S1", "N1", "S", 2), Resource("D1", "N2", "D", 2),
        Resource("A1", "N3", "A", 2), Resource("S2", "N4", "S"),
        Resource("D2", "N5", "D", 2), Resource("A2", "N6", "A"),
        Resource("S3", "N7", "S"), Resource("D3", "N8", "D", 2),
        Resource("A3", "N9", "A"), Resource("S4", "N10", "S"),
        Resource("D4", "N11", "D"), Resource("A4", "N12", "A"),
        Resource("D5", "N2", "D", 2), Resource("S5", "N7", "S"),
        Resource("A5", "N12", "A"),
    )
    links = tuple(Link(source, target) for source, target in (
        ("N1", "N2"), ("N2", "N3"), ("N4", "N5"), ("N5", "N6"),
        ("N7", "N8"), ("N8", "N9"), ("N10", "N11"), ("N11", "N12"),
        ("N1", "N5"), ("N5", "N3"), ("N4", "N2"), ("N2", "N6"),
        ("N7", "N5"), ("N7", "N11"), ("N10", "N8"), ("N8", "N12"),
    ))
    tasks = (Task("T1", demand=2, weight=2.0), Task("T2"), Task("T3"),
             Task("T4", weight=3.0))
    initial = (
        Assignment("T1", "S1", "D1", "A1"),
        Assignment("T2", "S2", "D2", "A2"),
        Assignment("T3", "S3", "D3", "A3"),
        Assignment("T4", "S4", "D4", "A4"),
    )
    network = Network(nodes, resources, links, tasks)
    cases = (
        ("B1_单载荷D1失效", Disturbance(failed_resources=("D1",)), 3.0),
        ("B2_节点N2共因失效", Disturbance(failed_nodes=("N2",)), 3.0),
        ("B3_链路N1_N2断联_联合调整",
         Disturbance(failed_links=(("N1", "N2"),)), 3.0),
        ("B4_双感知失效_权重优先级竞争",
         Disturbance(failed_resources=("S2", "S4")), 3.0),
        ("B5_重构响应超时", Disturbance(failed_resources=("A4",)), 1.5),
        ("B6_复合载荷失效_负载共享",
         Disturbance(failed_resources=("D1", "D4")), 3.0),
    )
    return tuple(Scenario(network, initial, disturbance=disturbance,
                          max_reconfig_time=deadline, name=name)
                 for name, disturbance, deadline in cases)


def controlled_variation_scenarios(
    *, seed: int = 42, extra_backup_capacity: int = 0,
    extra_cross_links: bool = False, count: int = 12,
) -> tuple[Scenario, ...]:
    """固定种子选取单/双扰动；开关只改变备用 D5 容量或跨链边。"""
    if type(seed) is not int or type(extra_backup_capacity) is not int or extra_backup_capacity < 0:
        raise ValueError("seed must be an integer and extra_backup_capacity nonnegative")
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    base = stage3_benchmark_scenarios()[0]
    network = base.network
    resources = tuple(replace(r, capacity=1 + extra_backup_capacity)
                      if r.resource_id == "D5" else r for r in network.resources)
    # 受控基线去掉一条跨链边，开关恢复该边以检验 A4/A5 的响应。
    links = tuple(link for link in network.links
                  if (link.source, link.target) != ("N5", "N3"))
    if extra_cross_links:
        links += (Link("N5", "N3"), Link("N7", "N2"), Link("N2", "N9"))
    network = replace(network, resources=resources, links=links)
    disturbances = (
        Disturbance(failed_resources=("D1",)),
        Disturbance(failed_resources=("S2",)),
        Disturbance(failed_resources=("S4",)),
        Disturbance(failed_resources=("D1", "D4")),
        Disturbance(failed_resources=("S2", "S4")),
        Disturbance(failed_nodes=("N2",)),
        Disturbance(failed_links=(("N1", "N2"),)),
        Disturbance(failed_links=(("N7", "N8"),)),
    )
    rng = Random(seed)
    return tuple(Scenario(network, base.initial_assignments,
                          disturbance=rng.choice(disturbances),
                          max_reconfig_time=3.0, name=f"C{index:02d}_受控扰动")
                 for index in range(1, count + 1))


@dataclass(frozen=True)
class MultiWaveScenario:
    network: Network
    initial_assignments: tuple[Assignment, ...]
    waves: tuple[DisturbanceWave, ...]
    horizon: float = 12.0
    decision_delay: float = 1.0
    transition_delay: float = 1.0
    max_reconfig_time: float | None = 3.0
    name: str = ""
    transition_delay_model: TransitionDelayModel | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial_assignments", tuple(self.initial_assignments))
        object.__setattr__(self, "waves", tuple(self.waves))


def stage3b_multi_wave_scenarios() -> tuple[MultiWaveScenario, ...]:
    """复用阶段 3A 固定网络的四组连续损毁验证。"""
    base = stage3_benchmark_scenarios()[0]
    cases = (
        ("M1_顺序双波_连续恢复", (
            DisturbanceWave(0.0, Disturbance(failed_resources=("D1",))),
            DisturbanceWave(5.0, Disturbance(failed_resources=("D4",))))),
        ("M2_在途方案失效被抢占", (
            DisturbanceWave(0.0, Disturbance(failed_resources=("D1",))),
            DisturbanceWave(1.5, Disturbance(failed_resources=("D5",))))),
        ("M3_部分恢复后再遭打击", (
            DisturbanceWave(0.0, Disturbance(failed_resources=("S2", "S4"))),
            DisturbanceWave(5.0, Disturbance(failed_resources=("D1",))))),
        ("M4_三波渐进消耗至退化边界", (
            DisturbanceWave(0.0, Disturbance(failed_resources=("D1",))),
            DisturbanceWave(4.0, Disturbance(failed_resources=("D5",))),
            DisturbanceWave(8.0, Disturbance(failed_nodes=("N5",))))),
    )
    return tuple(MultiWaveScenario(base.network, base.initial_assignments, waves,
                                   name=name) for name, waves in cases)
