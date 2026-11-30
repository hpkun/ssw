import pytest

from ssw.models import Assignment, Link, Network, Node, Resource, Task


@pytest.fixture
def capacity_scenario():
    """两任务初始可行；S1 失效后唯一剩余 S2 的容量只有 1。"""
    network = Network(
        (Node("N1"), Node("N2"), Node("N3"), Node("N4")),
        (Resource("S1", "N1", "S"), Resource("S2", "N2", "S"),
         Resource("D", "N3", "D", 2), Resource("A", "N4", "A", 2)),
        (Link("N1", "N3"), Link("N2", "N3"), Link("N3", "N4")),
        (Task("T1"), Task("T2")),
    )
    assignments = (Assignment("T1", "S1", "D", "A"), Assignment("T2", "S2", "D", "A"))
    return network, assignments
