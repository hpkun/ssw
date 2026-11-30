import pytest

from ssw.models import Assignment, Link, Network, Node, Resource, Task
from ssw.scenarios import small_scenario


def test_fixed_scenario_counts_and_initial_bindings():
    scenario = small_scenario()
    assert (len(scenario.network.nodes), len(scenario.network.resources), len(scenario.network.tasks)) == (8, 12, 2)
    assert scenario.initial_assignments[0].resource_ids == ("R_S1", "R_D1", "R_A1")
    assert scenario.initial_assignments[1].resource_ids == ("R_S2", "R_D2", "R_A2")
    assert {r.function_type for r in scenario.network.resources} == {"S", "D", "A"}


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True])
def test_capacity_must_be_positive_integer(capacity):
    with pytest.raises(ValueError):
        Resource("R", "N", "S", capacity)


def test_task_definition_and_unique_identifiers():
    with pytest.raises(ValueError):
        Task("T", ("S", "A", "D"))
    with pytest.raises(ValueError):
        Task("T", demand=0)
    with pytest.raises(ValueError):
        Task("T", weight=float("nan"))
    with pytest.raises(ValueError):
        Network((Node("N"), Node("N")), (), (), ())
    with pytest.raises(ValueError):
        Network((Node("N"),), (Resource("R", "N", "S"), Resource("R", "N", "D")), (), ())
    with pytest.raises(ValueError):
        Network((Node("N"),), (), (Link("N", "N"), Link("N", "N")), ())
    assert Assignment("T", "S", "D", "A").resource_ids == ("S", "D", "A")
