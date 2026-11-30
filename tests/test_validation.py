from dataclasses import replace

from ssw.models import Assignment, Link, Network, Node, Resource, Task
from ssw.scenarios import small_scenario
from ssw.validation import validate_configuration


def test_normal_operation_quality_is_one():
    from ssw.metrics import quality
    scenario = small_scenario()
    assert validate_configuration(scenario.network, scenario.initial_assignments).valid
    assert quality(scenario.network, scenario.initial_assignments).value == 1.0


def test_joint_capacity_rejects_both_overallocated_tasks(capacity_scenario):
    network, _ = capacity_scenario
    overloaded = (Assignment("T1", "S2", "D", "A"), Assignment("T2", "S2", "D", "A"))
    result = validate_configuration(network, overloaded)
    assert not result.valid
    assert result.task_valid == {"T1": False, "T2": False}
    assert any("capacity 2>1" in error for error in result.errors)


def test_failed_resource_and_node_are_rejected():
    scenario = small_scenario()
    assert not validate_configuration(
        scenario.network.with_failed_resource("R_S1"), scenario.initial_assignments
    ).task_valid["T1"]
    nodes = tuple(replace(n, alive=False) if n.node_id == "N1" else n for n in scenario.network.nodes)
    failed_node = replace(scenario.network, nodes=nodes)
    assert not validate_configuration(failed_node, scenario.initial_assignments).task_valid["T1"]


def test_links_are_directed_and_internal_hops_need_no_link():
    network = Network(
        (Node("N1"), Node("N2")),
        (Resource("S", "N1", "S"), Resource("D", "N2", "D"), Resource("A", "N2", "A")),
        (Link("N2", "N1"),), (Task("T"),),
    )
    assignment = (Assignment("T", "S", "D", "A"),)
    assert not validate_configuration(network, assignment).valid
    corrected = replace(network, links=(Link("N1", "N2"),))
    assert validate_configuration(corrected, assignment).valid
    disabled = replace(network, links=(Link("N1", "N2", False),))
    assert not validate_configuration(disabled, assignment).valid


def test_missing_wrong_type_and_duplicate_assignments_are_rejected():
    scenario = small_scenario()
    first = scenario.initial_assignments[0]
    assert not validate_configuration(scenario.network, (first,)).valid
    assert not validate_configuration(scenario.network, (first, first, scenario.initial_assignments[1])).valid
    wrong = replace(first, s="R_D1")
    assert not validate_configuration(scenario.network, (wrong, scenario.initial_assignments[1])).valid
