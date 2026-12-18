from dataclasses import replace
from math import isclose

import pytest

from ssw.disturbances import (FaultEvent, apply_fault, generate_resource_failures,
                              link_failure)
from ssw.generator import generate_network
from ssw.models import (CombatLoop, DirectedEdge, NetworkDefinition, ResourceNode,
                        TargetNode)
from ssw.operations import (OperationRequest, prepare_operation, summarize_costs)
from ssw.parameters import ModelParameters
from ssw.simulation import simulate
from ssw.topology import edge_id, edge_status, information_link_enable_cost
from ssw.validation import chapter3_state_view, validate_configuration

from test_chapter2_models_topology_loops import _template_network


def _repair_case():
    network, old, state = _template_network("CL1")
    spare = ResourceNode("S_new", "S", (50, 0), .9, 100, 2, 2, 1, 1.5)
    ts = DirectedEdge(edge_id("TS", "T", "S_new"), "T", "S_new", "TS", 50, None)
    sd = DirectedEdge(edge_id("SD", "S_new", old.node_ids[2]), "S_new",
                      old.node_ids[2], "SD", 50, .8)
    network = NetworkDefinition(network.nodes + (spare,),
                                network.allowed_edges + (ts, sd),
                                network.initial_edge_ids)
    state = replace(state, available_nodes=state.available_nodes | {"S_new"},
                    available_edges=state.available_edges | {ts.edge_id, sd.edge_id})
    new = CombatLoop("new", "T", "CL1", ("T", "S_new", *old.node_ids[2:]),
                     (ts.edge_id, sd.edge_id, *old.edge_ids[2:]))
    params = ModelParameters(relations=tuple(replace(spec, max_distance=100.0)
                                             if spec.relation == "SD" else spec
                                             for spec in ModelParameters().relations))
    return network, state, old, new, sd, params


def test_fault_retains_assignment_and_separates_configuration_from_health():
    network, state, old, new, sd, params = _repair_case()
    failure = FaultEvent("f", "NODE_FAILURE", old.resources[0], 0)
    damaged = apply_fault(network, state, failure)
    assert damaged.assigned_loop("T") == old
    check = validate_configuration(network, damaged)
    assert check.is_legal and not check.target_operational["T"]
    assert f"resource_unavailable:{old.resources[0]}" in check.target_issues["T"]
    assert check.resource_usage[old.resources[0]] == 1
    view = chapter3_state_view(network, damaged)
    assert view.assignments["T"] == old
    assert not view.resource_in_use[old.resources[0]]
    assert view.capabilities[old.resources[0]] == .8
    assert view.information_reliability[old.edge_ids[1]] == 1.0
    assert sd.edge_id not in damaged.configured_info_edges
    assert isclose(information_link_enable_cost(sd, params), 1.25)
    with pytest.raises(ValueError, match="no information-link cost"):
        information_link_enable_cost(network.allowed_edges[0], params)
    link = old.edge_ids[1]
    link_damaged = apply_fault(network, state, link_failure(link))
    assert edge_status(network, link_damaged, link) == (1, 0, 0)
    assert link_damaged.assigned_loop("T") == old
    assert f"edge_unavailable:{link}" in validate_configuration(
        network, link_damaged).target_issues["T"]


@pytest.mark.parametrize("edge_index", (0, -1))
def test_functional_association_edge_can_fail_without_becoming_a_billable_link(edge_index):
    network, old, state = _template_network("CL1")
    functional_edge = old.edge_ids[edge_index]
    trace = simulate(network, state, (link_failure(functional_edge, time=1),),
                     params=ModelParameters())
    assert trace.final_state.assigned_loop("T") == old
    assert edge_status(network, trace.final_state, functional_edge) == (1, 0, 0)
    assert not validate_configuration(network, trace.final_state).target_operational["T"]
    assert trace.faults[0].cost == 0
    with pytest.raises(ValueError, match="information edge"):
        simulate(network, state, (), (OperationRequest("LINK_ENABLE", functional_edge),),
                 ModelParameters())


def test_unconfigured_candidate_information_and_functional_edges_cannot_fail():
    network, state, _, new, spare_info, _ = _repair_case()
    for edge_id in (spare_info.edge_id, new.edge_ids[0]):
        with pytest.raises(ValueError, match="currently configured relation"):
            apply_fault(network, state, link_failure(edge_id))


def test_resource_and_configured_connection_cannot_fail_twice():
    network, loop, state = _template_network("CL1")
    node_fault = FaultEvent("n", "NODE_FAILURE", loop.resources[0], 0)
    damaged_node = apply_fault(network, state, node_fault)
    with pytest.raises(ValueError, match="already unavailable"):
        apply_fault(network, damaged_node, node_fault)
    connection_fault = link_failure(loop.edge_ids[1])
    damaged_edge = apply_fault(network, state, connection_fault)
    with pytest.raises(ValueError, match="already unavailable"):
        apply_fault(network, damaged_edge, connection_fault)


def test_atomic_repair_timing_and_hand_checked_425_cost():
    network, state, old, new, sd, params = _repair_case()
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 0)
    requests = (OperationRequest("RESOURCE_ACTIVATE", "S_new"),
                OperationRequest("LINK_ENABLE", sd.edge_id),
                OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[0]),
                OperationRequest("TASK_BIND", "T", new, resource_id="S_new"))
    trace = simulate(network, state, (fault,), requests, params)
    assert trace.state_at(1.999).assigned_loop("T") == old
    assert trace.state_at(2.5).assigned_loop("T") == old
    assert trace.state_at(3.5).assigned_loop("T") == old
    assert trace.state_at(4.5).assigned_loop("T") == old
    assert trace.state_at(5).assigned_loop("T") == new
    assert [event.effective_time for event in trace.operations] == [2, 3, 4, 5]
    assert all(event.status == "APPLIED" for event in trace.operations)
    assert all(event.effective_time == event.start_time + event.duration
               for event in trace.operations)
    costs = summarize_costs(trace.operations)
    assert (costs.resource_activation, costs.task_assignment,
            costs.communication_links, costs.total) == (2, 1, 1.25, 4.25)
    assert trace.faults[0].cost == 0
    assert validate_configuration(network, trace.final_state).all_targets_operational


def test_shared_resource_and_link_do_not_recharge_when_already_enabled():
    network, state, old, new, sd, params = _repair_case()
    trace = simulate(network, state, (),
                     (OperationRequest("RESOURCE_ACTIVATE", old.resources[0]),
                      OperationRequest("LINK_ENABLE", old.edge_ids[1])), params)
    assert all(event.status == "SKIPPED" and event.cost == 0
               for event in trace.operations)
    assert summarize_costs(trace.operations).total == 0


def test_pending_operation_has_no_realized_cost_until_applied():
    network, state, old, new, sd, params = _repair_case()
    pending = prepare_operation(network, state,
                                OperationRequest("RESOURCE_ACTIVATE", "S_new"),
                                params, "pending")
    assert pending.status == "PENDING" and pending.cost == 2
    assert summarize_costs((pending,)).total == 0


def test_healthy_unbinding_cost_and_damaged_unbinding_is_free():
    network, old, state = _template_network("CL1")
    unbinds = tuple(OperationRequest("TASK_UNBIND", "T", resource_id=rid)
                    for rid in old.resources)
    healthy = simulate(network, state, (), unbinds, ModelParameters())
    assert sum(event.cost for event in healthy.operations) == 4.5
    assert healthy.final_state.assigned_loop("T") is None
    damaged = simulate(network, state,
                       (FaultEvent("f", "NODE_FAILURE", old.resources[0], 0),),
                       (unbinds[0],), ModelParameters())
    assert damaged.operations[0].cost == 0


def test_invalid_partial_loop_and_overcapacity_cannot_be_activated():
    network, state, old, new, sd, params = _repair_case()
    with pytest.raises(ValueError, match="healthy prepared"):
        simulate(network, state, (),
                 (OperationRequest("TASK_BIND", "T", new, resource_id="S_new"),), params)
    pending = simulate(network, state, (),
                       (OperationRequest("RESOURCE_ACTIVATE", "S_new"),
                        OperationRequest("TASK_BIND", "T", new,
                                         resource_id="S_new")), params)
    assert pending.final_state.assigned_loop("T") == old
    assert ("T", "S_new") in pending.final_state.staged_bindings
    assert validate_configuration(network, pending.final_state).resource_usage["S_new"] == 1
    with pytest.raises(ValueError, match="not ready"):
        simulate(network, state, (),
                 (OperationRequest("RESOURCE_ACTIVATE", "S_new"),
                  OperationRequest("TASK_BIND", "T", new)), params)


def test_failure_generation_is_seeded_and_key_mode_is_repeatable():
    bundle = generate_network(42)
    for mode in ("random", "key"):
        first = generate_resource_failures(bundle.network, .2, seed=8, mode=mode)
        assert first == generate_resource_failures(bundle.network, .2, seed=8, mode=mode)
        assert len(first) == round(58 * .2)
        assert all(event.cost == 0 for event in first)


def test_key_resource_degree_counts_all_seven_initial_relation_types():
    network, loop, _ = _template_network("CL1")
    other = TargetNode("T2", (0, 0))
    extra = DirectedEdge(edge_id("TS", "T2", loop.resources[0]), "T2",
                         loop.resources[0], "TS", 0, None)
    network = NetworkDefinition(network.nodes + (other,),
                                network.allowed_edges + (extra,),
                                network.initial_edge_ids | {extra.edge_id})
    selected = generate_resource_failures(network, .34, seed=8, mode="key")
    assert len(selected) == 1 and selected[0].object_id == loop.resources[0]


def test_simulation_requires_explicit_network_parameters():
    network, _, state = _template_network("CL1")
    with pytest.raises(ValueError, match="explicit ModelParameters"):
        simulate(network, state)


def test_information_link_can_be_actively_disabled_and_reenabled():
    network, old, state = _template_network("CL1")
    link = old.edge_ids[1]
    trace = simulate(network, state, (),
                     (OperationRequest("LINK_DISABLE", link),
                      OperationRequest("LINK_ENABLE", link)), ModelParameters())
    assert trace.operations[0].cost == 1.2
    assert trace.operations[1].cost == 1.0
    assert edge_status(network, trace.state_at(1), link) == (0, 1, 0)
    assert trace.state_at(1).assigned_loop("T") == old
    assert not validate_configuration(network, trace.state_at(1)).target_operational["T"]
    assert validate_configuration(network, trace.state_at(2)).target_operational["T"]
    with pytest.raises(ValueError, match="information edge"):
        simulate(network, state, (),
                 (OperationRequest("LINK_ENABLE", old.edge_ids[0]),), ModelParameters())


def test_explicit_operation_time_cannot_silently_move_past_later_fault():
    network, old, state = _template_network("CL1")
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 5)
    with pytest.raises(ValueError, match="fault phase"):
        simulate(network, state, (fault,),
                 (OperationRequest("LINK_DISABLE", old.edge_ids[1], start_time=1),),
                 ModelParameters())


def test_multiple_new_bindings_are_staged_and_commit_only_when_complete():
    network, state, old, _, _, params = _repair_case()
    d_new = ResourceNode("D_new", "D", (100, 0), .9, 100, 2, 4, 2, 3,
                         control_range=100)
    sd = DirectedEdge(edge_id("SD", "S_new", "D_new"), "S_new", "D_new",
                      "SD", 50, .8)
    di = DirectedEdge(edge_id("DI", "D_new", old.resources[-1]), "D_new",
                      old.resources[-1], "DI", 100, .5)
    network = NetworkDefinition(network.nodes + (d_new,),
                                network.allowed_edges + (sd, di),
                                network.initial_edge_ids)
    state = replace(state, available_nodes=state.available_nodes | {"D_new"},
                    available_edges=state.available_edges | {sd.edge_id, di.edge_id})
    new = CombatLoop("two-bindings", "T", "CL1",
                     ("T", "S_new", "D_new", old.resources[-1], "T"),
                     (edge_id("TS", "T", "S_new"), sd.edge_id, di.edge_id,
                      old.edge_ids[-1]))
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 0)
    requests = (
        OperationRequest("RESOURCE_ACTIVATE", "S_new"),
        OperationRequest("RESOURCE_ACTIVATE", "D_new"),
        OperationRequest("LINK_ENABLE", sd.edge_id),
        OperationRequest("LINK_ENABLE", di.edge_id),
        OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[0]),
        OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[1]),
        OperationRequest("TASK_BIND", "T", new, resource_id="S_new"),
        OperationRequest("TASK_BIND", "T", new, resource_id="D_new"),
    )
    trace = simulate(network, state, (fault,), requests, params)
    assert trace.state_at(9.5).assigned_loop("T") == old
    assert ("T", "S_new") in trace.state_at(9).staged_bindings
    assert not validate_configuration(network, trace.state_at(9)).target_operational["T"]
    assert trace.state_at(10).assigned_loop("T") == new
    assert validate_configuration(network, trace.final_state).all_targets_operational
    assert [event.cost for event in trace.operations[-4:]] == [0, 1.5, 1, 2]
