"""V1.0 阶段 1：可用、准备、占用及两类边状态的边界。"""

from dataclasses import replace

from ssw.models import CombatLoop, DirectedEdge, NetworkDefinition, NetworkState, TargetNode
from ssw.operations import OperationRequest
from ssw.parameters import ModelParameters
from ssw.simulation import simulate
from ssw.topology import edge_id, edge_status, effective_edge_ids
from ssw.validation import validate_configuration

from test_chapter2_dynamic_costs import _repair_case
from test_chapter2_models_topology_loops import _template_network


def _shared_state():
    network, first, state = _template_network("CL1")
    second_target = TargetNode("T2", (0, 0))
    s, _, i = first.resources
    ts = DirectedEdge(edge_id("TS", "T2", s), "T2", s, "TS", 0, None)
    it = DirectedEdge(edge_id("IT", i, "T2"), i, "T2", "IT", 0, None)
    second = CombatLoop("second", "T2", "CL1", ("T2", *first.resources, "T2"),
                        (ts.edge_id, *first.edge_ids[1:-1], it.edge_id))
    network = NetworkDefinition(network.nodes + (second_target,),
                                network.allowed_edges + (ts, it),
                                network.initial_edge_ids | {ts.edge_id, it.edge_id})
    state = replace(state, available_nodes=state.available_nodes | {"T2"},
                    available_edges=state.available_edges | {ts.edge_id, it.edge_id},
                    assignments=(("T", first), ("T2", second)))
    return network, first, second, state


def test_available_prepared_and_in_use_are_distinct():
    network, loop, state = _template_network("CL1")
    spare = replace(next(node for node in network.nodes if node.node_type == "S"),
                    node_id="S_spare")
    network = NetworkDefinition(network.nodes + (spare,), network.allowed_edges,
                                network.initial_edge_ids)
    state = replace(state, available_nodes=state.available_nodes | {"S_spare"})
    check = validate_configuration(network, state)
    assert check.is_legal
    assert "S_spare" in state.available_nodes
    assert "S_spare" not in state.prepared_resources
    assert check.resource_usage.get("S_spare", 0) == 0
    activated = simulate(network, state, (),
                         (OperationRequest("RESOURCE_ACTIVATE", "S_spare"),),
                         ModelParameters()).final_state
    assert "S_spare" in activated.prepared_resources
    assert validate_configuration(network, activated).resource_usage.get("S_spare", 0) == 0


def test_shared_capacity_and_last_unbind_leave_prepared_state():
    network, first, second, state = _shared_state()
    check = validate_configuration(network, state, require_complete=True)
    assert check.is_legal and check.all_targets_operational
    assert all(check.resource_usage[rid] == 2 for rid in first.resources)
    one_released = simulate(network, state, (),
                            tuple(OperationRequest("TASK_UNBIND", "T2", resource_id=rid)
                                  for rid in second.resources), ModelParameters()).final_state
    assert one_released.assigned_loop("T2") is None
    assert all(validate_configuration(network, one_released).resource_usage[rid] == 1
               for rid in first.resources)
    all_released = simulate(network, one_released, (),
                            tuple(OperationRequest("TASK_UNBIND", "T", resource_id=rid)
                                  for rid in first.resources), ModelParameters()).final_state
    assert all_released.assigned_loop("T") is None
    assert all(rid in all_released.prepared_resources for rid in first.resources)
    assert all(validate_configuration(network, all_released).resource_usage.get(rid, 0) == 0
               for rid in first.resources)
    assert not effective_edge_ids(network, all_released) & {
        first.edge_ids[0], first.edge_ids[-1], second.edge_ids[0], second.edge_ids[-1]}


def test_staged_reservation_and_release_change_capacity_without_switching_loop():
    network, state, old, new, info, _ = _repair_case()
    staged = replace(state, prepared_resources=state.prepared_resources | {"S_new"},
                     pending_loops=(("T", new),),
                     staged_bindings=frozenset({("T", "S_new")}))
    check = validate_configuration(network, staged)
    assert check.is_legal and check.resource_usage[old.resources[0]] == 1
    assert check.resource_usage["S_new"] == 1
    released = replace(staged, released_bindings=frozenset({("T", old.resources[0])}))
    check = validate_configuration(network, released)
    assert check.is_legal and check.resource_usage.get(old.resources[0], 0) == 0
    assert check.resource_usage["S_new"] == 1
    assert released.assigned_loop("T") == old
    assert edge_status(network, released, new.edge_ids[0]) == (0, 1, 0)
    assert edge_status(network, released, info.edge_id) == (0, 1, 0)
