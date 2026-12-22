from dataclasses import replace
from math import isclose

import pytest

from ssw.disturbances import FaultEvent, apply_fault, link_failure
from ssw.effectiveness import (evaluate_loop, evaluate_network, evaluate_target,
                               loop_capability, loop_reliability)
from ssw.models import INFO_RELATIONS, NetworkDefinition, TargetNode
from ssw.validation import chapter3_state_view

from test_chapter2_models_topology_loops import _template_network


def test_cl1_hand_calculation_uses_only_resource_capabilities_and_info_reliability():
    network, loop, state = _template_network("CL1")
    capabilities = {"S": .8, "D": .9, "I": .85}
    nodes = tuple(replace(node, capability=capabilities[node.node_type])
                  if node.node_type in capabilities else node for node in network.nodes)
    edges = tuple(replace(edge, reliability=.9 if edge.relation == "SD" else .8)
                  if edge.relation in ("SD", "DI") else edge
                  for edge in network.allowed_edges)
    network = NetworkDefinition(nodes, edges, network.initial_edge_ids)
    result = evaluate_loop(network, state, loop)
    assert result.available
    assert isclose(loop_capability(network, loop), .8 * .9 * .85)
    assert isclose(loop_reliability(network, loop), .9 * .8)
    assert isclose(result.effectiveness, .8 * .9 * .85 * .9 * .8)
    assert isclose(evaluate_network(network, state).network_effectiveness,
                   result.effectiveness)


def test_failures_zero_actual_loop_effect_without_erasing_its_configuration():
    network, loop, state = _template_network("CL1")
    failures = (FaultEvent("node", "NODE_FAILURE", loop.resources[0], 1),
                link_failure(loop.edge_ids[1], time=1),
                link_failure(loop.edge_ids[0], time=1),
                link_failure(loop.edge_ids[-1], time=1))
    for fault in failures:
        damaged = apply_fault(network, state, fault)
        assert damaged.assigned_loop("T") == loop
        assert not evaluate_loop(network, damaged, loop).available
        assert evaluate_target(network, damaged, "T").effectiveness == 0
    assert loop_reliability(network, loop) == 1.0  # TS/IT 没有通信可靠性因子


def test_network_effectiveness_uses_fixed_target_weights_and_read_only_results():
    network, loop, state = _template_network("CL1")
    target2 = TargetNode("T2", (0, 0), task_weight=3)
    network = NetworkDefinition(network.nodes + (target2,), network.allowed_edges,
                                network.initial_edge_ids)
    state = replace(state, available_nodes=state.available_nodes | {"T2"},
                    assignments=state.assignments + (("T2", None),))
    result = evaluate_network(network, state)
    assert result.target_effectiveness == {"T": .8 ** 3, "T2": 0.0}
    assert isclose(result.network_effectiveness, .8 ** 3 / 4)
    assert chapter3_state_view(network, state).target_weights == {"T": 1, "T2": 3}
    with pytest.raises(TypeError):
        result.target_effectiveness["T"] = 0


@pytest.mark.parametrize("kind", ("CL2", "CL3", "CL4", "CL5", "CL6", "CL7"))
def test_extended_loops_use_all_resources_and_only_their_information_edges(kind):
    network, loop, state = _template_network(kind)
    edges = tuple(replace(edge, reliability=.9)
                  if edge.relation in INFO_RELATIONS else edge
                  for edge in network.allowed_edges)
    network = NetworkDefinition(network.nodes, edges, network.initial_edge_ids)
    result = evaluate_loop(network, state, loop)
    assert isclose(result.capability, .8 ** len(loop.resources))
    assert isclose(result.reliability, .9 ** (len(loop.edge_ids) - 2))
    assert isclose(result.effectiveness, result.capability * result.reliability)
