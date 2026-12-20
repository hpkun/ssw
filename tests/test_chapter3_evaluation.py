from dataclasses import replace
from math import isclose

import pytest

from ssw.disturbances import FaultEvent
from ssw.effectiveness import NetworkEffectiveness, evaluate_network
from ssw.evaluation import (_recovery_measures, _standard_adjustment_cost,
                            evaluate_reconstruction)
from ssw.operations import OperationRequest
from ssw.models import (CombatLoop, DirectedEdge, NetworkDefinition, ResourceNode,
                        TargetNode)
from ssw.parameters import ModelParameters
from ssw.simulation import simulate
from ssw.topology import edge_id
from ssw.validation import validate_configuration

from test_chapter2_dynamic_costs import _repair_case
from test_chapter2_models_topology_loops import _template_network


def _sample(time: float, value: float) -> NetworkEffectiveness:
    return NetworkEffectiveness(time, {}, value)


def _full_repair_trace():
    network, state, old, new, link, params = _repair_case()
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 0)
    actions = (
        OperationRequest("RESOURCE_ACTIVATE", "S_new"),
        OperationRequest("LINK_ENABLE", link.edge_id),
        OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[0]),
        OperationRequest("TASK_BIND", "T", new, resource_id="S_new"),
    )
    return network, params, simulate(network, state, (fault,), actions, params)


def test_paper_step_curve_has_er_075_teq_5_rb_0375_and_q_01875():
    curve = tuple(_sample(t, p) for t, p in
                  ((0, .5), (2, .6), (5, .7), (8, .8), (10, .8)))
    er, teq, et, rb = _recovery_measures(curve, .9, .5, .8, 10)
    assert isclose(er, .75)
    assert isclose(teq, 5)
    assert isclose(et, .5)
    assert isclose(rb, .375)
    params = ModelParameters()
    template, _, _ = _template_network("CL1")
    nodes = tuple(replace(node,
                          activation_cost=params.resource_costs(node.node_type)[0],
                          bind_cost=params.resource_costs(node.node_type)[1])
                  if isinstance(node, ResourceNode) else node
                  for node in template.nodes)
    network = NetworkDefinition(nodes, template.allowed_edges,
                                template.initial_edge_ids)
    cref = 2 * _standard_adjustment_cost(network, params)
    assert isclose(cref, 11.5)
    assert isclose(cref / (cref + 11.5), .5)
    assert isclose(rb * cref / (cref + 11.5), .1875)


def test_nonmonotone_curve_uses_real_piecewise_constant_event_intervals():
    curve = tuple(_sample(t, p) for t, p in
                  ((0, .5), (2, .7), (5, .65), (8, .8), (10, .8)))
    er, teq, et, rb = _recovery_measures(curve, .9, .5, .8, 10)
    assert isclose(er, .75)
    assert isclose(teq, 4.5)
    assert isclose(et, .55)
    assert isclose(rb, .4125)
    assert isclose(rb, er * et)


def test_real_trace_hand_checked_effect_time_cost_and_reference_cost():
    network, params, trace = _full_repair_trace()
    result = evaluate_reconstruction(network, trace, params, observation_window=10)
    m = result.metrics
    assert isclose(m.P0, .512)
    assert m.Pd == 0
    assert isclose(m.Pr, .4608)
    assert isclose(m.Er, .9)
    assert m.Tr == 5 and isclose(m.Teq, 5) and isclose(m.Et, .5)
    assert (m.C_activation, m.C_assignment, m.C_link, m.Cr) == (2, 1, 1.25, 4.25)
    assert isclose(m.Rb, .45)
    assert isclose(m.Cref, _standard_adjustment_cost(network, params))
    assert isclose(m.Uc, m.Cref / (m.Cref + m.Cr))
    assert isclose(m.Q, m.Rb * m.Uc)
    assert [sample.time for sample in result.timeline] == [0, 2, 3, 4, 5, 10]
    assert all(sample.network_effectiveness == 0 for sample in result.timeline[:4])
    assert isclose(result.timeline[4].network_effectiveness, m.Pr)


def test_two_targets_shared_failure_partial_recovery_and_shared_spare_costs():
    base, first, initial = _template_network("CL1")
    second_target = TargetNode("T2", (0, 0))
    spare = ResourceNode("S_new", "S", (0, 0), .6, 100, 2, 2, 1, 1.5)

    def edge(relation: str, source: str, target: str) -> DirectedEdge:
        return DirectedEdge(edge_id(relation, source, target), source, target,
                            relation, 0, 1.0 if relation == "SD" else None)

    old_ts2 = edge("TS", "T2", first.resources[0])
    old_it2 = edge("IT", first.resources[-1], "T2")
    new_ts1 = edge("TS", "T", spare.node_id)
    new_ts2 = edge("TS", "T2", spare.node_id)
    new_sd = edge("SD", spare.node_id, first.resources[1])
    network = NetworkDefinition(
        base.nodes + (second_target, spare),
        base.allowed_edges + (old_ts2, old_it2, new_ts1, new_ts2, new_sd),
        base.initial_edge_ids | {old_ts2.edge_id, old_it2.edge_id},
    )
    old_second = CombatLoop("old:T2", "T2", "CL1",
                            ("T2", *first.resources, "T2"),
                            (old_ts2.edge_id, *first.edge_ids[1:-1], old_it2.edge_id))
    new_first = CombatLoop("new:T", "T", "CL1",
                           ("T", spare.node_id, *first.resources[1:], "T"),
                           (new_ts1.edge_id, new_sd.edge_id, *first.edge_ids[2:]))
    new_second = CombatLoop("new:T2", "T2", "CL1",
                            ("T2", spare.node_id, *first.resources[1:], "T2"),
                            (new_ts2.edge_id, new_sd.edge_id,
                             first.edge_ids[2], old_it2.edge_id))
    state = replace(
        initial,
        available_nodes=initial.available_nodes | {"T2", spare.node_id},
        available_edges=initial.available_edges | {
            old_ts2.edge_id, old_it2.edge_id, new_ts1.edge_id,
            new_ts2.edge_id, new_sd.edge_id},
        assignments=initial.assignments + (("T2", old_second),),
    )
    assert validate_configuration(network, state, require_complete=True).all_targets_operational
    assert isclose(evaluate_network(network, state).network_effectiveness, .8 ** 3)

    params = ModelParameters()
    fault = FaultEvent("shared", "NODE_FAILURE", first.resources[0], 1)
    partial_actions = (
        OperationRequest("RESOURCE_ACTIVATE", spare.node_id),
        OperationRequest("LINK_ENABLE", new_sd.edge_id),
        OperationRequest("TASK_UNBIND", "T", resource_id=first.resources[0]),
        OperationRequest("TASK_BIND", "T", new_first, resource_id=spare.node_id),
    )
    partial = simulate(network, state, (fault,), partial_actions, params)
    damaged = evaluate_network(network, partial.state_at(1))
    assert damaged.target_effectiveness == {"T": 0, "T2": 0}
    partial_result = evaluate_reconstruction(network, partial, params,
                                             observation_window=10)
    assert isclose(partial_result.metrics.P0, .512)
    assert partial_result.metrics.Pd == 0
    assert isclose(partial_result.metrics.Pr, .384 / 2)
    assert isclose(partial_result.metrics.Cref,
                   2 * _standard_adjustment_cost(network, params))
    assert (partial_result.metrics.C_activation,
            partial_result.metrics.C_assignment,
            partial_result.metrics.C_link,
            partial_result.metrics.Cr) == (2, 1, 1, 4)
    assert partial_result.metrics.Tr == 5
    assert isclose(partial_result.metrics.Rb, .1875)
    assert validate_configuration(network, partial.final_state).target_operational == {
        "T": True, "T2": False}

    full_actions = partial_actions + (
        OperationRequest("TASK_UNBIND", "T2", resource_id=first.resources[0]),
        OperationRequest("TASK_BIND", "T2", new_second, resource_id=spare.node_id),
    )
    full = simulate(network, state, (fault,), full_actions, params)
    full_result = evaluate_reconstruction(network, full, params,
                                          observation_window=10)
    assert isclose(full_result.metrics.Pr, .384)
    assert isclose(full_result.metrics.Cref,
                   2 * _standard_adjustment_cost(network, params))
    assert (full_result.metrics.C_activation,
            full_result.metrics.C_assignment,
            full_result.metrics.C_link,
            full_result.metrics.Cr) == (2, 2, 1, 5)
    assert validate_configuration(network, full.final_state).resource_usage[spare.node_id] == 2
    assert full_result.metrics.Tr == 7
    assert isclose(full_result.metrics.Rb, .3)


def test_no_recovery_has_zero_gain_and_no_equivalent_time():
    network, state, old, _, _, params = _repair_case()
    trace = simulate(network, state,
                     (FaultEvent("f", "NODE_FAILURE", old.resources[0], 1),),
                     params=params)
    m = evaluate_reconstruction(network, trace, params, observation_window=10).metrics
    assert (m.Er, m.Tr, m.Teq, m.Et, m.Cr, m.Rb, m.Q) == (0, None, None, 0, 0, 0, 0)
    assert m.Uc == 1


def test_simultaneous_multiple_faults_form_one_disturbance_at_their_shared_time():
    network, state, old, _, _, params = _repair_case()
    faults = (FaultEvent("s", "NODE_FAILURE", old.resources[0], 1),
              FaultEvent("d", "NODE_FAILURE", old.resources[1], 1))
    trace = simulate(network, state, faults, params=params)
    result = evaluate_reconstruction(network, trace, params, observation_window=10)
    assert result.timeline[0].time == 1
    assert result.metrics.Tr is None and result.metrics.Pd == 0
    assert trace.state_at(1).assigned_loop("T") == old


def test_multiple_disturbance_times_are_outside_chapter3_baseline_scope():
    network, state, old, _, _, params = _repair_case()
    faults = (FaultEvent("s", "NODE_FAILURE", old.resources[0], 1),
              FaultEvent("d", "NODE_FAILURE", old.resources[1], 2))
    trace = simulate(network, state, faults, params=params)
    with pytest.raises(ValueError, match="one disturbance time"):
        evaluate_reconstruction(network, trace, params, observation_window=10)


def test_evaluation_rejects_unmatched_parameters_short_window_and_no_loss():
    network, params, trace = _full_repair_trace()
    with pytest.raises(ValueError, match="same run"):
        evaluate_reconstruction(network, trace, ModelParameters(), observation_window=10)
    with pytest.raises(ValueError, match="last applied"):
        evaluate_reconstruction(network, trace, params, observation_window=4)
    _, state, _, _, _, params = _repair_case()
    no_loss = simulate(network, state, (), params=params)
    with pytest.raises(ValueError, match="requires a disturbance"):
        evaluate_reconstruction(network, no_loss, params, observation_window=10)
    unaffected = simulate(network, state,
                          (FaultEvent("unused", "NODE_FAILURE", "S_new", 0),),
                          params=params)
    with pytest.raises(ValueError, match="P0 > Pd"):
        evaluate_reconstruction(network, unaffected, params, observation_window=10)


def test_super_recovery_is_reported_without_clipping_er_or_q():
    network, state, old, new, sd, params = _repair_case()
    stronger_edges = tuple(replace(edge, reliability=1.0)
                           if edge.edge_id == sd.edge_id else edge
                           for edge in network.allowed_edges)
    network = NetworkDefinition(network.nodes, stronger_edges, network.initial_edge_ids)
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 0)
    actions = (OperationRequest("RESOURCE_ACTIVATE", "S_new"),
               OperationRequest("LINK_ENABLE", sd.edge_id),
               OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[0]),
               OperationRequest("TASK_BIND", "T", new, resource_id="S_new"))
    trace = simulate(network, state, (fault,), actions, params)
    result = evaluate_reconstruction(network, trace, params, observation_window=10)
    assert result.metrics.Pr > result.metrics.P0
    assert result.metrics.Er > 1
    assert result.metrics.Rb > 0
    assert isclose(result.metrics.Q, result.metrics.Rb * result.metrics.Uc)


def test_same_input_repeats_all_non_time_cost_outputs_exactly():
    network, params, first = _full_repair_trace()
    _, _, second = _full_repair_trace()
    a = evaluate_reconstruction(network, first, params, observation_window=10)
    b = evaluate_reconstruction(network, second, params, observation_window=10)
    assert a == b
