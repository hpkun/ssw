from dataclasses import replace
from math import isclose

import pytest

from ssw.disturbances import FaultEvent
from ssw.effectiveness import NetworkEffectiveness
from ssw.evaluation import (_recovery_measures, _standard_adjustment_cost,
                            evaluate_reconstruction)
from ssw.operations import OperationRequest
from ssw.models import NetworkDefinition
from ssw.parameters import ModelParameters
from ssw.simulation import simulate

from test_chapter2_dynamic_costs import _repair_case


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
    cref = 2 * _standard_adjustment_cost(ModelParameters())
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
    assert isclose(m.Cref, 5.75) and isclose(m.Uc, .575)
    assert isclose(m.Q, .25875)
    assert [sample.time for sample in result.timeline] == [0, 2, 3, 4, 5, 10]
    assert all(sample.network_effectiveness == 0 for sample in result.timeline[:4])
    assert isclose(result.timeline[4].network_effectiveness, m.Pr)


def test_no_recovery_has_zero_gain_and_no_equivalent_time():
    network, state, old, _, _, params = _repair_case()
    trace = simulate(network, state,
                     (FaultEvent("f", "NODE_FAILURE", old.resources[0], 1),),
                     params=params)
    m = evaluate_reconstruction(network, trace, params, observation_window=10).metrics
    assert (m.Er, m.Tr, m.Teq, m.Et, m.Cr, m.Rb, m.Q) == (0, 0, None, 0, 0, 0, 0)
    assert m.Uc == 1


def test_simultaneous_multiple_faults_form_one_disturbance_at_their_shared_time():
    network, state, old, _, _, params = _repair_case()
    faults = (FaultEvent("s", "NODE_FAILURE", old.resources[0], 1),
              FaultEvent("d", "NODE_FAILURE", old.resources[1], 1))
    trace = simulate(network, state, faults, params=params)
    result = evaluate_reconstruction(network, trace, params, observation_window=10)
    assert result.timeline[0].time == 1
    assert result.metrics.Tr == 0 and result.metrics.Pd == 0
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


def test_baseline_evaluation_rejects_over_recovery_instead_of_reporting_er_above_one():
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
    with pytest.raises(ValueError, match="baseline range"):
        evaluate_reconstruction(network, trace, params, observation_window=10)


def test_same_input_repeats_all_non_time_cost_outputs_exactly():
    network, params, first = _full_repair_trace()
    _, _, second = _full_repair_trace()
    a = evaluate_reconstruction(network, first, params, observation_window=10)
    b = evaluate_reconstruction(network, second, params, observation_window=10)
    assert a == b
