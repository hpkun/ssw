"""V1.0 阶段 3：超额恢复、窗口截断与评价包络。"""

from math import isclose

import pytest

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.evaluation import evaluate_reconstruction
from ssw.experiments.capability_evaluation.recovery_evaluator import execute_recovery
from ssw.experiments.capability_evaluation.scenarios import CaseScenario
from ssw.models import GeneratedNetwork
from ssw.operations import OperationRequest
from ssw.simulation import simulate

from test_chapter2_dynamic_costs import _repair_case


def _scenario():
    network, state, old, new, link, params = _repair_case()
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            evaluate_network(network, state).network_effectiveness,
                            evaluate_network(network, damaged).network_effectiveness, 7)
    return bundle, scenario, new, link


def test_window_limited_run_has_no_complete_reconfiguration_time():
    bundle, scenario, new, _ = _scenario()
    short = execute_recovery(bundle, scenario, {"T": new}, horizon=4)
    assert short.deadline_reached and not short.plan_completed
    assert short.status == short.evaluation.status == "WINDOW_LIMITED"
    assert short.evaluation.metrics.Tr is None
    assert short.evaluation.metrics.Pr == scenario.pd
    assert short.evaluation.metrics.Er == short.evaluation.metrics.Rb == 0
    assert short.evaluation.metrics.Q == 0
    assert short.evaluation.timeline[-1].time == scenario.damaged_state.time + 4
    long = execute_recovery(bundle, scenario, {"T": new}, horizon=10)
    assert long.plan_completed and long.status == "VALID"
    assert long.evaluation.metrics.Tr == 5
    assert isclose(long.evaluation.metrics.Rb,
                   long.evaluation.metrics.Er * long.evaluation.metrics.Et)


def test_path_above_final_value_is_rejected_but_raw_trace_remains_available():
    bundle, scenario, new, link = _scenario()
    old = bundle.initial_state.assigned_loop("T")
    assert old is not None
    trace = simulate(bundle.network, bundle.initial_state, scenario.faults,
                     (OperationRequest("RESOURCE_ACTIVATE", "S_new"),
                      OperationRequest("LINK_ENABLE", link.edge_id),
                      OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[0]),
                      OperationRequest("TASK_BIND", "T", new, resource_id="S_new"),
                      OperationRequest("LINK_DISABLE", link.edge_id)),
                     bundle.parameters)
    with pytest.raises(ValueError, match="envelope"):
        evaluate_reconstruction(bundle.network, trace, bundle.parameters,
                                observation_window=10)
    assert any(evaluate_network(bundle.network, snapshot.state).network_effectiveness
               > scenario.pd for snapshot in trace.snapshots)
