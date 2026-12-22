"""V1.0 阶段 2：原子提交不增加隐藏耗时。"""

from dataclasses import replace

from ssw.operations import OperationRequest, prepare_operation
from ssw.parameters import ModelParameters
from ssw.simulation import simulate

from test_chapter2_dynamic_costs import _repair_case
from test_chapter2_models_topology_loops import _template_network


def test_explicit_atomic_commit_is_zero_cost_and_zero_duration():
    network, old, state = _template_network("CL1")
    new = replace(old, loop_id="same-physical-loop-new-configuration")
    event = prepare_operation(network, state,
                              OperationRequest("TASK_BIND", "T", new),
                              ModelParameters(), "commit")
    assert event.status == "PENDING"
    assert event.cost == event.duration == 0
    assert event.effective_time == event.start_time == 0
    trace = simulate(network, state, (),
                     (OperationRequest("TASK_BIND", "T", new),), ModelParameters())
    assert trace.final_state.assigned_loop("T") == new
    assert trace.operations[0].duration == 0


def test_new_binding_still_consumes_one_step_before_atomic_switch():
    network, state, old, new, sd, params = _repair_case()
    from ssw.disturbances import FaultEvent

    trace = simulate(network, state,
                     (FaultEvent("f", "NODE_FAILURE", old.resources[0], 0),),
                     (OperationRequest("RESOURCE_ACTIVATE", "S_new"),
                      OperationRequest("LINK_ENABLE", sd.edge_id),
                      OperationRequest("TASK_UNBIND", "T", resource_id=old.resources[0]),
                      OperationRequest("TASK_BIND", "T", new, resource_id="S_new"),
                      OperationRequest("TASK_BIND", "T", new)), params)
    assert [event.duration for event in trace.operations] == [2, 1, 1, 1, 0]
    assert [event.effective_time for event in trace.operations] == [2, 3, 4, 5, 5]
    assert trace.state_at(4.999).assigned_loop("T") == old
    assert trace.state_at(5).assigned_loop("T") == new


def test_recovery_executor_uses_core_cost_for_healthy_old_bindings():
    from ssw.disturbances import FaultEvent, apply_fault
    from ssw.effectiveness import evaluate_network
    from ssw.experiments.capability_evaluation.recovery_evaluator import execute_recovery
    from ssw.experiments.capability_evaluation.scenarios import CaseScenario
    from ssw.models import GeneratedNetwork

    network, state, old, _, _, params = _repair_case()
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("f", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            evaluate_network(network, state).network_effectiveness,
                            evaluate_network(network, damaged).network_effectiveness, 7)
    run = execute_recovery(bundle, scenario, {"T": None}, horizon=30)
    unbinds = [event for event in run.trace.operations
               if event.operation_type == "TASK_UNBIND"]
    assert len(unbinds) == 3
    resources = {node.node_id: node for node in network.nodes
                 if node.node_type != "T"}
    assert all(event.duration == params.assignment_duration for event in unbinds)
    assert {event.resource_id: event.cost for event in unbinds} == {
        rid: (0.0 if rid not in damaged.available_nodes
              else resources[rid].unbind_cost) for rid in old.resources}
