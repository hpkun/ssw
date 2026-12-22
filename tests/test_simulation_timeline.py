import pytest

from ssw.constraints import validate_configuration
from ssw.disturbances import apply_faults
from ssw.effectiveness import network_effectiveness
from ssw.evaluation.indicators import evaluate_trace
from ssw.models import Fault
from ssw.paths import enumerate_task_paths
from ssw.reconstruction.plans import GlobalPlan, proposed_state, valid_baseline
from ssw.reconstruction.strategies import plan
from ssw.simulation import execute_plan


def _repair_one(env):
    faults=(Fault("D04",1),)
    damaged=apply_faults(env,env.initial_state,faults)
    baseline=valid_baseline(env,damaged).assignment_map()
    for path in enumerate_task_paths(env,"T02",damaged):
        candidate=GlobalPlan.from_mapping(env,{**baseline,"T02":path})
        if validate_configuration(env,proposed_state(env,damaged,candidate)).valid:
            return faults,candidate
    raise AssertionError("no repair candidate")


def test_planning_delay_enters_timeline_and_execution_is_separate(env):
    faults,candidate=_repair_one(env)
    trace=execute_plan(env,faults,candidate,planning_s=2.0,horizon_s=30)
    raw=evaluate_trace(env,trace)
    assert trace.t_ps==1 and trace.t_pe==trace.t_es==3
    assert trace.snapshots[0].P==pytest.approx(trace.snapshots[1].P)
    assert trace.snapshots[1].cause=="PLAN_READY"
    assert all(op.start_time_s>=trace.t_pe and
               op.end_time_s==pytest.approx(op.start_time_s+op.duration_s)
               for op in trace.operations)
    assert raw.metrics["Tplan"]==2
    assert raw.metrics["Texec"]==pytest.approx(trace.t_f-trace.t_es)
    commit=next(i for i,point in enumerate(trace.snapshots)
                if point.cause=="GLOBAL_COMMIT")
    assert all(point.P==pytest.approx(trace.snapshots[0].P)
               for point in trace.snapshots[1:commit])
    assert trace.snapshots[commit].P>trace.snapshots[0].P
    switches=[op for op in trace.operations if op.operation_type=="TASK_SWITCH"]
    assert len({op.start_time_s for op in switches})==1
    assert len([point for point in trace.snapshots if point.cause=="GLOBAL_COMMIT"])==1


def test_planning_complete_before_first_operation_fits(env):
    faults,candidate=_repair_one(env)
    trace=execute_plan(env,faults,candidate,planning_s=0.1,horizon_s=0.2)
    assert trace.t_es==pytest.approx(1.1)
    assert trace.t_f is None and trace.operations==()


def test_failed_sd_links_are_passive(env):
    faults,candidate=_repair_one(env)
    trace=execute_plan(env,faults,candidate,planning_s=.01)
    failed={edge.edge_id for edge in env.edges if edge.relation=="SD"
            and (edge.source=="D04" or edge.target=="D04")}
    assert not failed & {op.object_id for op in trace.operations
                         if op.operation_type=="SD_LINK_DISABLE"}


def test_window_censoring_does_not_invent_completed_execution(env):
    faults,candidate=_repair_one(env)
    trace=execute_plan(env,faults,candidate,planning_s=2,horizon_s=1)
    raw=evaluate_trace(env,trace)
    assert not trace.completed and trace.incomplete_reason=="PLANNING_EXCEEDS_WINDOW"
    assert trace.operations==() and raw.metrics["Texec"] is None
    assert raw.metrics["Vrec"]==0 and raw.status=="WINDOW_LIMITED"


def test_shared_activation_and_link_are_only_charged_once(env):
    faults=(Fault("D04",1),)
    damaged=apply_faults(env,env.initial_state,faults)
    selected=plan(env,damaged,"Greedy",seed=42,budget=100)
    trace=execute_plan(env,faults,selected,planning_s=.01,horizon_s=100)
    events=trace.operations
    for kind in ("RESOURCE_ACTIVATE","SD_LINK_ENABLE","SD_LINK_DISABLE"):
        objects=[op.object_id for op in events if op.operation_type==kind]
        assert len(objects)==len(set(objects))
    assert all(op.cost==0 for op in events if op.operation_type=="TASK_UNBIND"
               and op.object_id not in trace.damaged.available_nodes)
    assert all(op.cost==env.operation_costs[1] for op in events
               if op.operation_type=="TASK_UNBIND"
               and op.object_id in trace.damaged.available_nodes)


def test_m0_keeps_damaged_state_and_has_no_planning(env):
    trace=execute_plan(env,(Fault("D04",1),),None)
    assert trace.operations==() and trace.t_ps is None and trace.t_pe is None
    assert network_effectiveness(env,trace.final)==pytest.approx(
        network_effectiveness(env,trace.damaged))
