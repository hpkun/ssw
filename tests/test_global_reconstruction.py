from dataclasses import replace

import pytest

from ssw.constraints import validate_configuration
from ssw.disturbances import affected_tasks, apply_faults
from ssw.models import Fault
from ssw.paths import enumerate_task_paths
from ssw.reconstruction.plans import GlobalPlan, proposed_state, valid_baseline
from ssw.reconstruction.strategies import NAMES, plan, plan_with_diagnostics
from ssw.simulation import execute_plan


def test_global_plan_requires_all_tasks(env):
    with pytest.raises(ValueError, match="every task"):
        GlobalPlan.from_mapping(env, {"T01":None})


def test_unaffected_task_can_move_under_joint_plan(env):
    faults=(Fault("D04",1),)
    damaged=apply_faults(env,env.initial_state,faults)
    affected=set(affected_tasks(env,env.initial_state,damaged))
    baseline=valid_baseline(env,damaged)
    found=None
    for task in env.tasks:
        if task.task_id in affected:
            continue
        for path in enumerate_task_paths(env,task.task_id,damaged):
            if path==baseline.assignment_map()[task.task_id]:
                continue
            candidate=GlobalPlan.from_mapping(env,{**baseline.assignment_map(),task.task_id:path})
            if validate_configuration(env,proposed_state(env,damaged,candidate)).valid:
                found=(task.task_id,candidate)
                break
        if found:
            break
    assert found is not None
    tid,candidate=found
    assert tid not in affected
    trace=execute_plan(env,faults,candidate,planning_s=.5)
    assert trace.completed
    assert trace.final.assignment_map()[tid]==candidate.assignment_map()[tid]


def test_illegal_capacity_plan_rejected_as_whole(env):
    faults=(Fault("D04",1),)
    damaged=apply_faults(env,env.initial_state,faults)
    assignments=valid_baseline(env,damaged).assignment_map()
    for tid in ("T01","T02","T03","T04"):
        old=env.initial_state.assignment_map()[tid]
        assignments[tid]=replace(old,decision="D01")
    candidate=GlobalPlan.from_mapping(env,assignments)
    assert not validate_configuration(env,proposed_state(env,damaged,candidate)).valid
    with pytest.raises(ValueError,match="illegal complete GlobalPlan"):
        execute_plan(env,faults,candidate,planning_s=.1)


@pytest.mark.parametrize("name",NAMES[1:])
def test_strategy_returns_complete_legal_deterministic_global_plan(env,name):
    damaged=apply_faults(env,env.initial_state,(Fault("D04",1),))
    first=plan(env,damaged,name,seed=42,budget=20)
    assert first==plan(env,damaged,name,seed=42,budget=20)
    assert len(first.assignments)==len(env.tasks)
    assert validate_configuration(env,proposed_state(env,damaged,first)).valid


def test_greedy_budget_reaches_all_tasks_and_is_repeatable(env):
    damaged=apply_faults(env,env.initial_state,(Fault("D04",1),))
    first,diagnostics=plan_with_diagnostics(env,damaged,"Greedy",seed=42,budget=12)
    second,repeat=plan_with_diagnostics(env,damaged,"Greedy",seed=42,budget=12)
    assert first==second and diagnostics==repeat
    assert diagnostics["total_evaluations"]==12
    assert set(diagnostics["greedy_task_checks"])==set(env.task_map())
    assert set(diagnostics["greedy_task_checks"].values())=={1}
    assert validate_configuration(env,proposed_state(env,damaged,first)).valid


@pytest.mark.parametrize("name",NAMES[1:])
def test_search_diagnostics_respect_budget(env,name):
    damaged=apply_faults(env,env.initial_state,(Fault("D04",1),))
    _,diagnostics=plan_with_diagnostics(env,damaged,name,seed=7,budget=25)
    assert 0<=diagnostics["total_evaluations"]<=25
