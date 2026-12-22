from dataclasses import replace

from ssw.constraints import validate_configuration
from ssw.disturbances import apply_faults
from ssw.models import Fault, TaskPath


def test_capacity_is_joint_across_tasks(env):
    state=env.initial_state
    assignments=state.assignment_map()
    for tid in ("T01","T02","T03","T04"):
        old=assignments[tid]
        assignments[tid]=TaskPath(tid,old.sensor,"D04",old.interceptor)
    check=validate_configuration(env,replace(state,assignments=tuple(sorted(assignments.items()))))
    assert not check.valid and any("capacity" in reason for reason in check.reasons)


def test_failed_resource_invalidates_old_configuration(env):
    damaged=apply_faults(env,env.initial_state,(Fault("D04",1),))
    assert not validate_configuration(env,damaged).valid
