import pytest

from ssw.disturbances import apply_faults
from ssw.effectiveness import network_effectiveness,task_effectiveness
from ssw.models import Fault


def test_initial_task_and_weighted_network_effectiveness_hand_check(env):
    nodes=env.node_map()
    path=env.initial_state.assignment_map()["T01"]
    expected=nodes[path.sensor].capability*nodes[path.decision].capability*nodes[path.interceptor].capability
    assert task_effectiveness(env,env.initial_state,"T01")==pytest.approx(expected)
    weighted=sum(task.weight*task_effectiveness(env,env.initial_state,task.task_id)
                 for task in env.tasks)/sum(task.weight for task in env.tasks)
    assert network_effectiveness(env,env.initial_state)==pytest.approx(weighted)
    damaged=apply_faults(env,env.initial_state,(Fault(path.sensor,1),))
    assert task_effectiveness(env,damaged,"T01")==0
