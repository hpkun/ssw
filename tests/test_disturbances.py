import pytest

from ssw.disturbances import apply_faults
from ssw.experiments.scenarios import SCENARIOS, sample_faults
from ssw.models import Fault


@pytest.mark.parametrize("scenario",SCENARIOS)
def test_scenario_faults_are_deterministic_and_valid(env,scenario):
    faults=sample_faults(env,scenario,1001)
    assert faults==sample_faults(env,scenario,1001)
    damaged=apply_faults(env,env.initial_state,faults)
    assert damaged!=env.initial_state
    if scenario=="COMPOUND":
        edge=env.edge_map()[faults[1].object_id]
        assert faults[0].object_id not in (edge.source,edge.target)


def test_target_duplicate_and_dependent_faults_are_rejected(env):
    with pytest.raises(ValueError,match="target"):
        apply_faults(env,env.initial_state,(Fault("T01",1),))
    with pytest.raises(ValueError,match="duplicate"):
        apply_faults(env,env.initial_state,(Fault("D04",1),Fault("D04",1)))
    edge=next(item for item in env.edges if item.relation=="SD"
              and item.edge_id in env.initial_state.active_edges)
    with pytest.raises(ValueError,match="independent"):
        apply_faults(env,env.initial_state,(Fault(edge.target,1),Fault(edge.edge_id,1)))
