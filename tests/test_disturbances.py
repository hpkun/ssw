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


@pytest.mark.parametrize("node_id", ["S01", "D04", "I01"])
def test_node_failure_passively_removes_only_incident_sd_links(env,node_id):
    damaged=apply_faults(env,env.initial_state,(Fault(node_id,1),))
    incident={edge.edge_id for edge in env.edges if edge.relation=="SD"
              and node_id in (edge.source,edge.target)}
    assert incident.isdisjoint(damaged.available_edges)
    assert incident.isdisjoint(damaged.active_edges)
    assert (env.initial_state.available_edges-damaged.available_edges)==incident


def test_explicit_and_compound_sd_failure_remove_active_links(env):
    edge=next(edge for edge in env.edges if edge.relation=="SD"
              and edge.edge_id in env.initial_state.active_edges)
    single=apply_faults(env,env.initial_state,(Fault(edge.edge_id,1),))
    assert edge.edge_id not in single.available_edges|single.active_edges
    node=next(node for node in env.nodes if node.kind=="D"
              and node.node_id!=edge.target)
    compound=apply_faults(env,env.initial_state,
                          (Fault(node.node_id,1),Fault(edge.edge_id,1)))
    assert edge.edge_id not in compound.available_edges|compound.active_edges
