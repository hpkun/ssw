from ssw.experiments.case_study import generate_case
from ssw.experiments.patching_scenarios import make_di_scenario
from ssw.experiments.patching import PatchConfig, build_patch_catalog, build_patch_zone
from ssw.models import INFO_RELATIONS


def test_di_scenario_is_repeatable_and_fails_configured_incident_edges_first():
    case = generate_case(1001)
    network, initial = case.bundle.network, case.bundle.initial_state
    first = make_di_scenario(network, initial, seed=901)
    second = make_di_scenario(network, initial, seed=901)
    assert first == second
    assert first.case.p0 > first.case.pd
    assert first.case.affected
    node_types = {node.node_id: node.node_type for node in network.nodes}
    assert tuple(node_types[nid] for nid in first.failed_nodes) == ("D", "I")
    assert all(fault.time == 1 for fault in first.case.faults)
    assert len({fault.object_id for fault in first.case.faults}) == len(first.case.faults)
    edge_map = {edge.edge_id: edge for edge in network.allowed_edges}
    for eid in first.failed_edges:
        edge = edge_map[eid]
        assert edge.source in first.failed_nodes or edge.target in first.failed_nodes
        assert (eid in initial.configured_info_edges if edge.relation in INFO_RELATIONS
                else any(eid in loop.edge_ids for _, loop in initial.assignments if loop))
    assert all(fault.fault_type == "LINK_FAILURE"
               for fault in first.case.faults[:-2])
    assert all(fault.fault_type == "NODE_FAILURE"
               for fault in first.case.faults[-2:])


def test_local_di_case_can_enumerate_all_seven_cl_types():
    case = generate_case(1001)
    network, initial = case.bundle.network, case.bundle.initial_state
    scenario = make_di_scenario(network, initial, seed=901)
    zone = build_patch_zone(network, initial, scenario.case.damaged_state,
                            scenario.case.affected, PatchConfig(radius=2))
    catalog = build_patch_catalog(network, scenario.case.damaged_state,
                                  scenario.case.affected, zone)
    assert {kind for (_, kind), count in catalog.counts.items() if count > 0} == {
        "CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7"}
    assert not catalog.sampled
