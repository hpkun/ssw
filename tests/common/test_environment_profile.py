from collections import Counter
from dataclasses import asdict, replace

import pytest

from ssw.models import ResourceNode, TargetNode
from ssw.experiments.common.case_study import GROUPS, case_parameters, generate_case
from ssw.experiments.common.environment import ACTIVATION_V2, case_environment


@pytest.mark.parametrize("scale", (68, 136, 204))
def test_case_profile_covers_every_generated_node(scale):
    case = generate_case(1001, scale)
    again = generate_case(1001, scale)
    profile = case.environment_profile
    assert case == again
    assert len(case.bundle.network.nodes) == scale
    assert len(profile.equipment_groups) == 12
    assert len(profile.target_groups) == 3
    assert profile.model_parameters == case_parameters(scale)
    names = dict(case.groups)
    counts = Counter(names.values())
    for node in case.bundle.network.nodes:
        if isinstance(node, ResourceNode):
            group = profile.equipment(names[node.node_id])
            assert node.node_type == group.node_type
            assert node.capacity == group.capacity
            assert node.activation_cost == ACTIVATION_V2[group.group_name]
        else:
            assert isinstance(node, TargetNode)
            assert case.target_profiles[node.node_id] == profile.target(names[node.node_id])
            assert node.task_weight == 1.0
    assert sum(counts.values()) == scale
    assert {item.max_task_delay for item in profile.target_groups} == {500, 800, 1200}
    assert {item.recovery_priority for item in profile.target_groups} == {1.0}
    assert len(asdict(profile)["equipment_groups"]) == 12


def test_legacy_cost_profile_preserves_seeded_topology_and_type_costs():
    old = generate_case(1001, 68, cost_profile="v1")
    new = generate_case(1001, 68)
    assert old.groups == new.groups
    assert old.bundle.network.allowed_edges == new.bundle.network.allowed_edges
    assert old.bundle.network.initial_edge_ids == new.bundle.network.initial_edge_ids
    assert old.bundle.initial_state.assignments == new.bundle.initial_state.assignments
    assert old.environment_profile.profile_version == "v1"
    assert new.environment_profile.profile_version == "v2"
    for node in old.bundle.network.nodes:
        if isinstance(node, ResourceNode):
            assert node.activation_cost == old.bundle.parameters.resource_costs(node.node_type)[0]


def test_environment_rejects_invalid_capacity_and_incomplete_groups():
    profile = case_environment(GROUPS, case_parameters(68), 68)
    with pytest.raises(ValueError):
        replace(profile.equipment_groups[0], capacity=0)
    with pytest.raises(ValueError):
        replace(profile, equipment_groups=profile.equipment_groups[:-1])
    with pytest.raises(ValueError):
        replace(profile.target_groups[0], max_task_delay=0)
