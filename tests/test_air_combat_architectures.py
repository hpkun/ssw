from collections import Counter
from math import dist
from time import perf_counter

import pytest

from ssw.air_combat import (ARCH_VARIANTS, generate_air_combat_architectures,
                            generate_disturbance, generate_multi_wave_disturbances,
                            verify_equal_budget)
from ssw.topology import build_topology
from ssw.validation import validate_assignments


@pytest.mark.parametrize("size", (100, 500))
def test_four_architectures_share_exact_budget(size):
    bundles = generate_air_combat_architectures(size, seed=42)
    assert tuple(b.name for b in bundles) == ARCH_VARIANTS
    verify_equal_budget(bundles)
    groups = size // 10
    for bundle in bundles:
        network = bundle.network
        assert (len(network.nodes), len(network.resources), len(network.targets),
                len(network.links)) == (size, 3 * size, 8 * groups, 6 * size)
        assert Counter(r.resource_type for r in network.resources) == {
            "S": size, "D": size, "I": size}
        assert tuple(sum(r.capacity for r in network.resources if r.resource_type == kind)
                     for kind in ("S", "D", "I")) == (14 * groups, 15 * groups, 14 * groups)
        assert validate_assignments(network, bundle.initial_assignments).all_targets_satisfied
        nodes = {n.node_id: n for n in network.nodes}
        assert all(dist(nodes[l.source].position, nodes[l.target].position)
                   <= nodes[l.source].comm_radius_km for l in network.links)
        assert set(Counter(l.source for l in network.links).values()) == {6}
        cross = Counter(l.source for l in network.links
                        if nodes[l.source].group_id != nodes[l.target].group_id)
        if bundle.name in ARCH_VARIANTS[:2]:
            assert max(cross.values(), default=0) <= 1
        else:
            assert min(cross.get(node.node_id, 0) for node in network.nodes) >= 2
    assert bundles[0].network.resources == bundles[2].network.resources
    assert bundles[1].network.resources == bundles[3].network.resources


def test_architecture_generator_is_deterministic():
    a = generate_air_combat_architectures(100, seed=9)
    b = generate_air_combat_architectures(100, seed=9)
    assert a == b


def test_disturbance_families_and_multiwave():
    network = generate_air_combat_architectures(100)[0].network
    assert len(generate_disturbance(network, "random_node", intensity=.1).failed_nodes) == 10
    hubs = generate_disturbance(network, "hub_targeted", intensity=.1)
    assert hubs.failed_nodes
    assert generate_disturbance(network, "area_jamming", radius_km=40).failed_links
    assert generate_disturbance(network, "area_destruction", radius_km=40).failed_nodes
    waves = generate_multi_wave_disturbances(network, (1, 3),
                                             ("random_node", "hub_targeted"),
                                             horizon=10, settle_window=3, seed=8)
    assert len(waves) == 2 and waves[0].time < waves[1].time
    assert not set(waves[0].disturbance.failed_nodes) & set(waves[1].disturbance.failed_nodes)
    with pytest.raises(ValueError):
        generate_multi_wave_disturbances(network, (1, 9),
                                         ("random_node", "hub_targeted"),
                                         horizon=10, settle_window=3)


def test_cached_500_target_chain_counts_are_fast():
    network = generate_air_combat_architectures(500)[0].network
    topology = build_topology(network)
    start = perf_counter()
    counts = topology.candidate_chain_counts()
    elapsed = perf_counter() - start
    assert len(counts) == 400 and min(counts.values()) > 0
    assert elapsed < .005
