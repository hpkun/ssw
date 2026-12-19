from dataclasses import replace
from math import log1p

import pytest

from ssw.disturbances import FaultEvent, apply_fault, link_failure
from ssw.models import DirectedEdge, GeneratedNetwork, NetworkDefinition
from ssw.topology import edge_id
from ssw.experiments.algorithms import SearchProblem
from ssw.experiments.patching import (PatchConfig, build_patch_catalog,
                                      build_patch_zone, search_patching)
from ssw.experiments.recovery_executor import execute_recovery
from ssw.experiments.scenarios import CaseScenario

from test_chapter2_dynamic_costs import _repair_case


def _patch_case():
    network, state, old, new, spare_link, params = _repair_case()
    # The spare is in the original graph's one-hop neighborhood, even though
    # its alternative task links are not configured in the current assignment.
    bridge = DirectedEdge(edge_id("SS", old.resources[0], "S_new"),
                          old.resources[0], "S_new", "SS", 50, .8)
    network = NetworkDefinition(network.nodes, network.allowed_edges + (bridge,),
                                network.initial_edge_ids | {bridge.edge_id})
    state = replace(state, available_edges=state.available_edges | {bridge.edge_id})
    return network, state, old, new, spare_link, params


def test_patch_zone_intersects_hops_function_and_distance():
    network, initial, old, new, _, _ = _patch_case()
    damaged = apply_fault(network, initial,
                          FaultEvent("F", "NODE_FAILURE", old.resources[0], 1))
    zone = build_patch_zone(network, initial, damaged, ("T",),
                            PatchConfig(radius=1, max_distance=100))
    assert zone.centers == {old.resources[0]}
    assert "S_new" in zone.replacement_nodes
    assert zone.transformation[old.resources[0]]["S_new"] > 0
    assert old.resources[1] in zone.anchors["T"]
    catalog = build_patch_catalog(network, damaged, ("T",), zone)
    assert not catalog.sampled
    assert any(loop.node_ids == new.node_ids for loop in catalog.loops["T"])
    assert sum(catalog.counts.values()) == len(catalog.loops["T"])
    no_reach = build_patch_zone(network, initial, damaged, ("T",),
                                PatchConfig(radius=0, max_distance=100))
    assert "S_new" not in no_reach.replacement_nodes
    no_distance = build_patch_zone(network, initial, damaged, ("T",),
                                   PatchConfig(radius=1, max_distance=10))
    assert "S_new" not in no_distance.replacement_nodes


def test_patching_returns_reproducible_legal_pareto_plans_and_executor_accepts_them():
    network, initial, old, new, _, params = _patch_case()
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, initial, fault)
    config = PatchConfig(radius=1, max_distance=100, population_size=12,
                         generations=4, reference_points=8)
    result = search_patching(network, initial, damaged, ("T",), seed=42,
                             config=config)
    repeat = search_patching(network, initial, damaged, ("T",), seed=42,
                             config=config)
    assert result.solutions == repeat.solutions
    assert result.generation_front_sizes == repeat.generation_front_sizes
    assert result.evaluations == 60
    assert any(solution.task_recovery == 1 for solution in result.solutions)
    catalog = build_patch_catalog(network, damaged, ("T",), result.zone)
    problem = SearchProblem(network, damaged, ("T",), catalog)
    assert all(problem.check(solution.plan) for solution in result.solutions)
    assert all(not (a is not b and a.objectives != b.objectives
                    and all(x <= y for x, y in zip(a.objectives, b.objectives))
                    and any(x < y for x, y in zip(a.objectives, b.objectives)))
               for a in result.solutions for b in result.solutions)
    recovered = next(solution for solution in result.solutions
                     if solution.task_recovery == 1)
    loop = recovered.plan["T"]
    assert loop is not None
    edge_map = {edge.edge_id: edge for edge in network.allowed_edges}
    resource_map = {node.node_id: node for node in network.nodes
                    if node.node_type != "T"}
    expected_cost = sum(resource_map[rid].activation_cost for rid in loop.resources)
    expected_cost += sum(1 + .02 * log1p(edge_map[eid].distance)
                         for eid in loop.edge_ids)
    expected_delay = sum(5 + .02 * edge_map[eid].distance
                         for eid in loop.edge_ids)
    assert recovered.resource_cost == pytest.approx(expected_cost)
    assert recovered.task_delay == pytest.approx(expected_delay)
    bundle = GeneratedNetwork(network, initial, 42, 0, params)
    scenario = CaseScenario("B", (fault,), damaged, ("T",), 1.0, 0.0, 42)
    run = execute_recovery(bundle, scenario, recovered.plan, horizon=30)
    assert run.recovery_completed


def test_patch_handles_link_failure_and_explicit_task_delay_limit():
    network, initial, old, _, _, _ = _patch_case()
    damaged = apply_fault(network, initial, link_failure(old.edge_ids[1], time=1))
    zone = build_patch_zone(network, initial, damaged, ("T",),
                            PatchConfig(radius=1, max_distance=100))
    assert {old.resources[0], old.resources[1]} <= zone.centers
    assert "S_new" in zone.replacement_nodes
    result = search_patching(network, initial, damaged, ("T",), seed=2,
                             config=PatchConfig(radius=1, max_distance=100,
                                                population_size=6, generations=1,
                                                max_task_delay=1))
    assert len(result.solutions) == 1
    assert result.solutions[0].task_recovery == 0
