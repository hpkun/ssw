from dataclasses import replace
from math import log1p

import pytest

from ssw.disturbances import FaultEvent, apply_fault, link_failure
from ssw.models import (CombatLoop, DirectedEdge, GeneratedNetwork,
                        NetworkDefinition, NetworkState, ResourceNode, TargetNode)
from ssw.topology import edge_id
from ssw.experiments.common.candidate_catalog import CandidateCatalog
from ssw.experiments.common.plan_executor import execute_plan
from ssw.experiments.reconstruction_algorithm.problem import PatchingProblem
from ssw.experiments.reconstruction_algorithm.patching import (PatchConfig, build_patch_catalog,
                                      build_patch_zone, prepare_patching, search_patching,
                                      _guidance_score)
from ssw.experiments.reconstruction_algorithm.problem import path_delay

from test_chapter2_dynamic_costs import _repair_case
from repair_order_fixture import capacity_conflict_case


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


def test_patching_repair_order_and_task_priorities_are_independent_of_p_weights():
    network, state, catalog, new1, new2 = capacity_conflict_case()
    proposed = {"T1": new1, "T2": new2}
    first = PatchingProblem(network, state, ("T1", "T2"), catalog)
    assert first.repair(proposed) == {"T1": new1, "T2": None}
    assert first.task_priorities == {"T1": 1.0, "T2": 1.0}
    assert first.value({"T1": None, "T2": new2}) > first.value(
        {"T1": new1, "T2": None})
    second = PatchingProblem(network, state, ("T2", "T1"), catalog)
    assert second.repair(proposed) == {"T2": new2, "T1": None}
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    assert first.patch_objectives({"T1": new1, "T2": None}, PatchConfig(),
                                  edges)[0] == 1.0
    weighted = PatchingProblem(network, state, ("T1", "T2"), catalog,
                               {"T1": 2.5, "T2": 1.0})
    assert weighted.patch_objectives({"T1": new1, "T2": None}, PatchConfig(),
                                     edges)[0] == 2.5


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
    problem = PatchingProblem(network, damaged, ("T",), catalog)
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
    run = execute_plan(bundle, (fault,), damaged, ("T",),
                       recovered.plan, horizon=30)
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


def test_target_deadline_filters_with_same_delay_as_pareto_objective():
    network, initial, old, _, _, _ = _patch_case()
    damaged = apply_fault(network, initial,
                          FaultEvent("F", "NODE_FAILURE", old.resources[0], 1))
    config = PatchConfig(radius=1, max_distance=100)
    unlimited = prepare_patching(network, initial, damaged, ("T",), config,
                                 target_deadlines={"T": None})
    assert unlimited.options["T"]
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    threshold = min(path_delay(loop, config, edges) for loop in unlimited.options["T"])
    limited = prepare_patching(network, initial, damaged, ("T",), config,
                               target_deadlines={"T": threshold})
    assert limited.options["T"]
    assert all(path_delay(loop, config, edges) <= threshold
               for loop in limited.options["T"])
    rejected = prepare_patching(network, initial, damaged, ("T",), config,
                                target_deadlines={"T": threshold / 2})
    assert not rejected.options["T"]
    with pytest.raises(ValueError):
        prepare_patching(network, initial, damaged, ("T",), config,
                         target_deadlines={"T": float("nan")})


def test_guidance_matches_resource_types_across_cl_template_changes():
    network, initial, old, _, _, _ = _patch_case()
    damaged = apply_fault(network, initial,
                          FaultEvent("F", "NODE_FAILURE", old.resources[0], 1))
    zone = build_patch_zone(network, initial, damaged, ("T",),
                            PatchConfig(radius=1, max_distance=100))
    expanded = CombatLoop("expanded", "T", "CL2",
                          ("T", "S_new", "S_extra", old.resources[1],
                           old.resources[2], "T"), ("e1", "e2", "e3", "e4", "e5"))
    assert _guidance_score(old, expanded, zone, damaged) > 2


def test_none_releases_old_bindings_with_core_unbind_costs():
    network, initial, old, _, _, params = _patch_case()
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, initial, fault)
    zone = build_patch_zone(network, initial, damaged, ("T",),
                            PatchConfig(radius=1, max_distance=100))
    problem = PatchingProblem(network, damaged, ("T",),
                            build_patch_catalog(network, damaged, ("T",), zone))
    assert problem.available_usage() == {}
    assert problem.repair({"T": None}) == {"T": None}
    assert problem.check({"T": None})
    bundle = GeneratedNetwork(network, initial, 7, 0, params)
    run = execute_plan(bundle, (fault,), damaged, ("T",), {"T": None},
                       horizon=30)
    assert run.trace.final_state.assigned_loop("T") is None
    unbinds = [event for event in run.trace.operations
               if event.operation_type == "TASK_UNBIND"]
    assert len(unbinds) == len(old.resources)
    resource_map = {node.node_id: node for node in network.nodes
                    if isinstance(node, ResourceNode)}
    assert all(event.duration == params.assignment_duration for event in unbinds)
    assert {event.resource_id: event.cost for event in unbinds} == {
        rid: (0.0 if rid not in damaged.available_nodes
              else resource_map[rid].unbind_cost) for rid in old.resources}


def test_all_affected_old_bindings_are_released_before_capacity_assignment():
    nodes = (TargetNode("T1", (0, 0)), TargetNode("T2", (0, 0)),
             ResourceNode("S1", "S", (0, 0), .8, 100, 1, 2, 1, 1.5),
             ResourceNode("S2", "S", (0, 0), .8, 100, 1, 2, 1, 1.5),
             ResourceNode("D1", "D", (0, 0), .8, 100, 2, 4, 2, 3, 100),
             ResourceNode("D2", "D", (0, 0), .8, 100, 2, 4, 2, 3, 100),
             ResourceNode("I1", "I", (0, 0), .8, 100, 1, 3, 1.5, 2.25),
             ResourceNode("I2", "I", (0, 0), .8, 100, 1, 3, 1.5, 2.25))
    paths = (("T1", "S1", "D1", "I1", "T1"),
             ("T2", "S2", "D1", "I2", "T2"),
             ("T1", "S2", "D2", "I1", "T1"))
    edges = {}
    for path in paths:
        for relation, source, target in zip(("TS", "SD", "DI", "IT"),
                                            path, path[1:]):
            eid = edge_id(relation, source, target)
            edges[eid] = DirectedEdge(eid, source, target, relation, 0,
                                      None if relation in ("TS", "IT") else 1.0)
    loops = []
    for path in paths:
        edge_ids = tuple(edge_id(relation, source, target)
                         for relation, source, target in zip(
                             ("TS", "SD", "DI", "IT"), path, path[1:]))
        loops.append(CombatLoop("CL1:" + ":".join(path), path[0],
                                "CL1", path, edge_ids))
    old1, old2, new1 = loops
    initial_edge_ids = frozenset((*old1.edge_ids, *old2.edge_ids))
    network = NetworkDefinition(nodes, tuple(edges.values()), initial_edge_ids)
    initial = NetworkState(0, frozenset(node.node_id for node in nodes),
                           frozenset((*old1.resources, *old2.resources)),
                           frozenset(eid for eid in initial_edge_ids
                                     if edges[eid].relation not in ("TS", "IT")),
                           frozenset(edges), (("T1", old1), ("T2", old2)))
    fault = FaultEvent("F", "NODE_FAILURE", "D1", 1)
    damaged = apply_fault(network, initial, fault)
    catalog = CandidateCatalog({"T1": (new1,), "T2": ()}, {}, False, None)
    problem = PatchingProblem(network, damaged, ("T1", "T2"), catalog)
    assert problem.available_usage() == {}
    plan = problem.repair({"T1": new1, "T2": None})
    assert plan == {"T1": new1, "T2": None}
    assert problem.check(plan)
    from ssw.effectiveness import evaluate_network
    p0 = evaluate_network(network, initial).network_effectiveness
    pd = evaluate_network(network, damaged).network_effectiveness
    from ssw.parameters import ModelParameters
    run = execute_plan(GeneratedNetwork(network, initial, 1, 0,
                                        ModelParameters()), (fault,), damaged,
                       ("T1", "T2"), plan, horizon=30)
    assert run.trace.final_state.assigned_loop("T1") == new1
    assert run.trace.final_state.assigned_loop("T2") is None
    assert run.trace.final_state.active_bindings() == frozenset(
        ("T1", rid) for rid in new1.resources)
