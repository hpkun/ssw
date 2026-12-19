from collections import Counter
from dataclasses import replace

import pytest

from ssw.generator import _attempt_rng, _initial_assignment, generate_network
from ssw.models import CombatLoop, DirectedEdge, NetworkDefinition, NetworkState, TargetNode
from ssw.parameters import ModelParameters
from ssw.topology import edge_id, relation_counts
from ssw.validation import validate_configuration

from test_chapter2_models_topology_loops import _resource, _template_network


def test_68_node_generation_is_complete_and_reproducible():
    a = generate_network(42)
    b = generate_network(42)
    assert a == b
    assert Counter(n.node_type for n in a.network.nodes) == {
        "S": 27, "D": 13, "I": 18, "T": 10}
    assert len(a.network.nodes) == 68
    assert a.network.initial_edge_ids <= {edge.edge_id for edge in a.network.allowed_edges}
    assert all(loop is not None and loop.loop_type == "CL1"
               for _, loop in a.initial_state.assignments)
    check = validate_configuration(a.network, a.initial_state, require_complete=True)
    assert check.is_legal and check.all_targets_operational
    assert sum(relation_counts(a.network.allowed_edges).values()) == len(a.network.allowed_edges)
    assert sum(relation_counts(a.network.initial_edge_ids).values()) == len(a.network.initial_edge_ids)


def test_retry_seed_is_distinct_from_the_next_requested_seed():
    assert _attempt_rng(42, 0).getstate() != _attempt_rng(42, 1).getstate()
    assert _attempt_rng(42, 1).getstate() != _attempt_rng(43, 0).getstate()
    assert _attempt_rng(42, 1).getstate() == _attempt_rng(42, 1).getstate()


def test_generation_fails_explicitly_without_sampling_any_edges():
    params = ModelParameters()
    params = replace(params, relations=tuple(replace(r, probability=0) for r in params.relations),
                     max_attempts=2)
    with pytest.raises(RuntimeError, match="no unselected edges were inserted"):
        generate_network(7, params)


def test_initial_assignment_can_use_a_cl1_after_the_former_400_candidate_cutoff():
    sensors = tuple(_resource(f"S{index:03d}", "S", capacity=1)
                    for index in range(1, 402))
    nodes = ((TargetNode("T1", (0, 0)), TargetNode("T2", (0, 0)))
             + sensors + (_resource("D1", "D", capacity=1),
                          _resource("D2", "D", capacity=1),
                          _resource("I1", "I", capacity=2)))

    def edge(relation, source, target):
        return DirectedEdge(edge_id(relation, source, target), source, target,
                            relation, 0, 1.0 if relation in ("SD", "DI") else None)

    edges = []
    for index in range(1, 402):
        sid = f"S{index:03d}"
        edges.append(edge("TS", "T1", sid))
        edges.append(edge("SD", sid, "D1" if index <= 400 else "D2"))
    edges.extend((edge("TS", "T2", "S001"), edge("DI", "D1", "I1"),
                  edge("DI", "D2", "I1"), edge("IT", "I1", "T1"),
                  edge("IT", "I1", "T2")))
    network = NetworkDefinition(nodes, tuple(edges),
                                frozenset(item.edge_id for item in edges))
    params = ModelParameters(initial_search_budget=1000)
    assignments, reason = _initial_assignment(network, params)
    assert reason == "complete"
    assert assignments is not None
    assert dict(assignments)["T1"].resources[:2] == ("S401", "D2")
    limited, reason = _initial_assignment(network,
                                          replace(params, initial_search_budget=1))
    assert limited is None and "search budget 1 exhausted" in reason
    assert "target=" in reason and "examined=1" in reason and "backtracks=" in reason


def test_generator_does_not_resample_when_assignment_budget_is_exhausted():
    params = ModelParameters(initial_search_budget=1, max_attempts=20)
    with pytest.raises(RuntimeError, match="seed=42, attempt=0: CL1 assignment search budget"):
        generate_network(42, params)


def test_two_targets_share_resource_up_to_capacity():
    base, loop, state = _template_network("CL1")
    target2 = TargetNode("T2", (0, 0))
    ts = DirectedEdge(edge_id("TS", "T2", loop.node_ids[1]), "T2", loop.node_ids[1],
                      "TS", 0, None)
    it = DirectedEdge(edge_id("IT", loop.node_ids[-2], "T2"), loop.node_ids[-2], "T2",
                      "IT", 0, None)
    network = NetworkDefinition(base.nodes + (target2,), base.allowed_edges + (ts, it),
                                base.initial_edge_ids | {ts.edge_id, it.edge_id})
    second = CombatLoop("second", "T2", "CL1",
                        ("T2", *loop.resources, "T2"),
                        (ts.edge_id, *loop.edge_ids[1:-1], it.edge_id))
    state = replace(state, assignments=(("T", loop), ("T2", second)),
                    available_nodes=state.available_nodes | {"T2"},
                    available_edges=state.available_edges | {ts.edge_id, it.edge_id})
    check = validate_configuration(network, state, require_complete=True)
    assert check.is_legal and check.all_targets_operational
    assert set(check.resource_usage.values()) == {2}
    limited = NetworkDefinition(tuple(replace(n, capacity=1) if n.node_type != "T" else n
                                      for n in network.nodes), network.allowed_edges,
                                network.initial_edge_ids)
    assert not validate_configuration(limited, state).is_legal


def test_unconfigured_task_is_explicit_none():
    network, loop, state = _template_network("CL1")
    empty = replace(state, assignments=(("T", None),))
    check = validate_configuration(network, empty)
    assert check.is_legal and not check.all_targets_operational
    assert not validate_configuration(network, empty, require_complete=True).is_legal
