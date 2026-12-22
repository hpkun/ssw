from dataclasses import FrozenInstanceError, replace
from math import isclose

import pytest

from ssw.loops import loop_is_candidate, search_loops
from ssw.models import (CombatLoop, DirectedEdge, LOOP_TEMPLATES, NetworkDefinition,
                        NetworkState, RELATION_TYPES, ResourceNode, TargetNode)
from ssw.parameters import ModelParameters
from ssw.topology import (candidate_edges, edge_id, edge_status,
                          effective_edge_ids, sample_initial_edges)
from ssw.validation import validate_configuration


def _resource(name: str, kind: str, x: float = 0, capacity: int = 2) -> ResourceNode:
    return ResourceNode(name, kind, (x, 0), .8, 100, capacity, 2, 1, 1.5,
                        100 if kind == "D" else None)


def _template_network(kind: str) -> tuple[NetworkDefinition, CombatLoop, NetworkState]:
    types = LOOP_TEMPLATES[kind]
    names = ("T",) + tuple(f"{part}{index}" for index, part in enumerate(types[1:-1], 1)) + ("T",)
    nodes = (TargetNode("T", (0, 0)),) + tuple(
        _resource(name, part) for name, part in zip(names[1:-1], types[1:-1]))
    relations = {pair: relation for relation, pair in RELATION_TYPES.items()}
    edges = tuple(DirectedEdge(edge_id(relations[a, b], left, right), left, right,
                               relations[a, b], 0, 1.0 if relations[a, b] not in ("TS", "IT") else None)
                  for a, b, left, right in zip(types, types[1:], names, names[1:]))
    network = NetworkDefinition(nodes, edges, frozenset(e.edge_id for e in edges))
    loop = CombatLoop(f"{kind}:{':'.join(names)}", "T", kind, names,
                      tuple(e.edge_id for e in edges))
    state = NetworkState(0, frozenset(n.node_id for n in nodes), frozenset(loop.resources),
                         frozenset(e.edge_id for e in edges if e.relation not in ("TS", "IT")),
                         frozenset(e.edge_id for e in edges), (("T", loop),))
    return network, loop, state


@pytest.mark.parametrize("kind", tuple(LOOP_TEMPLATES))
def test_each_loop_template_is_found_and_operational(kind):
    network, loop, state = _template_network(kind)
    found = search_loops(network, "T", (kind,), source="initial")
    assert loop in found.loops and not found.truncated
    assert validate_configuration(network, state, require_complete=True).all_targets_operational
    cut = NetworkDefinition(network.nodes, network.allowed_edges,
                            network.initial_edge_ids - {loop.edge_ids[1]})
    assert loop in search_loops(cut, "T", (kind,), source="candidate").loops
    assert loop not in search_loops(cut, "T", (kind,), source="initial").loops
    assert search_loops(network, "T", (kind,), max_results=0).truncated


def test_wrong_direction_type_and_repeated_resource_are_rejected():
    network, loop, state = _template_network("CL2")
    reverse = replace(network.allowed_edges[2], source=network.allowed_edges[2].target,
                      target=network.allowed_edges[2].source)
    with pytest.raises(ValueError):
        NetworkDefinition(network.nodes,
                          (*network.allowed_edges[:2], reverse, *network.allowed_edges[3:]),
                          network.initial_edge_ids)
    wrong = replace(loop, edge_ids=(loop.edge_ids[0], loop.edge_ids[0], *loop.edge_ids[2:]))
    assert not loop_is_candidate(network, wrong)
    with pytest.raises(ValueError):
        CombatLoop("repeated", "T", "CL2", ("T", "S1", "S1", "D3", "I4", "T"),
                   loop.edge_ids)


@pytest.mark.parametrize("kind", tuple(LOOP_TEMPLATES))
def test_each_template_rejects_wrong_edge_and_duplicate_internal_node(kind):
    network, loop, _ = _template_network(kind)
    bad_edges = replace(loop, edge_ids=(loop.edge_ids[1], *loop.edge_ids[1:]))
    assert not loop_is_candidate(network, bad_edges)
    repeated = list(loop.node_ids)
    repeated[2] = repeated[1]
    with pytest.raises(ValueError):
        CombatLoop("duplicate", "T", kind, tuple(repeated), loop.edge_ids)
    first = network.allowed_edges[0]
    reversed_first = replace(first, source=first.target, target=first.source)
    with pytest.raises(ValueError):
        NetworkDefinition(network.nodes,
                          (reversed_first, *network.allowed_edges[1:]),
                          network.initial_edge_ids)


def test_node_domains_and_unique_ids():
    with pytest.raises(ValueError):
        _resource("S", "S", capacity=0)
    with pytest.raises(ValueError):
        replace(_resource("S", "S"), capability=1.1)
    with pytest.raises(ValueError):
        TargetNode("T", (0, 0), task_weight=0)
    with pytest.raises(ValueError):
        NetworkDefinition((_resource("S", "S"), _resource("S", "D")), (), frozenset())
    with pytest.raises(FrozenInstanceError):
        _resource("S", "S").capacity = 4


def test_duplicate_relation_endpoint_pair_is_rejected_even_with_a_new_edge_id():
    network, _, _ = _template_network("CL1")
    duplicate = replace(network.allowed_edges[0], edge_id="another-id")
    with pytest.raises(ValueError, match="duplicate"):
        NetworkDefinition(network.nodes, network.allowed_edges + (duplicate,),
                          network.initial_edge_ids)


def test_candidate_space_probability_and_reliability_are_separate():
    params = ModelParameters()
    nodes = (TargetNode("T", (0, 0)), _resource("S", "S", 0),
             _resource("D", "D", 75), _resource("I", "I", 250))
    edges = candidate_edges(nodes, params)
    sd = next(e for e in edges if e.relation == "SD")
    assert isclose(sd.reliability, 1 / (1 + (75 / params.relation("SD").characteristic_distance) ** 2))
    assert params.relation("SD").characteristic_distance != params.relation("SD").max_distance
    assert not any(e.relation == "DI" for e in edges)  # 175 km exceeds both limits


def test_zero_probability_never_selects_a_candidate_even_at_random_zero():
    network, _, _ = _template_network("CL1")
    params = ModelParameters(relations=tuple(replace(spec, probability=0)
                                             for spec in ModelParameters().relations))

    class ZeroRandom:
        def random(self) -> float:
            return 0.0

    assert sample_initial_edges(network.allowed_edges, params, ZeroRandom()) == frozenset()


def test_binding_edge_status_follows_assignment_but_info_edge_has_independent_health():
    network, loop, state = _template_network("CL1")
    ts, sd = loop.edge_ids[:2]
    assert edge_status(network, state, ts) == (1, 1, 1)
    broken = replace(state, available_edges=state.available_edges - {sd})
    assert edge_status(network, broken, sd) == (1, 0, 0)
    assert validate_configuration(network, broken).is_legal
    assert not validate_configuration(network, broken).target_operational["T"]
    unbound = replace(state, assignments=(("T", None),))
    assert edge_status(network, unbound, ts) == (0, 1, 0)
    assert ts not in effective_edge_ids(network, unbound)


def test_target_nodes_are_fixed_available_in_all_legal_states():
    network, _, state = _template_network("CL1")
    invalid = replace(state, available_nodes=state.available_nodes - {"T"})
    assert not validate_configuration(network, invalid).is_legal
