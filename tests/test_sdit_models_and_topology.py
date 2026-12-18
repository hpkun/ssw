from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from ssw.models import (ChainAssignment, DirectedLink, Disturbance,
                        FunctionalResource, KillWebNetwork, PlatformNode, Target)
from ssw.scenarios import bottleneck_relocation_scenario
from ssw.topology import build_topology
from ssw.validation import validate_assignments


def test_entities_validate_and_are_immutable():
    with pytest.raises(ValueError):
        FunctionalResource("r", "n", "S", capacity=0)
    with pytest.raises(ValueError):
        DirectedLink("n", "n")
    with pytest.raises(ValueError):
        Target("t", weight=0)
    node = PlatformNode("n")
    with pytest.raises(FrozenInstanceError):
        node.alive = False


def test_cascade_failure_and_partial_configuration():
    case = bottleneck_relocation_scenario()
    partial = (case.initial_assignments[0],)
    check = validate_assignments(case.network, partial)
    assert check.is_legal and not check.all_targets_satisfied
    assert check.target_satisfied == {"K": 1, "J": 0}
    damaged = case.network.apply_disturbance(Disturbance(failed_nodes=("D0",)))
    assert not validate_assignments(damaged, partial).is_legal
    assert not build_topology(damaged).B_SD[:, 0].any()


def test_directed_single_hop_and_cohost():
    nodes = (PlatformNode("a"), PlatformNode("b"))
    resources = (FunctionalResource("s", "a", "S"),
                 FunctionalResource("d", "a", "D"),
                 FunctionalResource("i", "b", "I"))
    target = (Target("t"),)
    wrong = KillWebNetwork(nodes, resources, (DirectedLink("b", "a"),), target)
    assert build_topology(wrong).B_SD[0, 0] == 1
    assert build_topology(wrong).B_DI[0, 0] == 0
    right = KillWebNetwork(nodes, resources, (DirectedLink("a", "b"),), target)
    assert validate_assignments(right, (ChainAssignment("t", "s", "d", "i"),)).is_legal


def test_bridge_counts_equal_explicit_matrix_and_enumeration():
    case = bottleneck_relocation_scenario()
    topology = build_topology(case.network)
    full = topology.B_TS @ topology.B_SD @ topology.B_DI @ topology.B_IT
    for tid, count in topology.candidate_chain_counts().items():
        k = topology.target_index[tid]
        brute = sum(topology.closed(tid, s, d, i)
                    for s in topology.s_ids for d in topology.d_ids for i in topology.i_ids)
        assert count == full[k, k] == brute
    for matrix in (topology.B_TS, topology.B_SD, topology.B_DI, topology.B_IT):
        assert matrix.dtype in (np.int32, np.int64)
        with pytest.raises(ValueError):
            matrix.flat[0] = 0


def test_global_capacity_and_duplicate_target():
    case = bottleneck_relocation_scenario()
    a = case.initial_assignments[0]
    assert not validate_assignments(case.network, (a, a)).is_legal
    over = (ChainAssignment("K", "S_K", "D_1", "I_K"), case.initial_assignments[1])
    check = validate_assignments(case.network, over)
    assert not check.is_legal
    assert check.resource_usage["D_1"] == 2


def test_slot_change_partition():
    case = bottleneck_relocation_scenario()
    old = case.initial_assignments[1]
    new = ChainAssignment("J", "S_J", "D_2", "I_J")
    changed, intra, inter = new.change_counts(old, case.network)
    assert (changed, intra, inter) == (1, 0, 1)
