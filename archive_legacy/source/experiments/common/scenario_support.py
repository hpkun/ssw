"""Shared SDIT fault application and affected-target diagnostics."""

from __future__ import annotations

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.models import NetworkDefinition, NetworkState


def apply_fault_sequence(network: NetworkDefinition, initial: NetworkState,
                         faults: tuple[FaultEvent, ...]) -> NetworkState:
    damaged = initial
    for fault in faults:
        damaged = apply_fault(network, damaged, fault)
    return damaged


def target_losses(network: NetworkDefinition, initial: NetworkState,
                  damaged: NetworkState) -> dict[str, float]:
    before = evaluate_network(network, initial).target_effectiveness
    after = evaluate_network(network, damaged).target_effectiveness
    return {tid: before[tid] - after[tid] for tid in before}


def affected_targets(losses: dict[str, float]) -> tuple[str, ...]:
    return tuple(sorted(tid for tid, loss in losses.items() if loss > 1e-12))
