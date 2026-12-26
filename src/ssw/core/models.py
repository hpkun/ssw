"""Immutable instance and solution data for the fixed 10S/4D/12A/20T model."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

N_SENSOR, N_COMMAND, N_ATTACKER, N_TARGET = 10, 4, 12, 20
MODEL_VERSION = "model_v1"


@dataclass(frozen=True)
class Instance:
    instance_id: str
    seed: int
    model_version: str
    R: tuple[tuple[int, ...], ...]
    C: tuple[tuple[int, ...], ...]
    pS: tuple[tuple[float, ...], ...]
    pD: tuple[tuple[float, ...], ...]
    pA: tuple[tuple[float, ...], ...]
    target_value: tuple[float, ...]
    threshold: tuple[float, ...]
    costS: tuple[float, ...]
    costD: tuple[float, ...]
    costA: tuple[float, ...]
    capacityS: tuple[int, ...]
    capacityD: tuple[int, ...]
    capacityA: tuple[int, ...]
    riskS: tuple[float, ...]
    riskD: tuple[float, ...]
    riskA: tuple[float, ...]
    mu: float = 1.0


@dataclass(frozen=True)
class Solution:
    sensor_choice: tuple[int, ...]
    command_choice: tuple[int, ...]
    attack_sets: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ObjectiveValues:
    f1: float
    f2: float
    f3: float
    minimization: tuple[float, float, float]
    exposure: float
    concentration: float


@dataclass
class FeasibilityReport:
    passed: bool
    violation_count: int
    details: list[dict] = field(default_factory=list)
    task_probabilities: list[float | None] = field(default_factory=list)
    thresholds: list[float] = field(default_factory=list)
    loads: dict[str, list[int]] = field(default_factory=dict)


def validate_instance(instance: Instance) -> None:
    """Reject malformed or out-of-range benchmark inputs at the I/O boundary."""
    if not instance.instance_id or type(instance.seed) is not int or instance.model_version != MODEL_VERSION:
        raise ValueError("invalid instance identity or model version")

    def vector(name: str, values: tuple, count: int, low: float, high: float,
               integer: bool = False) -> None:
        if len(values) != count:
            raise ValueError(f"{name} must have {count} entries")
        for value in values:
            if integer:
                valid = type(value) is int
            else:
                valid = type(value) in (int, float) and isfinite(value)
            if not valid or not low <= value <= high:
                raise ValueError(f"{name} contains an invalid value")

    def matrix(name: str, rows: tuple, nrow: int, ncol: int,
               low: float, high: float, integer: bool = False) -> None:
        if len(rows) != nrow:
            raise ValueError(f"{name} must have {nrow} rows")
        for row in rows:
            vector(name, row, ncol, low, high, integer)

    matrix("R", instance.R, N_SENSOR, N_COMMAND, 0, 1, True)
    matrix("C", instance.C, N_COMMAND, N_ATTACKER, 0, 1, True)
    matrix("pS", instance.pS, N_SENSOR, N_TARGET, .8, .9)
    matrix("pD", instance.pD, N_COMMAND, N_TARGET, .8, .9)
    matrix("pA", instance.pA, N_ATTACKER, N_TARGET, .8, .9)
    for name, values, count, low, high, integer in (
        ("target_value", instance.target_value, N_TARGET, 600, 800, False),
        ("threshold", instance.threshold, N_TARGET, .4, .6, False),
        ("costS", instance.costS, N_SENSOR, 100, 800, False),
        ("costD", instance.costD, N_COMMAND, 100, 800, False),
        ("costA", instance.costA, N_ATTACKER, 100, 800, False),
        ("capacityS", instance.capacityS, N_SENSOR, 2, 10, True),
        ("capacityD", instance.capacityD, N_COMMAND, 2, 10, True),
        ("capacityA", instance.capacityA, N_ATTACKER, 2, 10, True),
        ("riskS", instance.riskS, N_SENSOR, 0, 1, False),
        ("riskD", instance.riskD, N_COMMAND, 0, 1, False),
        ("riskA", instance.riskA, N_ATTACKER, 0, 1, False),
    ):
        vector(name, values, count, low, high, integer)
    if type(instance.mu) not in (int, float) or not isfinite(instance.mu) or instance.mu != 1:
        raise ValueError("mu must equal the model baseline 1")
