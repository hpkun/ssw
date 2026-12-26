"""Seeded synthetic benchmark generation; never changes the mathematical model."""
from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .feasibility import count_task_candidates, find_feasible_witness
from .models import (Instance, Solution, MODEL_VERSION, N_SENSOR, N_COMMAND,
                     N_ATTACKER, N_TARGET, validate_instance)


@dataclass(frozen=True)
class GeneratedInstance:
    instance: Instance
    witness: Solution
    retry_count: int
    candidate_counts: tuple[int, ...]


def _relations(rng: Random, settings: dict) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    degree_s = settings["R_sensor_degree"]
    degree_d = settings["C_command_degree"]
    r = [[0] * N_COMMAND for _ in range(N_SENSOR)]
    for sensor in range(N_SENSOR):
        for command in rng.sample(range(N_COMMAND), rng.randint(*degree_s)):
            r[sensor][command] = 1
    for command in range(N_COMMAND):
        if not any(r[s][command] for s in range(N_SENSOR)):
            donors = [(sensor, donor) for sensor in range(N_SENSOR)
                      for donor in range(N_COMMAND)
                      if r[sensor][donor] and sum(r[row][donor] for row in range(N_SENSOR)) > 1]
            sensor, old = rng.choice(donors)
            r[sensor][old] = 0
            r[sensor][command] = 1
    c = [[0] * N_ATTACKER for _ in range(N_COMMAND)]
    shuffled = list(range(N_ATTACKER))
    rng.shuffle(shuffled)
    for position, attacker in enumerate(shuffled):
        c[position % N_COMMAND][attacker] = 1
    for command in range(N_COMMAND):
        target_degree = rng.randint(*degree_d)
        available = [a for a in range(N_ATTACKER) if not c[command][a]]
        for attacker in rng.sample(available, target_degree - sum(c[command])):
            c[command][attacker] = 1
    return tuple(tuple(row) for row in r), tuple(tuple(row) for row in c)


def _draw_instance(seed: int, attempt: int, config: dict, instance_id: str) -> Instance:
    rng = Random(f"{seed}:{attempt}")
    parameters = config["parameters"]
    r, c = _relations(rng, config["generation"])

    def vector(count: int, name: str) -> tuple[float, ...]:
        low, high = parameters[name]
        return tuple(rng.uniform(low, high) for _ in range(count))

    def matrix(rows: int, columns: int) -> tuple[tuple[float, ...], ...]:
        low, high = parameters["probability_range"]
        return tuple(tuple(rng.uniform(low, high) for _ in range(columns)) for _ in range(rows))

    low_capacity, high_capacity = parameters["capacity_range"]
    return Instance(
        instance_id, seed, MODEL_VERSION, r, c,
        matrix(N_SENSOR, N_TARGET), matrix(N_COMMAND, N_TARGET), matrix(N_ATTACKER, N_TARGET),
        vector(N_TARGET, "target_value_range"), vector(N_TARGET, "threshold_range"),
        vector(N_SENSOR, "node_cost_range"), vector(N_COMMAND, "node_cost_range"),
        vector(N_ATTACKER, "node_cost_range"),
        tuple(rng.randint(low_capacity, high_capacity) for _ in range(N_SENSOR)),
        tuple(rng.randint(low_capacity, high_capacity) for _ in range(N_COMMAND)),
        tuple(rng.randint(low_capacity, high_capacity) for _ in range(N_ATTACKER)),
        vector(N_SENSOR, "exposure_risk_range"), vector(N_COMMAND, "exposure_risk_range"),
        vector(N_ATTACKER, "exposure_risk_range"), parameters["concentration_weight_mu"])


def generate_instance_with_witness(seed: int, config: dict,
                                   instance_id: str | None = None) -> GeneratedInstance:
    instance_id = instance_id or f"instance_seed_{seed}"
    maximum = config["generation"]["max_attempts_per_instance"]
    for attempt in range(maximum):
        instance = _draw_instance(seed, attempt, config, instance_id)
        validate_instance(instance)
        witness = find_feasible_witness(instance, seed + attempt * 1000003)
        if witness is not None:
            counts = count_task_candidates(instance)
            if all(counts):
                return GeneratedInstance(instance, witness, attempt, counts)
    raise RuntimeError(f"seed {seed}: no globally feasible instance after {maximum} attempts")


def generate_instance(seed: int, config: dict, instance_id: str | None = None) -> Instance:
    return generate_instance_with_witness(seed, config, instance_id).instance
