"""Single authoritative feasibility check for construction assignments."""
from __future__ import annotations

from .models import (Instance, Solution, FeasibilityReport, N_SENSOR, N_COMMAND,
                     N_ATTACKER, N_TARGET)
from .probability import task_probability


def validate_solution(instance: Instance, solution: Solution) -> FeasibilityReport:
    details: list[dict] = []
    probabilities: list[float | None] = [None] * N_TARGET
    loads = {"sensor": [0] * N_SENSOR, "command": [0] * N_COMMAND,
             "attacker": [0] * N_ATTACKER}

    def error(code: str, **fields: object) -> None:
        details.append({"code": code, **fields})

    for name, values in (("sensor_choice", solution.sensor_choice),
                         ("command_choice", solution.command_choice),
                         ("attack_sets", solution.attack_sets)):
        if len(values) != N_TARGET:
            error("target_count", field=name, actual=len(values), expected=N_TARGET)
    for j in range(N_TARGET):
        if any(len(values) <= j for values in (solution.sensor_choice, solution.command_choice,
                                               solution.attack_sets)):
            continue
        sensor, command, attackers = (solution.sensor_choice[j], solution.command_choice[j],
                                      solution.attack_sets[j])
        sensor_ok = type(sensor) is int and 0 <= sensor < N_SENSOR
        command_ok = type(command) is int and 0 <= command < N_COMMAND
        if not sensor_ok:
            error("sensor_assignment", target=j, value=sensor)
        else:
            loads["sensor"][sensor] += 1
        if not command_ok:
            error("command_assignment", target=j, value=command)
        else:
            loads["command"][command] += 1
        if not isinstance(attackers, (tuple, list, set)) or not attackers:
            error("attack_assignment", target=j, value=attackers)
            continue
        attacker_ok = all(type(a) is int and 0 <= a < N_ATTACKER for a in attackers)
        if not attacker_ok or len(set(attackers)) != len(attackers):
            error("attack_assignment", target=j, value=attackers)
            continue
        for attacker in attackers:
            loads["attacker"][attacker] += 1
        if sensor_ok and command_ok:
            if instance.R[sensor][command] != 1:
                error("R_relation", target=j, sensor=sensor, command=command)
            for attacker in attackers:
                if instance.C[command][attacker] != 1:
                    error("C_relation", target=j, command=command, attacker=attacker)
            probability = task_probability(instance, j, sensor, command, tuple(attackers)).joint
            probabilities[j] = probability
            if probability + 1e-12 < instance.threshold[j]:
                error("threshold", target=j, probability=probability, threshold=instance.threshold[j])
    for name, capacities in (("sensor", instance.capacityS),
                             ("command", instance.capacityD),
                             ("attacker", instance.capacityA)):
        for node, (load, capacity) in enumerate(zip(loads[name], capacities)):
            if load > capacity:
                error("capacity", node_type=name, node=node, load=load, capacity=capacity)
    return FeasibilityReport(not details, len(details), details, probabilities,
                             list(instance.threshold), loads)
