"""Raw benefit, task-call cost and node-damage threat objectives."""
from __future__ import annotations

from math import isfinite

from .models import Instance, ObjectiveValues, Solution, N_TARGET
from .probability import evaluate_task_probabilities


def evaluate_objectives(instance: Instance, solution: Solution) -> ObjectiveValues:
    if (len(solution.sensor_choice) != N_TARGET or len(solution.command_choice) != N_TARGET
            or len(solution.attack_sets) != N_TARGET or any(not attackers for attackers in solution.attack_sets)):
        raise ValueError("objectives require a complete assignment")
    probabilities = evaluate_task_probabilities(instance, solution)
    f1 = sum(instance.target_value[j] * probabilities[j].joint for j in range(N_TARGET))
    f2 = sum(instance.costS[solution.sensor_choice[j]] + instance.costD[solution.command_choice[j]] +
             sum(instance.costA[a] for a in solution.attack_sets[j]) for j in range(N_TARGET))
    active_s = set(solution.sensor_choice)
    active_d = set(solution.command_choice)
    attack_load = [sum(a in attackers for attackers in solution.attack_sets)
                   for a in range(len(instance.costA))]
    total_risk = sum(instance.riskS) + sum(instance.riskD) + sum(instance.riskA)
    exposure = (sum(instance.riskS[i] for i in active_s) +
                sum(instance.riskD[k] for k in active_d) +
                sum(instance.riskA[a] for a, count in enumerate(attack_load) if count)) / total_risk if total_risk else 0.0
    total_attacks = sum(attack_load)
    concentration = sum((count / total_attacks) ** 2 for count in attack_load)
    f3 = exposure + instance.mu * concentration
    if not all(isfinite(value) for value in (f1, f2, f3)):
        raise ValueError("nonfinite objective")
    return ObjectiveValues(f1, f2, f3, (-f1, f2, f3), exposure, concentration)
