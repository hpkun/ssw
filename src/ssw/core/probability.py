"""Shared three-stage task success probability."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from .models import Instance, Solution, N_TARGET


@dataclass(frozen=True)
class TaskProbability:
    sensor: float
    command: float
    attack: float
    joint: float


def task_probability(instance: Instance, target: int, sensor: int, command: int,
                     attackers: tuple[int, ...]) -> TaskProbability:
    sensor_probability = instance.pS[sensor][target]
    command_probability = instance.pD[command][target]
    attack_probability = 1 - prod(1 - instance.pA[attacker][target] for attacker in attackers)
    return TaskProbability(sensor_probability, command_probability, attack_probability,
                           sensor_probability * command_probability * attack_probability)


def evaluate_task_probabilities(instance: Instance, solution: Solution) -> tuple[TaskProbability, ...]:
    if (len(solution.sensor_choice) != N_TARGET or len(solution.command_choice) != N_TARGET
            or len(solution.attack_sets) != N_TARGET):
        raise ValueError("solution must assign all 20 targets")
    return tuple(task_probability(instance, target, solution.sensor_choice[target],
                                  solution.command_choice[target], solution.attack_sets[target])
                 for target in range(N_TARGET))
