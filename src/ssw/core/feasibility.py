"""Local choices and a capacity-aware full-network feasibility witness."""
from __future__ import annotations

from itertools import combinations
from random import Random

from .constraints import validate_solution
from .models import Instance, Solution, N_TARGET
from .probability import task_probability

Choice = tuple[int, int, tuple[int, ...]]


def local_candidates(instance: Instance, target: int, max_attackers: int | None = None) -> list[Choice]:
    """Enumerate relation- and probability-feasible local assignments, without a count cap."""
    choices = []
    for sensor, row in enumerate(instance.R):
        for command, allowed in enumerate(row):
            if not allowed:
                continue
            attackers = [a for a, linked in enumerate(instance.C[command]) if linked]
            for count in range(1, min(len(attackers), max_attackers or len(attackers)) + 1):
                for attack_set in combinations(attackers, count):
                    if task_probability(instance, target, sensor, command, attack_set).joint + 1e-12 >= instance.threshold[target]:
                        choices.append((sensor, command, attack_set))
    return choices


def count_task_candidates(instance: Instance) -> tuple[int, ...]:
    return tuple(len(local_candidates(instance, target)) for target in range(N_TARGET))


def find_feasible_witness(instance: Instance, seed: int, restarts: int = 40) -> Solution | None:
    """Use complete 1- and 2-attacker local choices, then random-restart capacity-aware greedy packing."""
    if sum(instance.capacityS) < N_TARGET or sum(instance.capacityD) < N_TARGET:
        return None
    choices = [local_candidates(instance, target, max_attackers=2) for target in range(N_TARGET)]
    if any(not options for options in choices):
        return None
    rng = Random(seed)
    for _ in range(restarts):
        load_s = [0] * len(instance.capacityS)
        load_d = [0] * len(instance.capacityD)
        load_a = [0] * len(instance.capacityA)
        sensors, commands, attacks = [0] * N_TARGET, [0] * N_TARGET, [()] * N_TARGET
        order = list(range(N_TARGET))
        rng.shuffle(order)
        order.sort(key=lambda target: len(choices[target]))
        for target in order:
            feasible = [(s, d, attackers) for s, d, attackers in choices[target]
                        if load_s[s] < instance.capacityS[s] and load_d[d] < instance.capacityD[d]
                        and all(load_a[a] < instance.capacityA[a] for a in attackers)]
            if not feasible:
                break

            def score(choice: Choice) -> float:
                s, d, attackers = choice
                return (100 * len(attackers) + load_s[s] / instance.capacityS[s] +
                        load_d[d] / instance.capacityD[d] +
                        sum(load_a[a] / instance.capacityA[a] for a in attackers) + rng.random() * 2)

            s, d, selected = min(feasible, key=score)
            sensors[target], commands[target], attacks[target] = s, d, selected
            load_s[s] += 1
            load_d[d] += 1
            for attacker in selected:
                load_a[attacker] += 1
        else:
            witness = Solution(tuple(sensors), tuple(commands), tuple(attacks))
            if validate_solution(instance, witness).passed:
                return witness
    return None
