from dataclasses import replace

import pytest

from ssw.core.models import Instance, Solution, N_SENSOR, N_COMMAND, N_ATTACKER, N_TARGET


@pytest.fixture
def small_case():
    instance = Instance(
        "manual", 1, "model_v1",
        tuple((1,) * N_COMMAND for _ in range(N_SENSOR)),
        tuple((1,) * N_ATTACKER for _ in range(N_COMMAND)),
        tuple((.8,) * N_TARGET for _ in range(N_SENSOR)),
        tuple((.8,) * N_TARGET for _ in range(N_COMMAND)),
        tuple((.8,) * N_TARGET for _ in range(N_ATTACKER)),
        (600,) * N_TARGET, (.4,) * N_TARGET,
        (100,) * N_SENSOR, (100,) * N_COMMAND, (100,) * N_ATTACKER,
        (10,) * N_SENSOR, (10,) * N_COMMAND, (10,) * N_ATTACKER,
        (.5,) * N_SENSOR, (.5,) * N_COMMAND, (.5,) * N_ATTACKER, 1.0)
    solution = Solution(tuple(j % 2 for j in range(N_TARGET)),
                        tuple(j % 2 for j in range(N_TARGET)),
                        tuple((j % 2,) for j in range(N_TARGET)))
    return instance, solution
