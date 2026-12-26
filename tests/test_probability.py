from math import isclose

from ssw.core.probability import evaluate_task_probabilities, task_probability


def test_one_and_two_attackers_match_hand_calculation(small_case):
    instance, solution = small_case
    one = task_probability(instance, 0, 0, 0, (0,))
    two = task_probability(instance, 0, 0, 0, (0, 1))
    assert (one.sensor, one.command, one.attack) == (.8, .8, .8)
    assert isclose(one.joint, .512)
    assert isclose(two.attack, .96)
    assert isclose(two.joint, .6144)
    assert all(isclose(row.joint, .512) for row in evaluate_task_probabilities(instance, solution))
