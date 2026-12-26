from dataclasses import replace
from math import isclose

from ssw.core.models import Solution
from ssw.core.objectives import evaluate_objectives


def test_three_raw_objectives_and_minimization_vector(small_case):
    instance, solution = small_case
    values = evaluate_objectives(instance, solution)
    assert isclose(values.f1, 20 * 600 * .512)
    assert values.f2 == 20 * 300
    assert isclose(values.exposure, 3 / 13)
    assert isclose(values.concentration, .5)
    assert isclose(values.f3, 3 / 13 + .5)
    assert values.minimization == (-values.f1, values.f2, values.f3)


def test_multiple_attackers_and_zero_risk_boundary(small_case):
    instance, solution = small_case
    double = replace(solution, attack_sets=((0, 1),) + solution.attack_sets[1:])
    values = evaluate_objectives(instance, double)
    assert values.f2 == 20 * 300 + 100
    assert values.f1 > evaluate_objectives(instance, solution).f1
    zero = replace(instance, riskS=(0,) * 10, riskD=(0,) * 4, riskA=(0,) * 12)
    assert evaluate_objectives(zero, solution).exposure == 0
