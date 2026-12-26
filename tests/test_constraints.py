from dataclasses import replace

import pytest

from ssw.core.constraints import validate_solution


def _codes(report):
    return {row["code"] for row in report.details}


def test_complete_manual_solution_is_valid(small_case):
    instance, solution = small_case
    report = validate_solution(instance, solution)
    assert report.passed and report.violation_count == 0
    assert sum(report.loads["attacker"]) == 20


@pytest.mark.parametrize("replacement,code", [
    ({"sensor_choice": (None,)}, "sensor_assignment"),
    ({"sensor_choice": ((0, 1),)}, "sensor_assignment"),
    ({"command_choice": (None,)}, "command_assignment"),
    ({"attack_sets": ((),)}, "attack_assignment"),
])
def test_missing_or_multiple_assignments_are_rejected(small_case, replacement, code):
    instance, solution = small_case
    field, value = next(iter(replacement.items()))
    changed = replace(solution, **{field: value + getattr(solution, field)[1:]})
    assert code in _codes(validate_solution(instance, changed))


def test_relation_capacity_and_threshold_violations_are_distinct(small_case):
    instance, solution = small_case
    bad_r = replace(instance, R=((0,) + instance.R[0][1:],) + instance.R[1:])
    assert "R_relation" in _codes(validate_solution(bad_r, solution))
    bad_c = replace(instance, C=((0,) + instance.C[0][1:],) + instance.C[1:])
    assert "C_relation" in _codes(validate_solution(bad_c, solution))
    overloaded = replace(solution, sensor_choice=(0,) * 20)
    assert "capacity" in _codes(validate_solution(instance, overloaded))
    high_threshold = replace(instance, threshold=(.6,) + instance.threshold[1:])
    assert "threshold" in _codes(validate_solution(high_threshold, solution))
