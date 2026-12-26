from dataclasses import replace

from ssw.core.constraints import validate_solution
from ssw.core.feasibility import count_task_candidates, find_feasible_witness
from ssw.core.instance_generator import generate_instance_with_witness
from ssw.io.config_io import load_config


def test_generated_witness_is_globally_feasible():
    record = generate_instance_with_witness(1003, load_config())
    report = validate_solution(record.instance, record.witness)
    assert report.passed
    assert len(report.task_probabilities) == 20
    assert all(count > 0 for count in count_task_candidates(record.instance))
    assert sum(report.loads["sensor"]) == 20
    assert sum(report.loads["command"]) == 20
    assert sum(report.loads["attacker"]) >= 20
    assert sum(report.loads["attacker"]) <= sum(record.instance.capacityA)


def test_global_capacity_can_fail_despite_local_choices(small_case):
    instance, _ = small_case
    limited = replace(instance, capacityD=(2,) * 4)
    assert min(count_task_candidates(limited)) > 0
    assert find_feasible_witness(limited, 1) is None
