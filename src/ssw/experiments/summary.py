"""Tabular descriptions of frozen instances and validation witnesses."""
from __future__ import annotations

from ssw.core.feasibility import count_task_candidates
from ssw.core.models import Instance, N_TARGET


def build_instance_summary(instance: Instance, report, retries: int) -> dict:
    counts = count_task_candidates(instance)
    return {"instance_id": instance.instance_id, "seed": instance.seed, "retry_count": retries,
            "R_density": sum(map(sum, instance.R)) / 40,
            "C_density": sum(map(sum, instance.C)) / 48,
            "capacityS_total": sum(instance.capacityS),
            "capacityD_total": sum(instance.capacityD),
            "capacityA_total": sum(instance.capacityA),
            "witness_attack_assignments": sum(report.loads["attacker"]),
            "local_candidate_min": min(counts), "local_candidate_max": max(counts),
            "local_candidate_total": sum(counts), "witness_passed": report.passed}


def target_rows(instance: Instance, report, counts: tuple[int, ...]) -> list[dict]:
    return [{"instance_id": instance.instance_id, "target_id": f"T{j + 1:02d}",
             "local_candidate_count": counts[j], "witness_probability": report.task_probabilities[j],
             "threshold": instance.threshold[j],
             "margin": report.task_probabilities[j] - instance.threshold[j]}
            for j in range(N_TARGET)]


def capacity_rows(instance: Instance, report) -> list[dict]:
    rows = []
    for name, prefix, capacities in (("sensor", "S", instance.capacityS),
                                     ("command", "D", instance.capacityD),
                                     ("attacker", "A", instance.capacityA)):
        for index, capacity in enumerate(capacities):
            load = report.loads[name][index]
            rows.append({"instance_id": instance.instance_id, "resource_type": name,
                         "node_id": f"{prefix}{index + 1:02d}", "capacity": capacity,
                         "witness_load": load, "remaining_capacity": capacity - load})
    return rows


def relation_rows(instance: Instance) -> list[dict]:
    rows = []
    for name, matrix in (("R", instance.R), ("C", instance.C)):
        row_count, column_count = len(matrix), len(matrix[0])
        for axis, indexes in (("all", [None]), ("row", list(range(row_count))),
                              ("column", list(range(column_count)))):
            for index in indexes:
                values = ([value for row in matrix for value in row] if index is None else
                          list(matrix[index]) if axis == "row" else
                          [matrix[row][index] for row in range(row_count)])
                ones = sum(values)
                rows.append({"instance_id": instance.instance_id, "matrix": name,
                             "axis": axis, "index": "" if index is None else index,
                             "ones": ones, "zeros": len(values) - ones, "density": ones / len(values)})
    return rows
