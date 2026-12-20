"""Common Pareto quality and plan metrics for the paper-style experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, sqrt
from statistics import mean, stdev
from typing import Iterable

from .patching_nsga3 import dominates

Vector = tuple[float, float, float]
REFERENCE_POINT: Vector = (1.1, 1.1, 1.1)


@dataclass(frozen=True)
class CommonScale:
    ideal: Vector
    span: Vector

    def normalize(self, point: Vector) -> Vector:
        return tuple((point[k] - self.ideal[k]) / self.span[k]
                     for k in range(3))  # type: ignore[return-value]


def common_scale(fronts: Iterable[Iterable[Vector]]) -> CommonScale:
    points = [point for front in fronts for point in front]
    if not points:
        raise ValueError("no final Pareto points to establish a common scale")
    ideal = tuple(min(point[k] for point in points) for k in range(3))
    span = tuple(max(point[k] for point in points) - ideal[k] or 1.0
                 for k in range(3))
    return CommonScale(ideal, span)  # type: ignore[arg-type]


def empirical_front(fronts: Iterable[Iterable[Vector]]) -> tuple[Vector, ...]:
    points = sorted({point for front in fronts for point in front})
    return tuple(point for point in points
                 if not any(dominates(other, point) for other in points
                            if other != point))


def hypervolume(front: Iterable[Vector],
                reference: Vector = REFERENCE_POINT) -> float:
    """Exact union volume of three-dimensional minimization boxes."""
    points = sorted({point for point in front
                     if all(point[k] < reference[k] for k in range(3))})
    if not points:
        return 0.0
    xs = sorted({point[0] for point in points} | {reference[0]})
    volume = 0.0
    for left, right in zip(xs, xs[1:]):
        active = [point for point in points if point[0] <= left]
        ys = sorted({point[1] for point in active} | {reference[1]})
        area = 0.0
        for low, high in zip(ys, ys[1:]):
            available = [point[2] for point in active if point[1] <= low]
            if available:
                area += (high - low) * (reference[2] - min(available))
        volume += (right - left) * area
    return volume


def igd(front: Iterable[Vector], reference_front: Iterable[Vector]) -> float:
    candidates = tuple(front)
    reference = tuple(reference_front)
    if not candidates or not reference:
        raise ValueError("IGD requires nonempty candidate and reference fronts")
    return mean(min(dist(target, candidate) for candidate in candidates)
                for target in reference)


def quality(front: Iterable[Vector], reference_front: Iterable[Vector],
            scale: CommonScale) -> tuple[float, float]:
    normalized = tuple(scale.normalize(point) for point in front)
    reference = tuple(scale.normalize(point) for point in reference_front)
    return hypervolume(normalized), igd(normalized, reference)


def representative(solutions):
    if not solutions:
        raise ValueError("empty Pareto front")
    return min(solutions, key=lambda item: (-item.task_recovery,
                                            item.resource_cost, item.task_delay))


def representative_three(solutions, scale: CommonScale):
    if not solutions:
        raise ValueError("empty Pareto front")
    maximum = max(item.task_recovery for item in solutions)
    best = [item for item in solutions if item.task_recovery == maximum]
    cost = min(best, key=lambda item: (item.resource_cost, item.task_delay))
    delay = min(best, key=lambda item: (item.task_delay, item.resource_cost))
    compromise = min(solutions, key=lambda item: (
        sqrt(sum(value * value for value in scale.normalize(item.objectives))),
        -item.task_recovery, item.resource_cost, item.task_delay))
    return {"lowest_cost": cost, "lowest_delay": delay, "compromise": compromise}


def trr(task_recovery: float, priorities: Iterable[float]) -> float:
    total = sum(priorities)
    if total <= 0:
        raise ValueError("total task priority must be positive")
    return task_recovery / total


def summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize empty sample")
    average = mean(values)
    if len(values) == 1:
        return {"n": 1, "mean": average, "sd": 0.0,
                "ci_low": average, "ci_high": average}
    deviation = stdev(values)
    t95 = (0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
           2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120,
           2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
           2.060, 2.056, 2.052, 2.048, 2.045)
    critical = t95[len(values) - 1] if len(values) <= 30 else 1.96
    radius = critical * deviation / sqrt(len(values))
    return {"n": len(values), "mean": average, "sd": deviation,
            "ci_low": average - radius, "ci_high": average + radius}
