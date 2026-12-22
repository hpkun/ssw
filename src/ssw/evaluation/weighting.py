"""AHP、一致性比率、共同样本熵权及几何组合。"""

from __future__ import annotations

from math import isfinite, log
from statistics import mean
from typing import Iterable, Mapping

from ..environment import load_evaluation_config


def ahp_weights(matrix: tuple[tuple[float, ...], ...]
                ) -> tuple[tuple[float, ...], float]:
    n = len(matrix)
    if n < 2 or any(len(row) != n for row in matrix):
        raise ValueError("AHP matrix must be square")
    for i in range(n):
        for j in range(n):
            if matrix[i][j] <= 0 or abs(matrix[i][j] * matrix[j][i] - 1) > 1e-9:
                raise ValueError("AHP matrix must be positive reciprocal")
    weights = [1 / n] * n
    for _ in range(10000):
        product = [sum(value * weight for value, weight in zip(row, weights))
                   for row in matrix]
        updated = [value / sum(product) for value in product]
        if max(abs(a - b) for a, b in zip(weights, updated)) < 1e-13:
            weights = updated
            break
        weights = updated
    eigenvalue = mean(sum(value * weight for value, weight in zip(row, weights)) / weights[i]
                      for i, row in enumerate(matrix))
    random_index = {2: 0, 3: .58, 4: .90, 5: 1.12}
    cr = (eigenvalue - n) / ((n - 1) * random_index[n]) if n > 2 else 0.0
    return tuple(weights), cr


def ahp_local(config: Mapping | None = None) -> dict[str, tuple[float, ...]]:
    config = config or load_evaluation_config()
    result = {}
    for dimension in config["dimensions"]:
        weights, cr = ahp_weights(tuple(tuple(row) for row in
                                        config["ahp_matrices"][dimension]))
        if cr >= .1:
            raise ValueError(f"AHP consistency fails: {dimension}: {cr}")
        result[dimension] = weights
    return result


def entropy_detail(samples: Iterable[Mapping[str, object]], *,
                   config: Mapping | None = None) -> dict[str, dict]:
    config = config or load_evaluation_config()
    rows = tuple(row for row in samples if row.get("strategy") != "M0")
    all_names = tuple(name for group in config["dimensions"].values() for name in group)
    for index, row in enumerate(rows):
        sid = row.get("sample_id", f"row[{index}]")
        for name in all_names:
            value = row.get(name)
            if (not isinstance(value, (int, float)) or not isfinite(value) or
                    not 0 <= value <= 1):
                raise ValueError(f"{sid}: invalid normalized {name}={value!r}")
    subjective = ahp_local(config)
    detail = {}
    n = len(rows)
    for dimension, names in config["dimensions"].items():
        entropies = []
        differences = []
        for name in names:
            values = [float(row[name]) for row in rows]
            total = sum(values)
            if n < 2 or total == 0 or len(set(values)) == 1:
                entropies.append(1.0)
                differences.append(0.0)
            else:
                probabilities = [value / total for value in values]
                entropy = -sum(p * log(p) for p in probabilities if p > 0) / log(n)
                entropies.append(entropy)
                differences.append(max(0.0, 1 - entropy))
        fallback = n < 2 or sum(differences) <= 1e-15
        weights = (subjective[dimension] if fallback else
                   tuple(value / sum(differences) for value in differences))
        detail[dimension] = dict(sample_count=n, entropy=tuple(entropies),
                                 difference=tuple(differences),
                                 weights=weights, ahp_fallback=fallback)
    return detail


def entropy_weights(samples: Iterable[Mapping[str, object]], *,
                    config: Mapping | None = None) -> dict[str, tuple[float, ...]]:
    return {name: item["weights"] for name, item in
            entropy_detail(samples, config=config).items()}


def combine_weights(objective: Mapping[str, tuple[float, ...]], *,
                    alpha: float = .5, config: Mapping | None = None
                    ) -> dict[str, tuple[float, ...]]:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha outside [0,1]")
    subjective = ahp_local(config)
    combined = {}
    for dimension, prior in subjective.items():
        observed = objective[dimension]
        if (len(observed) != len(prior) or any(not isfinite(x) or x < 0
                                              for x in observed) or
                abs(sum(observed) - 1) > 1e-9):
            raise ValueError(f"invalid entropy weights: {dimension}")
        if observed == prior:
            combined[dimension] = prior
            continue
        products = [a ** alpha * e ** (1 - alpha) for a, e in zip(prior, observed)]
        if sum(products) <= 0:
            raise ValueError(f"zero combined weights: {dimension}")
        combined[dimension] = tuple(value / sum(products) for value in products)
    return combined
