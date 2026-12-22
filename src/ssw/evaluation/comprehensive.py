"""固定四维权重综合评价与全网净改善门槛。"""

from __future__ import annotations

from math import isfinite
from typing import Mapping

from ..environment import load_evaluation_config
from .indicators import RawEvaluation


def comprehensive(raw: RawEvaluation, normalized: Mapping[str, float | None],
                  weights: Mapping[str, tuple[float, ...]], *,
                  baseline: bool = False, config: Mapping | None = None) -> dict:
    config = config or load_evaluation_config()
    if baseline:
        return dict(dimensions={name: None for name in config["dimensions"]},
                    Q=None, gate=False, Q_star=0.0)
    scores = {}
    for dimension, names in config["dimensions"].items():
        values = [normalized.get(name) for name in names]
        local = weights[dimension]
        if (len(local) != len(names) or abs(sum(local) - 1) > 1e-9 or
                any(not isinstance(value, (int, float)) or not isfinite(value)
                    or not 0 <= value <= 1 for value in values)):
            raise ValueError(f"incomplete normalized indicators: {dimension}")
        scores[dimension] = sum(weight * value for weight, value in zip(local, values))
    q = sum(config["top_weights"][name] * scores[name] for name in scores)
    gate = raw.final_valid and raw.Pr > raw.Pd + 1e-12
    return dict(dimensions=scores, Q=q, gate=gate, Q_star=q if gate else 0.0)
