"""16 项指标方向统一；原始 NA 与结构性失败零分分开。"""

from __future__ import annotations

from math import isfinite
from typing import Mapping

from ..environment import load_evaluation_config


def normalize(metrics: Mapping[str, float | None], *,
              config: Mapping | None = None,
              baseline: bool = False,
              structural_missing: frozenset[str] = frozenset()
              ) -> dict[str, float | None]:
    config = config or load_evaluation_config()
    references = config["references"]
    lower = set(config["lower_is_better"])
    result = {}
    for name in (item for group in config["dimensions"].values() for item in group):
        value = metrics[name]
        if value is None:
            if baseline:
                result[name] = None
            elif name in structural_missing:
                result[name] = 0.0
            else:
                raise ValueError(f"unexpected missing indicator: {name}")
        elif not isfinite(value):
            raise ValueError(f"non-finite indicator: {name}")
        elif name in lower:
            result[name] = 1 / (1 + value / references[name])
        elif name in {"NAR", "ALN", "Vrec"}:
            result[name] = value / (value + references[name])
        else:
            result[name] = min(1.0, max(0.0, value))
    return result
