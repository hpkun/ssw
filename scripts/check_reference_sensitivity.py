"""以已导出的原始指标检查统一参考尺度变化下的策略排序。"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ssw.evaluation.normalization import normalize
from ssw.evaluation.weighting import combine_weights, entropy_detail


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main(directory):
    tables = directory / "tables"
    config = json.loads((directory / "evaluation_config_snapshot.json").read_text())
    info = {row["sample_id"]: row for row in rows(tables / "sample_info.csv")}
    gates = {row["sample_id"]: row["gate"].lower() == "true"
             for row in rows(tables / "evaluation_result.csv")}
    names = [name for group in config["dimensions"].values() for name in group]
    raw = rows(tables / "indicator_raw.csv")
    results = {}
    for factor in (0.5, 1, 2):
        variant = {**config, "references": {
            key: value * factor for key, value in config["references"].items()}}
        normalized = []
        for row in raw:
            baseline = info[row["sample_id"]]["strategy"] == "M0"
            metrics = {name: float(row[name]) if row[name] else None for name in names}
            scores = normalize(metrics, config=variant, baseline=baseline,
                               structural_missing=frozenset(
                                   {"Texec"} if not baseline and metrics["Texec"] is None else ()))
            normalized.append(dict(sample_id=row["sample_id"],
                                   strategy=info[row["sample_id"]]["strategy"], **scores))
        entropy = entropy_detail(normalized, config=variant)
        weights = combine_weights({key: value["weights"] for key, value in
                                   entropy.items()}, alpha=.5, config=variant)
        grouped = defaultdict(list)
        for row in normalized:
            sid, strategy = row["sample_id"], row["strategy"]
            if strategy == "M0":
                continue
            q = sum(variant["top_weights"][dimension] * sum(
                weight * row[name] for weight, name in zip(
                    weights[dimension], indicators)) for dimension, indicators in
                    variant["dimensions"].items())
            grouped[strategy].append(q if gates[sid] else 0)
        results[str(factor)] = {strategy: mean(values) for strategy, values in
                                sorted(grouped.items(), key=lambda pair: -mean(pair[1]))}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
