"""按样本和配对种子导出描述统计。"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from statistics import mean, median, stdev


def _summary(values):
    return dict(n=len(values), mean=mean(values) if values else None,
                std=stdev(values) if len(values) > 1 else None,
                median=median(values) if values else None,
                min=min(values) if values else None,
                max=max(values) if values else None)


def summarize(records, config):
    info = {row["sample_id"]: row for row in records["sample_info"]}
    metrics = [name for group in config["dimensions"].values() for name in group]
    metrics += list(config["dimensions"]) + ["Q", "Q_star"]
    values = defaultdict(dict)
    for table, names in (("indicator_raw", metrics[:16]),
                         ("dimension_scores", list(config["dimensions"])),
                         ("evaluation_result", ["Q", "Q_star"])):
        for row in records[table]:
            values[row["sample_id"]].update({name: row[name] for name in names})
    costs = defaultdict(float)
    for row in records["cost_log"]:
        costs[row["sample_id"]] += row["amount"]
    summary = []
    for scope in ("overall", "scenario"):
        for strategy in sorted({row["strategy"] for row in info.values()}):
            scenarios = [None] if scope == "overall" else sorted({
                row["scenario"] for row in info.values()})
            for scenario in scenarios:
                ids = [sid for sid, row in info.items() if row["strategy"] == strategy
                       and (scenario is None or row["scenario"] == scenario)]
                for metric in metrics:
                    observed = [float(values[sid][metric]) for sid in ids
                                if values[sid].get(metric) is not None]
                    summary.append(dict(scope=scope, scenario=scenario or "",
                                        strategy=strategy, metric=metric,
                                        **_summary(observed)))
    paired = []
    strategies = sorted({row["strategy"] for row in info.values()})
    pair_metrics = ("Q_star", "TCR", "ATR", "NER", "Texec", "total_cost")
    lookup = {(row["seed"], row["scenario"], row["strategy"]): sid
              for sid, row in info.items()}
    for left, right in combinations(strategies, 2):
        for metric in pair_metrics:
            by_scenario = defaultdict(list)
            by_seed = defaultdict(list)
            for seed, scenario, strategy in lookup:
                if strategy != left or (seed, scenario, right) not in lookup:
                    continue
                a, b = lookup[seed, scenario, left], lookup[seed, scenario, right]
                x = costs[a] if metric == "total_cost" else values[a].get(metric)
                y = costs[b] if metric == "total_cost" else values[b].get(metric)
                if x is None or y is None:
                    continue
                delta = float(x) - float(y)
                by_scenario[scenario].append(delta)
                by_seed[seed].append(delta)
            for scenario, observed in by_scenario.items():
                paired.append(dict(scope="scenario", scenario=scenario,
                                   strategy_a=left, strategy_b=right,
                                   metric=metric, n=len(observed),
                                   mean_difference=mean(observed),
                                   std_difference=stdev(observed) if len(observed)>1 else None))
            seed_means = [mean(observed) for observed in by_seed.values()]
            paired.append(dict(scope="overall", scenario="", strategy_a=left,
                               strategy_b=right, metric=metric, n=len(seed_means),
                               mean_difference=mean(seed_means) if seed_means else None,
                               std_difference=stdev(seed_means) if len(seed_means)>1 else None))
    return summary, paired
