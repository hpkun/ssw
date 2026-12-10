"""汇总 X41 漏计修复对已保存正式实验的影响，不改写历史结果。"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


ROOT = Path("outputs/technical_audit")
FORMAL = Path("outputs/thesis_stage4_expansion")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    changes = rows(ROOT / "x41_scope_formal.csv")
    counts = Counter((row["stage"], row["experiment"]) for row in changes)
    by_stage = {}
    for stage in ("3", "4"):
        subset = [row for row in changes if row["stage"] == stage]
        by_stage[stage] = dict(
            changed_runs=len(subset),
            mean_x41_drop=fmean(float(r["old_x41"])-float(r["new_x41"]) for r in subset),
            max_x41_drop=max(float(r["old_x41"])-float(r["new_x41"]) for r in subset),
            mean_wp_drop=fmean(float(r["old_wp"])-float(r["new_wp"]) for r in subset),
            max_wp_drop=max(float(r["old_wp"])-float(r["new_wp"]) for r in subset),
        )
    correction = {(r["scenario"], r["policy"]): r for r in changes
                  if r["stage"] == "4"}
    comparisons = []
    for n, path in ((100, FORMAL / "02_independent_topology_runs_100n.csv"),
                    (500, FORMAL / "03_independent_topology_runs_500n.csv")):
        data = rows(path)
        grouped = defaultdict(dict)
        for row in data:
            scenario = f'Stage4_{n}_{row["topology_seed"]}_{row["condition"]}_{row["variant"]}'
            key = (scenario, row["policy"])
            old_wp = float(row["wp"])
            replacement = correction.get(key)
            if replacement is not None and abs(old_wp-float(replacement["old_wp"])) > 1e-12:
                raise AssertionError("X41 correction has mismatched formal input")
            new_wp = float(replacement["new_wp"]) if replacement is not None else old_wp
            grouped[(row["topology_seed"], row["condition"])][
                row["variant"], row["policy"]] = (old_wp, new_wp, float(row["delta_r"]))
        for condition in ("S1_area_r40", "S2_targeted_k10pct"):
            for label, left, right in (
                ("V12-SN minus G_base-FF", ("V12", "SpatialNearestReconfiguration"),
                 ("G_base", "FirstFitReconfiguration")),
                ("V12-SN minus G_base-SN", ("V12", "SpatialNearestReconfiguration"),
                 ("G_base", "SpatialNearestReconfiguration")),
            ):
                pairs = [sample for (seed, c), sample in grouped.items() if c == condition]
                comparisons.append(dict(nodes=n, condition=condition, comparison=label,
                    samples=len(pairs),
                    old_wp_difference=fmean(p[left][0]-p[right][0] for p in pairs),
                    corrected_wp_difference=fmean(p[left][1]-p[right][1] for p in pairs),
                    delta_r_difference=fmean(p[left][2]-p[right][2] for p in pairs)))
    result = dict(changed_by_stage=by_stage,
                  changed_by_experiment={f"{stage}:{experiment}": count
                                         for (stage, experiment), count in sorted(counts.items())},
                  corrected_paired_comparisons=comparisons)
    with (ROOT / "x41_effect_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
