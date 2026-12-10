"""逐种子分解 S2 反向案例的四维 WP 对数贡献。"""

import csv
import math
from pathlib import Path
from statistics import fmean


ROOT = Path("outputs/thesis_stage4_expansion")
OUT = Path("outputs/technical_audit/reverse_case_decomposition.csv")
WEIGHTS = (.2, .3, .3, .2)


def main():
    output = []
    for nodes, filename in ((100, "02_independent_topology_runs_100n.csv"),
                            (500, "03_independent_topology_runs_500n.csv")):
        with (ROOT/filename).open(encoding="utf-8-sig", newline="") as stream:
            samples = list(csv.DictReader(stream))
        selected = [row for row in samples if row["condition"] == "S2_targeted_k10pct"]
        paired = {}
        for row in selected:
            paired[row["topology_seed"], row["variant"], row["policy"]] = row
        seeds = sorted({r["topology_seed"] for r in selected})
        changes = []
        for seed in seeds:
            newer = paired[seed, "V12", "SpatialNearestReconfiguration"]
            older = paired[seed, "G_base", "FirstFitReconfiguration"]
            changes.append((newer, older))
        result = dict(nodes=nodes, condition="S2_targeted_k10pct", samples=len(changes),
                      old_wp_difference=fmean(float(a["wp"])-float(b["wp"])
                                              for a,b in changes),
                      delta_r_difference=fmean(float(a["delta_r"])-float(b["delta_r"])
                                               for a,b in changes))
        for i, weight in enumerate(WEIGHTS, 1):
            name = f"I{i}"
            result[f"{name}_arithmetic_difference"] = fmean(
                float(a[name])-float(b[name]) for a,b in changes)
            result[f"{name}_weighted_log_ratio"] = fmean(
                weight*math.log(float(a[name])/float(b[name]))
                for a,b in changes)
        output.append(result)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)


if __name__ == "__main__":
    main()
