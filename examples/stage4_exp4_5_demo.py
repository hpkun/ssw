"""第四阶段实验组 4/5：同预算构型对照与 20 项指标分析。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.analysis import (run_indicator_correlation_analysis,
                          run_indicator_sensitivity_analysis)
from ssw.architectures import run_architecture_comparison_experiment
from ssw.reporting import run_and_save_exp4_5


def _fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 同预算构型与指标关联实验")
    parser.add_argument("--nodes", type=int, default=100)
    parser.add_argument("--replicates", type=int, default=15)
    parser.add_argument("--mw-replicates", type=int, default=10)
    parser.add_argument("--analysis-nodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    if args.no_save:
        architecture = run_architecture_comparison_experiment(
            num_nodes=args.nodes, replicates=args.replicates,
            multi_wave_replicates=args.mw_replicates, seed=args.seed)
        correlation = run_indicator_correlation_analysis(
            num_nodes=args.analysis_nodes, seed=args.seed)
        sensitivity = run_indicator_sensitivity_analysis(
            num_nodes=args.analysis_nodes, seed=args.seed)
        saved = None
    else:
        saved = run_and_save_exp4_5(
            num_nodes=args.nodes, replicates=args.replicates,
            multi_wave_replicates=args.mw_replicates,
            analysis_nodes=args.analysis_nodes, seed=args.seed,
            output_root=args.output_dir, plot=not args.no_plot)
        architecture, correlation, sensitivity = (
            saved.architecture, saved.correlation, saved.sensitivity)
    print("五项预算硬校验：通过（节点 ID/坐标、资源数、S/D/A 容量、启用边数、任务）")
    for name, budget in architecture.budget_check.items():
        print(f"  {name}: {budget}")
    print("结构潜力 | A2 | A3 | A4 | A5")
    for row in architecture.structural:
        print(f"  {row.architecture}: {_fmt(row.capacity_redundancy)} | "
              f"{_fmt(row.node_dispersion)} | "
              f"{_fmt(row.local_resource_replacement_coverage)} | "
              f"{_fmt(row.task_link_bypass_coverage)}")
    print("单波次：构型 / 攻击 / 策略 | mean R_rec ± std | mean ρ_aff | P_act")
    for row in architecture.single_wave:
        print(f"  {row.architecture}/{row.attack_mode}/{row.policy_name}: "
              f"{_fmt(row.r_rec_mean)}±{_fmt(row.r_rec_std)} | "
              f"{_fmt(row.affected_recovery_mean)} | {_fmt(row.p_act_mean)}")
    print("三波次：构型 / 策略 | mean R_rec | Q_final | Q_min | S_persist (n)")
    for row in architecture.multi_wave:
        print(f"  {row.architecture}/{row.policy_name}: {_fmt(row.r_rec_mean)} | "
              f"{_fmt(row.final_quality_mean)} | {_fmt(row.min_quality_mean)} | "
              f"{_fmt(row.reconfig_persistence_ratio_mean)} "
              f"({row.persistence_sample_count_total})")
    print(f"20 项相关性：{len(correlation.conditions)} 组条件；"
          f"强相关对 {len(correlation.strong_pairs)} 个；前 8 个:")
    for pair in correlation.strong_pairs[:8]:
        print(f"  {pair.left}/{pair.right}: ρ_s={pair.rho:+.3f}, n={pair.paired_count}")
    print("单因素敏感性：")
    for factor in sensitivity.factor_names:
        items = [entry for entry in sensitivity.entries if entry.factor == factor]
        counts = {label: sum(entry.response == label for entry in items)
                  for label in ("sensitive", "insensitive", "N/A")}
        print(f"  {factor}: {counts}")
    for factor, codes in (("node_dispersion", ("A2", "A3")),
                          ("deadline_and_delay", ("A1", "A2", "A3", "A4", "A5",
                                                  "B1", "B2", "B5", "C4", "C5"))):
        print(f"  {factor} 关键变化: " + ", ".join(
            f"{entry.indicator_code}={_fmt(entry.delta)}({entry.response})"
            for entry in sensitivity.entries
            if entry.factor == factor and entry.indicator_code in codes))
    if saved is not None:
        for warning in saved.warnings:
            print("提示：", warning)
        print("结果已保存至:", saved.output_dir)


if __name__ == "__main__":
    main()
