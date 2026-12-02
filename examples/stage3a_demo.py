"""阶段 3A：固定六场景、三种策略与 20 项指标。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.indicators import INDICATOR_SPECS, evaluate_indicators
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.reporting import run_and_save_policy_comparison
from ssw.scenarios import stage3_benchmark_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 阶段 3A 策略对照")
    parser.add_argument("--no-save", action="store_true", help="仅打印结果")
    parser.add_argument("--no-plot", action="store_true", help="保存数据但不绘图")
    parser.add_argument("--output-dir", default="outputs", help="结果根目录")
    args = parser.parse_args()
    scenarios = stage3_benchmark_scenarios()
    policies = (NoReconfiguration(), FirstFitReconfiguration(), PrioritySwapReconfiguration())
    saved = None if args.no_save else run_and_save_policy_comparison(
        scenarios, policies, output_root=args.output_dir, plot=not args.no_plot)
    reports = (saved.reports if saved is not None else
               {type(policy).__name__: evaluate_indicators(scenarios, policy)
                for policy in policies})
    names = tuple(reports)
    print("编号 | 指标 | " + " | ".join(names))
    for spec in INDICATOR_SPECS:
        values = [getattr(reports[name], spec.field_name) for name in names]
        print(f"{spec.code} | {spec.l2_name} | " + " | ".join(
            "N/A" if value is None else f"{value:.4f}" for value in values))
    print("可行率上界 / 未知率: " + " | ".join(
        f"{name}={report.p_pot_upper:.3f}/{report.p_unk:.3f}"
        for name, report in reports.items()))
    if saved is not None:
        for warning in saved.warnings:
            print("提示：", warning)
        print("结果已保存至:", saved.output_dir)


if __name__ == "__main__":
    main()
