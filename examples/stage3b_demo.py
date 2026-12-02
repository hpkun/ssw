"""阶段 3B：四组连续多波次场景与三种策略对照。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.indicators import evaluate_multi_wave_scenario
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.reporting import run_and_save_multi_wave_comparison
from ssw.scenarios import stage3b_multi_wave_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 阶段 3B 多波次策略对照")
    parser.add_argument("--no-save", action="store_true", help="仅打印结果")
    parser.add_argument("--no-plot", action="store_true", help="保存数据但不绘图")
    parser.add_argument("--output-dir", default="outputs", help="结果根目录")
    args = parser.parse_args()
    scenarios = stage3b_multi_wave_scenarios()
    policies = (NoReconfiguration(), FirstFitReconfiguration(), PrioritySwapReconfiguration())
    saved = None if args.no_save else run_and_save_multi_wave_comparison(
        scenarios, policies, output_root=args.output_dir, plot=not args.no_plot)
    reports = (saved.reports if saved is not None else
               {type(policy).__name__: tuple(evaluate_multi_wave_scenario(scenario, policy)
                                             for scenario in scenarios)
                for policy in policies})
    print("场景 | 策略 | R_rec | R_no | ΔR | Q_final | Q_min | N_cancel | S_persist(n)")
    for name, metrics in reports.items():
        for metric in metrics:
            persistence = ("N/A" if metric.reconfig_persistence_ratio is None
                           else f"{metric.reconfig_persistence_ratio:.3f}")
            print(f"{metric.scenario_name} | {name} | {metric.r_rec:.3f} | "
                  f"{metric.r_no:.3f} | {metric.delta_r:+.3f} | "
                  f"{metric.final_quality:.3f} | {metric.min_quality:.3f} | "
                  f"{metric.cancelled_plan_count} | "
                  f"{persistence}({metric.persistence_sample_count})")
    if saved is not None:
        for warning in saved.warnings:
            print("提示：", warning)
        print("结果已保存至:", saved.output_dir)


if __name__ == "__main__":
    main()
