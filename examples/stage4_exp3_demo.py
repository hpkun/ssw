"""第四阶段实验组 3：四类攻击梯度与参数化时延敏感性。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.experiments import (run_attack_gradient_experiment,
                             run_delay_sensitivity_experiment)
from ssw.reporting import run_and_save_exp3


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 实验组 3 统计梯度验证")
    parser.add_argument("--nodes", type=int, default=100, help="网络节点数")
    parser.add_argument("--replicates", type=int, default=20, help="每单元重复次数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--no-save", action="store_true", help="仅打印结果")
    parser.add_argument("--no-plot", action="store_true", help="保存数据但跳过绘图")
    parser.add_argument("--output-dir", default="outputs", help="输出根目录")
    args = parser.parse_args()
    if args.no_save:
        gradient = run_attack_gradient_experiment(
            num_nodes=args.nodes, replicates=args.replicates, seed=args.seed)
        delay = run_delay_sensitivity_experiment(
            num_nodes=args.nodes, replicates=args.replicates, seed=args.seed)
        saved = None
    else:
        saved = run_and_save_exp3(
            num_nodes=args.nodes, replicates=args.replicates, seed=args.seed,
            output_root=args.output_dir, plot=not args.no_plot)
        gradient, delay = saved.attack_gradient, saved.delay_sensitivity
    print(f"网络: {gradient.num_nodes}节点 / {gradient.num_resources}资源 / "
          f"{gradient.num_tasks}任务；每单元 {gradient.replicates} 轮")
    print("攻击模式 f | 无重构 R | FirstFit R/ρ_aff | PrioritySwap R/ρ_aff")
    indexed = {(cell.attack_mode, cell.intensity, cell.policy_name): cell
               for cell in gradient.cells}
    for mode in gradient.modes:
        for intensity in gradient.intensities:
            no = indexed[mode, intensity, "NoReconfiguration"]
            first = indexed[mode, intensity, "FirstFitReconfiguration"]
            swap = indexed[mode, intensity, "PrioritySwapReconfiguration"]
            print(f"{mode:13} {intensity:.2f} | {no.r_rec_mean:.3f} | "
                  f"{first.r_rec_mean:.3f}/{first.affected_recovery_mean:.3f} | "
                  f"{swap.r_rec_mean:.3f}/{swap.affected_recovery_mean:.3f}")
    print("\n时延：参数化假设模型（非实测装备延迟）")
    print("配置档位 | 策略 | R_rec | T_rec(s) | P_late")
    for point in delay.points:
        duration = "N/A" if point.reconfig_time_mean is None else f"{point.reconfig_time_mean:.3f}"
        print(f"{point.profile_label} | {point.policy_name} | "
              f"{point.r_rec_mean:.3f} | {duration} | {point.overtime_rate_mean:.3f}")
    if saved is not None:
        for warning in saved.warnings:
            print("提示：", warning)
        print("结果已保存至:", saved.output_dir)


if __name__ == "__main__":
    main()
