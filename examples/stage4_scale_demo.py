"""第四阶段第 1 轮：参数化异构网络规模摸底。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.reporting import run_and_save_scale_benchmark
from ssw.scaling import run_scale_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 异构网络规模实测")
    parser.add_argument("--scales", default="20,50,100,250,500",
                        help="逗号分隔的节点规模")
    parser.add_argument("--replicates", type=int, default=10, help="各规模扰动数")
    parser.add_argument("--budget", type=int, default=2_000, help="可行性搜索预算")
    parser.add_argument("--seed", type=int, default=42, help="生成器随机种子")
    parser.add_argument("--no-save", action="store_true", help="只打印结果")
    parser.add_argument("--no-plot", action="store_true", help="保存数据但跳过绘图")
    parser.add_argument("--output-dir", default="outputs", help="输出根目录")
    args = parser.parse_args()
    scales = tuple(int(value.strip()) for value in args.scales.split(","))
    saved = None if args.no_save else run_and_save_scale_benchmark(
        scales, replicates=args.replicates, feasibility_budget=args.budget,
        seed=args.seed, output_root=args.output_dir, plot=not args.no_plot)
    result = (saved.result if saved is not None else run_scale_benchmark(
        scales, replicates=args.replicates,
        feasibility_budget=args.budget, seed=args.seed))
    print("节点/资源/连边/任务 | 策略 | T_cpu均值/最大(ms) | T_feas(ms) | "
          "批量耗时(s) | 峰值内存(MB) | P_unk | P_pot区间 | P_act | ρ_aff | R_rec | ΔR")
    for row in result.metrics:
        mean_cpu = "N/A" if row.mean_policy_compute_ms is None else f"{row.mean_policy_compute_ms:.3f}"
        max_cpu = "N/A" if row.max_policy_compute_ms is None else f"{row.max_policy_compute_ms:.3f}"
        print(f"{row.num_nodes}/{row.num_resources}/{row.num_links}/{row.num_tasks} | "
              f"{row.policy_name} | {mean_cpu}/{max_cpu} | {row.mean_feasibility_ms:.3f} | "
              f"{row.batch_elapsed_s:.3f} | {row.peak_memory_mb:.3f} | "
              f"{row.p_unk:.3f} | [{row.p_pot_low:.3f},{row.p_pot_upper:.3f}] | "
              f"{row.p_act:.3f} | {row.mean_affected_recovery:.3f} | "
              f"{row.mean_r_rec:.3f} | {row.mean_delta_r:+.3f}")
    if saved is not None:
        for warning in saved.warnings:
            print("提示：", warning)
        print("结果已保存至:", saved.output_dir)


if __name__ == "__main__":
    main()
