"""运行四级递进综合评估四大实验套件并导出论文数据与配图。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.thesis_experiments import run_thesis_experiments
from ssw.thesis_report import export_thesis_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/thesis_drc_evaluation")
    parser.add_argument("--quick", action="store_true", help="快速冒烟验收")
    parser.add_argument("--no-plot", action="store_true", help="仅导出数据与报告")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_thesis_experiments(quick=args.quick, seed=args.seed)
    exported = export_thesis_evaluation(result, args.output_dir,
                                        plots=not args.no_plot)
    print(f"四级综合评估完成：模式={'quick' if args.quick else 'full'}；"
          f"墙钟={result.wall_seconds:.3f}s；条件汇总={len(result.condition_rows)}；"
          f"逐样本={len(result.replicate_rows)}")
    print(f"500 节点/1500 资源复现：{result.reproducible_500}；"
          f"最大漂移={result.maximum_replay_deviation:.3g}")
    for row in result.performance_rows:
        if row["nodes"] == 500:
            print(f"500 节点 {row['policy']}: 规划均值={row['planning_mean_ms']} ms, "
                  f"P95={row['planning_p95_ms']} ms, "
                  f"全场景={row['full_scenario_elapsed_ms']:.3f} ms, "
                  f"峰值内存={row['peak_memory_mb']:.3f} MB")
    print(f"报告：{exported.report_path.resolve()}")
    print(f"数据：{len(exported.csv_paths)} CSV, 1 JSON；"
          f"配图：{len(exported.image_paths)} PNG/SVG")
    for warning in exported.warnings:
        print(f"提示：{warning}")


if __name__ == "__main__":
    main()
