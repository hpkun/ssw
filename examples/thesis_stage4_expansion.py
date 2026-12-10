"""运行第四阶段独立网络、难度梯度与证据复核实验。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.thesis_stage4 import run_stage4_expansion
from ssw.thesis_stage4_report import export_stage4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/thesis_stage4_expansion")
    parser.add_argument("--quick", action="store_true", help="小样本流程验收，非正式统计")
    parser.add_argument("--no-plot", action="store_true", help="仅导出表与报告")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feasibility-budget", type=int, default=500)
    args = parser.parse_args()
    data = run_stage4_expansion(quick=args.quick, seed=args.seed,
                                feasibility_budget=args.feasibility_budget)
    exported = export_stage4(data, args.output_dir, plots=not args.no_plot)
    print(f"第四阶段补充实验：{'快速' if args.quick else '正式'}；"
          f"耗时 {data.wall_seconds:.2f} s")
    print(f"100 节点运行 {len(data.ensemble_rows)}；"
          f"500 节点运行 {len(data.scale_rows)}；"
          f"难度网格运行 {len(data.stress_rows)}；"
          f"可行性证据 {len(data.evidence_rows)}")
    print(f"图 {len(exported.image_paths)//2} 组，表 {len(exported.csv_paths)} 张")
    print(f"报告：{exported.report_path.resolve()}")
    for warning in exported.warnings:
        print(f"提示：{warning}")


if __name__ == "__main__":
    main()
