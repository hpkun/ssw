"""导出 A-4 评价模型、八张数据表、七组配图与完整 Markdown 报告。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.summary_export import export_evaluation_summary_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="docs")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = export_evaluation_summary_bundle(
        args.output_dir, plot=not args.no_plot, quick=args.quick)
    print("A-4 汇总导出完成：")
    for path in (result.report, *result.csv_files, result.json_file,
                 *result.figure_files):
        print(path.resolve())
    scale = result.summary["scale_500"]
    design = result.summary["design"]
    print(f"核验：CSV={len(result.csv_files)}，图片={len(result.figure_files)}，"
          f"500节点融合 P_unk={scale['fused_p_unk']:.3f}，"
          f"诊断/验证指纹重叠={design['fingerprint_overlap']}。")
    for note in result.warnings:
        print(f"警告：{note}")


if __name__ == "__main__":
    main()
