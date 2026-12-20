"""从第四章导出数据重绘论文图表，不重新运行仿真。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.capability_evaluation.plotting import main


if __name__ == "__main__":
    main()
