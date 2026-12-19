"""论文第四章实验入口。命令行参数见 --help。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.experiments.runner import main


if __name__ == "__main__":
    main()
