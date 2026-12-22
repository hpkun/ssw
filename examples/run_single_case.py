"""从源码目录直接调用唯一 CLI 的便捷入口。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.cli import main


if __name__ == "__main__":
    main()
