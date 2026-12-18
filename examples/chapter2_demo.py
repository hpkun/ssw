"""直接运行第二章建模演示。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.cli import main

if __name__ == "__main__":
    main()
