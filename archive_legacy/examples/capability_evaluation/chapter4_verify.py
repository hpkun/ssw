"""从已保存 CSV 独立复核第四章试跑。"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.capability_evaluation.verification import verify_exports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_exports(args.directory), ensure_ascii=False, indent=2))
