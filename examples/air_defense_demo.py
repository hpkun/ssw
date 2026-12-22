"""固定 32 节点联合防空环境的一键评价、回放与六图导出。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.air_plotting import plot_batch
from ssw.air_runner import run_batch
from ssw.air_verification import verify_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/capability_evaluation/v2_air_defense_32"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1001])
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--horizon", type=float, default=30.0)
    parser.add_argument("--alpha", type=float, default=.5)
    parser.add_argument("--svg", action="store_true")
    args = parser.parse_args()
    counts = run_batch(args.output, seeds=tuple(args.seeds), budget=args.budget,
                       horizon_s=args.horizon, alpha=args.alpha)
    verification = verify_batch(args.output)
    figures = plot_batch(args.output, svg=args.svg)
    print(json.dumps(dict(output=str(args.output.resolve()), counts=counts,
                          verification=verification,
                          figures=[str(path.resolve()) for path in figures]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
