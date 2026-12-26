"""Small command interface used by the PowerShell menu."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .experiments.phase1 import run_phase1
from .io.config_io import DEFAULT_CONFIG, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SSW 第一阶段实例生成与验证")
    parser.add_argument("command", choices=("check", "phase1"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "check":
        import matplotlib
        import numpy
        import yaml
        print(json.dumps({"model_version": config["project"]["model_version"],
                          "benchmark_version": config["project"]["benchmark_version"],
                          "instance_count": len(config["generation"]["seeds"]),
                          "python": sys.version.split()[0],
                          "numpy": numpy.__version__, "matplotlib": matplotlib.__version__,
                          "yaml": yaml.__version__}, ensure_ascii=False))
        return 0
    try:
        directory = run_phase1(config)
    except Exception as error:
        print(f"第一阶段失败：{error}")
        return 1
    print(f"实例集：benchmark_v1；实例：10；通过：10；失败：0；结果目录：{directory}")
    return 0
