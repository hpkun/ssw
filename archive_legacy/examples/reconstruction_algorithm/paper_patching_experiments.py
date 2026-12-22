"""Run the independent paper-style comparison and redraw figures from exports."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.reconstruction_algorithm.plotting import plot_patching
from ssw.experiments.reconstruction_algorithm.runner import run_patching_experiments
from ssw.experiments.reconstruction_algorithm.verification import verify_patching


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-style TM-INSGA-III experiments")
    parser.add_argument("--experiment", choices=("compare", "ablation", "radius",
                                                  "solutions", "all"), default="all")
    parser.add_argument("--nodes", type=int, choices=(68, 136, 204), default=136)
    parser.add_argument("--network-seed", type=int, default=1001)
    parser.add_argument("--scenario-seed", type=int, default=901)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--candidate-limit", type=int, default=256)
    parser.add_argument("--horizon", type=float, default=120)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/reconstruction_algorithm/main"))
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    if not args.plots_only:
        result = run_patching_experiments(
            args.output, experiment=args.experiment, nodes=args.nodes,
            network_seed=args.network_seed, scenario_seed=args.scenario_seed,
            runs=args.runs, population=args.population,
            generations=args.generations,
            candidate_limit=args.candidate_limit, horizon=args.horizon)
        print(result)
    verify_patching(args.output)
    if not args.skip_plots:
        print(plot_patching(args.output))


if __name__ == "__main__":
    main()
