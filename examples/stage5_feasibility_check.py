"""第 1A 步：同场景、同预算的原搜索与 NC2+共享见证对照。"""

import argparse
import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.experiments import generate_attack_disturbance
from ssw.indicators import evaluate_policies_with_evidence
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration)
from ssw.scaling import generate_heterogeneous_network, generate_scale_scenarios
from ssw.scenarios import Scenario


def _rate(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def _interval(low: float | None, upper: float | None) -> str:
    return f"[{_rate(low)},{_rate(upper)}]"


def _row(label: str, scenarios: tuple[Scenario, ...], budget: int) -> str:
    result = evaluate_policies_with_evidence(
        scenarios, (NoReconfiguration(), FirstFitReconfiguration(),
                    PrioritySwapReconfiguration()), feasibility_budget=budget)
    shared = result.shared
    policies = " | ".join(
        f"{_rate(report.base_report.p_act)}/{_interval(report.realization_rate_low, report.realization_rate_upper)}"
        for report in result.reports)
    counts = "/".join(str(value) for value in (
        shared.feasible_by_search, shared.feasible_by_witness_only,
        shared.infeasible_by_search, shared.infeasible_by_nc,
        shared.unknown_count))
    return (f"| {label} | {_interval(shared.raw_p_pot_low, shared.raw_p_pot_upper)} "
            f"| {_rate(shared.raw_p_unk)} | {_interval(shared.p_pot_low, shared.p_pot_upper)} "
            f"| {_rate(shared.p_unk)} | {policies} | {counts} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="NC2 与冻结见证池的同预算实测")
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.replicates < 1 or args.budget < 0:
        parser.error("replicates must be positive and budget nonnegative")
    heading = ("| 条件 | 原 P_pot | 原 P_unk | 融合 P_pot | 融合 P_unk | "
               "No P_act/B4 | FF P_act/B4 | PS P_act/B4 | FS/FW/IS/IN/U |")
    divider = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(f"规模基准：replicates={args.replicates}, ratio=0.10, "
          f"budget={args.budget}, seed={args.seed}")
    print(heading)
    print(divider)
    for size in (20, 50, 100, 250, 500):
        scenarios = generate_scale_scenarios(
            size, replicates=args.replicates, disturbance_ratio=.10,
            seed=args.seed)
        print(_row(f"{size} 节点", scenarios, args.budget), flush=True)
    print(f"\n100 节点高强度切片：replicates={args.replicates}, "
          f"budget={args.budget}, seed={args.seed}")
    print(heading)
    print(divider)
    network, initial = generate_heterogeneous_network(100, seed=args.seed)
    for mode_index, mode in enumerate(("random", "hub", "function_D", "area_jamming")):
        for intensity in (.20, .40):
            scenarios = tuple(Scenario(
                network, initial,
                disturbance=generate_attack_disturbance(
                    network, initial, mode, intensity,
                    Random(args.seed + 1000 * mode_index
                           + round(100 * intensity) * 10 + index)),
                max_reconfig_time=3.0,
                name=f"{mode}_{intensity:g}_{index + 1}")
                for index in range(args.replicates))
            print(_row(f"{mode} {intensity:.2f}", scenarios, args.budget),
                  flush=True)
    print("FS=搜索证可行，FW=仅见证证可行，IS=搜索证不可行，"
          "IN=仅 NC2 证不可行，U=仍未知；五类互斥。")
    print("原列使用同一次原始回溯搜索；融合列使用同场景 NC2 与策略单次仿真见证。")


if __name__ == "__main__":
    main()
