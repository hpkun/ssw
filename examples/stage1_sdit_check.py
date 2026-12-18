"""阶段 1 500N/1500R 同预算架构和五策略性能冒烟（仅打印）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.air_combat import (generate_air_combat_architectures, generate_disturbance,
                            generate_multi_wave_disturbances)
from ssw.models import DisturbanceWave
from ssw.policies import (CoordinatedBBMPolicy, CoordinatedMBBPolicy,
                          FrozenBaseline, LocalMinChangePolicy, LocalNearestPolicy)
from ssw.simulation import simulate
from ssw.topology import build_topology


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    begin = perf_counter()
    bundles = generate_air_combat_architectures(args.nodes, seed=args.seed)
    generation = perf_counter() - begin
    print(f"架构生成: {generation:.3f} s；节点 {args.nodes}，资源 {3 * args.nodes}，目标 {len(bundles[0].network.targets)}")
    print("| 架构 | 矩阵构建 s | 闭合链计数 ms | 候选链数合计 |")
    print("|---|---:|---:|---:|")
    for bundle in bundles:
        begin = perf_counter()
        topology = build_topology(bundle.network)
        matrix = perf_counter() - begin
        begin = perf_counter()
        counts = topology.candidate_chain_counts()
        query = (perf_counter() - begin) * 1000
        print(f"| {bundle.name} | {matrix:.3f} | {query:.3f} | {sum(counts.values())} |")
    bundle = bundles[0]
    network = bundle.network
    one = (DisturbanceWave(1.0, generate_disturbance(
        network, "random_node", intensity=.02, seed=args.seed)),)
    multiple = generate_multi_wave_disturbances(
        network, (1.0, 3.0), ("random_node", "hub_targeted"),
        horizon=8.0, settle_window=3.0, intensity=.01, seed=args.seed)
    policies = (FrozenBaseline(), LocalNearestPolicy(), LocalMinChangePolicy(),
                CoordinatedBBMPolicy(), CoordinatedMBBPolicy())
    print("| 波次 | 策略 | 运行 s | 生效改绑 | 末时 Q | R | 抢占事件 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for label, waves, horizon in (("单波", one, 6.0), ("双波", multiple, 8.0)):
        for policy in policies:
            begin = perf_counter()
            result = simulate(network, bundle.initial_assignments, waves,
                              policy, horizon=horizon)
            elapsed = perf_counter() - begin
            print(f"| {label} | {policy.name} | {elapsed:.3f} | {len(result.activated_rebinds)} "
                  f"| {result.q_at(horizon):.3f} | {result.resilience():.4f} "
                  f"| {result.preempted_events} |", flush=True)


if __name__ == "__main__":
    main()
