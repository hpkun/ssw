"""A-2a 空间场景层审计：仅向终端打印 Markdown 表格。"""

import argparse
import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.air_combat import (evaluate_spatial_disturbance_batch,
                            generate_air_combat_network,
                            generate_fixed_radius_jamming,
                            run_role_targeted_strike_comparison)
from ssw.indicators import (_capacity_redundancy,
                            _local_resource_replacement_coverage,
                            _node_dispersion, _task_link_bypass_coverage)
from ssw.models import Disturbance
from ssw.validation import validate_configuration


def n(value):
    return "N/A" if value is None else f"{value:.3f}"


def bracket(low, high):
    return f"[{n(low)},{n(high)}]"


def print_conditions(summary, prefix):
    for item in summary.conditional_recovery:
        print(prefix + f" | {item.policy_name} | "
              f"{bracket(item.p_pot_low,item.p_pot_upper)} | {n(item.p_unk)} | "
              f"{n(item.p_act)} | {bracket(item.b4_low,item.b4_upper)} | "
              f"{n(item.mean_affected_recovery)} | {n(item.mean_r_rec)} | "
              f"{n(item.mean_delta_r)} | {n(item.mean_churn)}({item.n_churn if item.n_churn is not None else 'N/A'}) |")


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW A-2a 空间网络与固定半径断联实测")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    bundles = {size: generate_air_combat_network(size, seed=args.seed)
               for size in (30, 100, 500)}
    print(f"参数：seed={args.seed}，feasibility_budget={args.budget}；无条件样本不筛选受扰结果。")
    print("\n表 1｜30/100/500 节点结构与规模验真；随机节点损毁 10%，每档 10 轮")
    print("| N | R | E_phys | E_active | 平均出/入度 | 跨组比 | 长度 min/mean/max km | S/D/A 容量 | S/D/A cap≥2 | A2 | A3 | A4 | A5 | 初始合法 | 受扰/10 | 融合 P_pot | P_unk | FF P_act |")
    print("|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|")
    for size, bundle in bundles.items():
        network = bundle.network
        ids = [node.node_id for node in network.nodes]
        k = round(size * .10)
        disturbances = tuple(Disturbance(failed_nodes=tuple(
            Random(args.seed + index).sample(ids, k))) for index in range(10))
        result = evaluate_spatial_disturbance_batch(
            network, bundle.initial_assignments, disturbances,
            feasibility_budget=args.budget, label=f"random_{size}")
        stats = bundle.stats
        def triples(mapping):
            return "/".join(str(mapping[kind]) for kind in ("S", "D", "A"))
        ff = next(item for item in result.conditional_recovery
                  if item.policy_name == "FirstFitReconfiguration")
        print(f"| {size} | {stats.num_resources} | {stats.physical_edge_count} | "
              f"{stats.active_edge_count} | {n(stats.mean_out_degree)}/{n(stats.mean_in_degree)} | "
              f"{n(stats.cross_group_link_ratio)} | "
              f"{n(stats.link_length_min_km)}/{n(stats.link_length_mean_km)}/{n(stats.link_length_max_km)} | "
              f"{triples(stats.capacity_by_function)} | {triples(stats.cap_ge2_count_by_function)} | "
              f"{n(_capacity_redundancy(network))} | {n(_node_dispersion(network))} | "
              f"{n(_local_resource_replacement_coverage(network,bundle.initial_assignments))} | "
              f"{n(_task_link_bypass_coverage(network,bundle.initial_assignments))} | "
              f"{validate_configuration(network,bundle.initial_assignments).valid} | "
              f"{result.affected_samples}/10 | {bracket(ff.p_pot_low,ff.p_pot_upper)} | "
              f"{n(ff.p_unk)} | {n(ff.p_act)} |")
    print("固定空域下固定出度仅控制启用边数线性增长；节点加密仍改变边长和跨组比例。")
    bundle = bundles[100]
    network, initial = bundle.network, bundle.initial_assignments
    print("\n表 2｜100 节点九组确定性中心：固定空间半径区域断联机理")
    print("| 中心 | 半径 km | 命中节点 | 失效边 | M1a | M1b | post_Q | p_impact | 策略 | 融合 M2 | P_unk | P_act | B4 | 受扰恢复 | R_rec | ΔR | churn(n) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|---:|---:|---:|---:|")
    for label, center in (("后方(30,100)", (30, 100)),
                          ("中段(100,100)", (100, 100)),
                          ("前沿(165,100)", (165, 100))):
        for radius in (25, 45, 65):
            hit = generate_fixed_radius_jamming(
                network, center, radius, initial_assignments=initial)
            result = evaluate_spatial_disturbance_batch(
                network, initial, (hit,), feasibility_budget=args.budget,
                label=f"{label}_{radius}")
            print_conditions(result,
                f"| {label} | {radius} | {len(hit.jammed_nodes)} | "
                f"{len(hit.disturbance.failed_links)} | {n(result.mean_m1a)} | "
                f"{n(result.mean_m1b)} | {n(result.mean_post_q)} | {n(result.p_impact)}")
    rng = Random(args.seed)
    centers = tuple((rng.uniform(0, 200), rng.uniform(0, 200)) for _ in range(15))
    print("\n表 3｜100 节点固定种子随机 15 中心，三种固定半径；双层统计")
    print("| 半径 km | 平均命中节点 | 平均失效边 | M1a | M1b | post_Q | 受扰/总数 | p_impact | 策略 | 融合 M2 | P_unk | P_act | B4 | 受扰恢复 | R_rec | ΔR | churn(n) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|---:|---:|---:|---:|")
    for radius in (25, 45, 65):
        hits = tuple(generate_fixed_radius_jamming(
            network, center, radius, initial_assignments=initial)
            for center in centers)
        result = evaluate_spatial_disturbance_batch(
            network, initial, hits, feasibility_budget=args.budget,
            label=f"random_centers_{radius}")
        print_conditions(result,
            f"| {radius} | {n(result.mean_jammed_nodes)} | "
            f"{n(result.mean_failed_links)} | {n(result.mean_m1a)} | "
            f"{n(result.mean_m1b)} | {n(result.mean_post_q)} | "
            f"{result.affected_samples}/{result.total_samples} | {n(result.p_impact)}")
    print("\n表 4｜100 节点等损毁节点数 k=10 的角色定向打击")
    print("| 打击 | n | uniq | 失效节点 | 失效资源 | p_impact | M1a | M1b | 策略 | 融合 M2 | P_unk | P_act | R_rec | ΔR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|")
    for result in run_role_targeted_strike_comparison(
            bundle, replicates=10, feasibility_budget=args.budget, seed=args.seed):
        for item in result.conditional_recovery:
            print(f"| {result.label} | {result.total_samples} | "
                  f"{result.unique_disturbances} | {n(result.mean_failed_nodes)} | "
                  f"{n(result.mean_failed_resources)} | {n(result.p_impact)} | "
                  f"{n(result.mean_m1a)} | {n(result.mean_m1b)} | "
                  f"{item.policy_name} | {bracket(item.p_pot_low,item.p_pot_upper)} | "
                  f"{n(item.p_unk)} | {n(item.p_act)} | {n(item.mean_r_rec)} | "
                  f"{n(item.mean_delta_r)} |")


if __name__ == "__main__":
    main()
