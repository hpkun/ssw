"""A-3 五构型同预算设计与独立验证；只向终端打印 Markdown。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.design_loop import DESIGN_VARIANTS, run_design_optimization_validation


def n(value):
    return "—" if value is None else f"{value:.3f}"


def interval(low, upper):
    return f"[{n(low)},{n(upper)}]"


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-net", type=int, default=42)
    parser.add_argument("--seed-diag", type=int, default=1042)
    parser.add_argument("--seed-val", type=int, default=2042)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--budget-500", type=int, default=500)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--multi-wave-replicates", type=int, default=8)
    parser.add_argument("--scale-500-replicates", type=int, default=5)
    args = parser.parse_args()
    result = run_design_optimization_validation(
        seed_net=args.seed_net, seed_diag=args.seed_diag, seed_val=args.seed_val,
        replicates=args.replicates, multi_wave_replicates=args.multi_wave_replicates,
        scale_500_replicates=args.scale_500_replicates,
        feasibility_budget=args.budget, scale_500_budget=args.budget_500)
    print("# 路径 A 第 A-3 步：冻结独立验证")
    print(f"诊断 seed={args.seed_diag}；验证 seed={args.seed_val}；"
          f"扰动指纹重叠={len(result.diagnosis.disturbance_fingerprints & result.validation_fingerprints)}；"
          f"配对压制接纳={result.paired_jamming_accepted}/{result.paired_jamming_attempts} 次尝试。")
    print("验证集跨规模归一化槽位系数 per_changed_slot = 0.05 * (100 / N)；"
          "100 节点为 0.05，500 节点为 0.01。")
    print("\n## 表 1｜100 与 500 节点五构型严格同预算核验与静态结构指标")
    table(("N", "构型", "R", "E_active", "S/D/A 容量", "跨组边比",
           "核心槽 cap≥2 占比", "A2", "A3", "A4", "A5"),
          ((size, name, row.num_resources, row.active_edges,
            f"{row.capacity_s}/{row.capacity_d}/{row.capacity_a}",
            n(row.cross_group_link_ratio), n(row.lead_slot_cap_ge2_share),
            n(row.a2), n(row.a3), n(row.a4), n(row.a5))
           for size, stats in ((100, result.static_100), (500, result.static_500))
           for name in DESIGN_VARIANTS for row in (stats[name],)))
    print("\n## 表 2｜基线构型 G_base 独立诊断集短板归因摘要")
    diagnosis = result.diagnosis
    table(("诊断集", "样本", "NC2 不可行", "融合 P_pot", "P_unk",
           "SN P_act", "SN P_late", "SN R_rec", "SN post U_max", "SN C_churn"),
          ((row.label, row.samples, row.nc_infeasible_count,
            interval(row.p_pot_low, row.p_pot_upper), n(row.p_unk),
            n(row.spatial_p_act), n(row.spatial_p_late), n(row.spatial_r_rec),
            n(row.spatial_post_max_utilization), n(row.spatial_churn))
           for row in (diagnosis.adaptive, diagnosis.jamming)))
    print(f"容量集中短板={diagnosis.capacity_concentration_bottleneck}；"
          f"链路旁路短板={diagnosis.link_bypass_bottleneck}；"
          f"A5={n(diagnosis.static.a5)}；核心槽 cap≥2 占比="
          f"{n(diagnosis.static.lead_slot_cap_ge2_share)}。")
    print("\n## 表 3｜100 节点冻结验证集：运行重构与体系优化效果提升")
    print("说明：体系增量均相对同策略 G_base；4D 含配置变更率与健康配置保持率，缺少可比样本时不判支配。")
    runtime = {(r.condition, r.variant, r.policy): r for r in result.runtime_gains}
    system = {(r.condition, r.variant, r.policy): r for r in result.system_gains}
    short_policy = {"FirstFitReconfiguration": "FF", "SpatialNearestReconfiguration": "SN"}
    conditions = ("V_A1_adaptive_strike_k10", "V_A2_adaptive_strike_k14",
                  "V_B_paired_ew_jamming", "V_C_multi_wave")
    table(("工况", "构型", "策略", "P_pot", "P_unk", "P_act",
           "运行 ΔR", "ρ_aff", "ΔP_eff", "B4 vs FF", "潜力关系",
           "ΔP_pot_low", "Δ_sys P_act", "Δ_sys R_rec", "Δ_sys C_churn",
           "Δ_sys Q_final", "Δ_sys Q_min", "4D 支配", "2D 支配"),
          ((condition.replace("_adaptive_strike", "").replace("_paired_ew_jamming", ""),
            variant, short_policy[policy], interval(row.p_pot_low, row.p_pot_upper),
            n(row.p_unk), n(row.p_act), n(gain.delta_r),
            n(gain.mean_affected_recovery), n(gain.delta_p_eff),
            gain.vs_first_fit_b4 or "—",
            sys_gain.potential_relation if sys_gain else "基线",
            n(sys_gain.delta_p_pot_low) if sys_gain else "—",
            n(sys_gain.delta_sys_p_act) if sys_gain else "—",
            n(sys_gain.delta_sys_r_rec) if sys_gain else "—",
            n(sys_gain.delta_sys_churn) if sys_gain else "—",
            n(sys_gain.delta_sys_final_q) if sys_gain else "—",
            n(sys_gain.delta_sys_min_q) if sys_gain else "—",
            sys_gain.four_dim_dominance if sys_gain and sys_gain.four_dim_dominance else "—",
            sys_gain.two_dim_dominance if sys_gain and sys_gain.two_dim_dominance else "—")
           for condition in conditions for variant in DESIGN_VARIANTS
           for policy in short_policy
           for row in (next(r for r in result.condition_summaries
                            if (r.condition, r.variant, r.policy) ==
                            (condition, variant, policy)),)
           for gain in (runtime[condition, variant, policy],)
           for sys_gain in (system.get((condition, variant, policy)),)))
    print("\n## 表 4｜500 节点 / 1500 资源规模验证（V_D）")
    table(("构型", "策略", "P_pot", "P_unk", "P_act", "ρ_aff", "R_rec",
           "运行 ΔR", "Δ_sys P_act", "Δ_sys R_rec", "T_cpu ms"),
          ((row.variant, row.policy.replace("Reconfiguration", ""),
            interval(row.p_pot_low, row.p_pot_upper), n(row.p_unk),
            n(row.p_act), n(row.mean_affected_recovery),
            n(row.mean_r_rec), n(row.mean_delta_r),
            n(row.p_act - next(base.p_act for base in result.condition_summaries
                               if (base.condition, base.variant, base.policy) ==
                               (row.condition, "G_base", row.policy)))
            if row.variant != "G_base" else "—",
            n(row.mean_r_rec - next(base.mean_r_rec for base in result.condition_summaries
                                    if (base.condition, base.variant, base.policy) ==
                                    (row.condition, "G_base", row.policy)))
            if row.variant != "G_base" else "—",
            n(row.mean_policy_compute_ms))
           for row in result.condition_summaries
           if row.condition == "V_D_scale_500_adaptive_k65"))


if __name__ == "__main__":
    main()
