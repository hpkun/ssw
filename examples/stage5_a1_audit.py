"""路径 A-1 终端审计：只打印 Markdown 表格，不写盘。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.analysis import (run_normative_indicator_correlation_analysis,
                          run_normative_indicator_sensitivity_analysis)
from ssw.baselines import (run_hub_tie_breaking_repeat_check,
                           run_nonzero_unknown_validation_slice)


def n(value):
    return "N/A" if value is None else f"{value:.3f}"


def interval(low, high):
    return f"[{n(low)},{n(high)}]"


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 路径 A-1 统计口径审计")
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    unknown = run_nonzero_unknown_validation_slice()
    hub = run_hub_tie_breaking_repeat_check(
        replicates=args.replicates, feasibility_budget=2000, seed=args.seed)
    correlation = run_normative_indicator_correlation_analysis(
        replicates=6, feasibility_budget=args.budget, seed=args.seed)
    sensitivity = run_normative_indicator_sensitivity_analysis(
        replicates=8, feasibility_budget=args.budget, seed=args.seed)
    print(f"参数：hub=100节点/{args.replicates}种子/预算2000；分析=30节点/预算{args.budget}/种子{args.seed}")
    print("\n表 1｜正预算非零 UNKNOWN 与共享分母 B4")
    print("| 预算 | NC2 PASS | F/U | P_pot | W_pot | P_unk | 策略 | P_act | B4证据区间 | FF-PS共享 | FF-PS独立区间 |")
    print("|---:|---:|---:|---|---:|---:|---|---:|---|---|---|")
    for row in unknown.rows:
        for policy in row.policies:
            print(f"| {row.budget} | {row.nc_pass_count}/{row.total} | "
                  f"{row.feasible_count}/{row.unknown_count} | "
                  f"{interval(row.p_pot_low,row.p_pot_upper)} | {n(row.w_pot)} | "
                  f"{n(row.p_unk)} | {policy.policy} | {n(policy.p_act)} | "
                  f"{interval(policy.b4_low,policy.b4_upper)} | "
                  f"{row.shared_ff_vs_ps} | {row.conservative_ff_vs_ps} |")
    print(f"NC2 不充分性穷尽对照：NC2 PASS={unknown.control_nc_pass}，"
          f"精确搜索={unknown.control_exhaustive_status.value}。")
    print("\n表 2｜hub 并列破除重复：同一构型，非独立网络实例")
    print("| 构型 | uniq | 指标 | 均值 | 最小 | 最大 | 标准差 |")
    print("|---|---:|---|---:|---:|---:|---:|")
    for row in hub.rows:
        for label, field in (("M1a", "m1a"), ("M1b", "m1b"),
                             ("M2低", "m2_low"), ("M2高", "m2_upper"),
                             ("M4 FirstFit", "m4_first_fit"),
                             ("M4 PrioritySwap", "m4_priority_swap")):
            stat = getattr(row, field)
            print(f"| {row.architecture} | {row.unique_disturbances} | {label} | "
                  f"{n(stat.mean)} | {n(stat.minimum)} | {n(stat.maximum)} | {n(stat.std)} |")
    print(f"C≥D（M1a 或 M1b）但 D>C（M4）的反转：FirstFit "
          f"{hub.reversal_first_fit_count}/{hub.replicates}="
          f"{n(hub.reversal_first_fit_ratio)}；PrioritySwap "
          f"{hub.reversal_priority_swap_count}/{hub.replicates}="
          f"{n(hub.reversal_priority_swap_ratio)}。仅当前样本描述，不外推为概率。")
    print("\n表 3｜规范版相关性：融合 A1、B4 仅在 U=0 且 F>0 时取点值")
    print(f"口径：{correlation.scope}；条件数={len(correlation.conditions)}。")
    print("| 层级 | 条件数 | 强相关对摘要（ρ,n；最多3对） |")
    print("|---|---:|---|")
    def pairs(items):
        return "；".join(f"{item.left}/{item.right}:{n(item.rho)},n={item.paired_count}"
                        for item in items[:3]) or "无"
    print(f"| 全体 | {len(correlation.conditions)} | {pairs(correlation.strong_pairs)} |")
    for group in (*correlation.architecture_groups, *correlation.policy_groups):
        print(f"| {group.name} | {group.condition_count} | {pairs(group.strong_pairs)} |")
    print(f"| 真多结构 | {len(correlation.structure_conditions)} | "
          f"不同结构签名={len(set(correlation.structure_signatures))}；"
          f"跨簇连边数={min(correlation.cross_cluster_link_counts)}.."
          f"{max(correlation.cross_cluster_link_counts)} |")
    print("| 结构指标 | 最小 | 最大 | 极差 |")
    print("|---|---:|---:|---:|")
    for row in correlation.structural_ranges:
        print(f"| {row.code} | {n(row.minimum)} | {n(row.maximum)} | "
              f"{n(row.maximum-row.minimum)} |")
    print("| 多结构核心对 | Spearman ρ | 配对数 |")
    print("|---|---:|---:|")
    for left, right, rho, count in correlation.core_pairs:
        print(f"| {left}/{right} | {n(rho)} | {count} |")
    print("\n表 4｜规范版敏感性：六组对照，delta 为 high-low")
    print("| 因素 | 对照类型 | 平均失效节点 low→high | A1 Δ(ratio) | B1 Δ(ratio) | B4 Δ(ratio) | C1 Δ(ratio) | C4 Δ(s) | D5 Δ(ms) | changed/unchanged/N/A |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    by_key = {(item.factor, item.indicator_code): item for item in sensitivity.entries}
    for factor in sensitivity.factors:
        name = factor.name
        selected = [by_key[name, code] for code in ("A1", "B1", "B4", "C1", "C4", "D5")]
        counts = {state: sum(item.factor == name and item.response == state
                             for item in sensitivity.entries)
                  for state in ("changed", "unchanged", "N/A")}
        print(f"| {name} | {factor.control_type} | "
              f"{n(factor.low_failed_nodes_mean)}→{n(factor.high_failed_nodes_mean)} | "
              + " | ".join(n(item.delta) for item in selected)
              + f" | {counts['changed']}/{counts['unchanged']}/{counts['N/A']} |")
    print("deadline_only：T_max 4→1.5 s，时延模型保持常数；"
          "transition_delay_only：T_max 保持 4 s，时延模型 1→(1,.10,.02)。")
    print(f"cross_link_topology_contrast：等规模空间邻域扰动，"
          f"配对物理区域 {len(next(f for f in sensitivity.factors if f.name == 'cross_link_topology_contrast').paired_regions)} 个。")
    print("D5 墙钟计时含系统波动，单次差值不代表确定性结构敏感性。")
    print("| 集中短板威胁条件 | concentrated C1 | dispersed C1 | concentrated B1 | dispersed B1 |")
    print("|---|---:|---:|---:|---:|")
    values = sensitivity.attribution_cases[0].key_metrics
    for mode in ("random", "hub"):
        print(f"| {mode} {'0.10' if mode == 'random' else '0.20'} | "
              f"{n(values[f'concentrated_{mode}_C1'])} | "
              f"{n(values[f'dispersed_{mode}_C1'])} | "
              f"{n(values[f'concentrated_{mode}_B1'])} | "
              f"{n(values[f'dispersed_{mode}_B1'])} |")


if __name__ == "__main__":
    main()
