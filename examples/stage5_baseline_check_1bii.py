"""100 节点 B1/B2/B3 批量对照：只打印 Markdown 表格。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.baselines import run_stage5_baseline_batch_comparison


_ARCH = {"concentrated": "C", "dispersed": "D", "cross_linked": "X"}
_POLICY = {"NoReconfiguration": "No", "FirstFitReconfiguration": "FF",
           "PrioritySwapReconfiguration": "PS"}


def _num(value):
    return "N/A" if value is None else f"{value:.3f}"


def _interval(low, upper):
    return f"[{_num(low)},{_num(upper)}]"


def _counted(value, count):
    return f"{_num(value)}({count})"


def _rank(item):
    groups = ["=".join(_ARCH[name] for name in group)
              for group in item.groups]
    defined = ">".join(groups)
    missing = "N/A(" + ",".join(_ARCH[name] for name in item.undefined) + ")" if item.undefined else ""
    return defined + (";" if defined and missing else "") + missing


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 第 1B-II 步 100 节点批量对照")
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_stage5_baseline_batch_comparison(
        replicates=args.replicates, feasibility_budget=args.budget, seed=args.seed)
    print(f"参数：nodes=100, replicates={args.replicates}, budget={args.budget}, seed={args.seed}")
    print("表 1｜B1 策略与扰动层级（hub 是 n=1 确定性压测；uniq 为 10 种子不重复扰动数）")
    print("| 攻击 | 策略 | n | uniq | M1a | M1b | M2 区间 | P_unk | M3 | M4 | P_act | B4 区间 | ΔR | P_late | C_churn(n) | S_keep(n) |")
    print("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for row in result.b1:
        print(f"| {row.condition} | {_POLICY[row.policy]} | {row.n} | "
              f"{row.unique_disturbances or '—'} | {_num(row.m1a)} | {_num(row.m1b)} | "
              f"{_interval(row.m2_low,row.m2_upper)} | {_num(row.p_unk)} | "
              f"{_num(row.m3)} | {_num(row.m4)} | {_num(row.p_act)} | "
              f"{_interval(row.b4_low,row.b4_upper)} | {_num(row.delta_r)} | "
              f"{_num(row.p_late)} | {_counted(row.churn,row.n_churn)} | "
              f"{_counted(row.keep,row.n_keep)} |")
    print("\n表 2｜B2 时延跨界（H=15、T_max=4、base_delay=1、distance_penalty=0.02）")
    print("| 攻击/每槽位代价 | 策略 | n | M1a | M1b | M2 区间 | P_unk | M3 | M4 | P_act | P_eff | P_late | T_rec（时限内平均恢复时间） | ΔR |")
    print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in result.b2:
        print(f"| {row.condition} | {_POLICY[row.policy]} | {row.n} | {_num(row.m1a)} | "
              f"{_num(row.m1b)} | {_interval(row.m2_low,row.m2_upper)} | "
              f"{_num(row.p_unk)} | {_num(row.m3)} | {_num(row.m4)} | "
              f"{_num(row.p_act)} | {_num(row.p_eff)} | {_num(row.p_late)} | "
              f"{_num(row.t_rec)} | {_num(row.delta_r)} |")
    print("\n表 3｜B3a 条件配对与 B3b 同规则适应性（C=集中、D=分散、X=跨链）")
    print(f"B3a paired_random 接纳/尝试={result.paired_random.accepted}/{result.paired_random.attempts}；"
          f"paired_area_jamming（等规模空间邻域扰动）={result.paired_area.accepted}/{result.paired_area.attempts}。"
          "两者均为‘全部构型受扰’的条件配对样本。")
    print("| 组 | 攻击 | 构型 | 策略 | n | 接纳/尝试 | uniq | M1a | M1b | M2 区间 | P_unk | M3 | M4 | P_act | B4 | ΔR | C_churn(n) | S_keep(n) | U_max | min_Q | cancelled | S_persist |")
    print("|---|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in result.b3:
        paired = (f"{row.accepted}/{row.attempts}"
                  if row.accepted is not None else "—")
        print(f"| {row.group} | {row.condition} | {_ARCH[row.architecture]} | "
              f"{_POLICY[row.policy]} | {row.n} | {paired} | "
              f"{row.unique_disturbances or '—'} | {_num(row.m1a)} | {_num(row.m1b)} | "
              f"{_interval(row.m2_low,row.m2_upper)} | {_num(row.p_unk)} | "
              f"{_num(row.m3)} | {_num(row.m4)} | {_num(row.p_act)} | "
              f"{_interval(row.b4_low,row.b4_upper)} | {_num(row.delta_r)} | "
              f"{_counted(row.churn,row.n_churn)} | {_counted(row.keep,row.n_keep)} | "
              f"{_num(row.u_max)} | {_num(row.min_q)} | {_num(row.cancelled)} | "
              f"{_num(row.s_persist)} |")
    print("B3b hub 为 n=1 确定性压测；三波 M1a/M1b/M2 取最后一波累计网络快照，M3/M4/过程量取完整观察窗。")
    print("\n表 4a｜B3 单指标排序（左侧更优；= 为容差内并列；N/A 不填 0）")
    metrics = ("M1a", "M1b", "M3", "M4", "delta_r", "P_act",
               "C_churn", "S_keep", "U_max", "min_Q")
    print("| 攻击 | 策略 | " + " | ".join(metrics) + " |")
    print("|---|---|" + "---|" * len(metrics))
    conditions = tuple(dict.fromkeys(row.condition for row in result.b3))
    for condition in conditions:
        for policy in ("FirstFitReconfiguration", "PrioritySwapReconfiguration"):
            ranks = {item.metric: item.ranking for item in result.rankings
                     if item.condition == condition and item.policy == policy}
            print(f"| {condition} | {_POLICY[policy]} | "
                  + " | ".join(_rank(ranks[name]) if name in ranks else "—"
                               for name in metrics) + " |")
    print("\n表 4b｜B3 M2 融合区间两两比较（C-D / C-X / D-X）")
    print("| 攻击 | 策略 | C-D | C-X | D-X |")
    print("|---|---|---|---|---|")
    for condition in conditions:
        for policy in ("FirstFitReconfiguration", "PrioritySwapReconfiguration"):
            matches = [item for item in result.interval_orders
                       if item.condition == condition and item.policy == policy]
            print(f"| {condition} | {_POLICY[policy]} | "
                  + " | ".join(item.relation for item in matches) + " |")
    print("\n表 4c｜B3 四维支配（P_act↑, M4↑, churn↓, keep↑；当前固定样本下的数值权衡，不宣称总体稳定帕累托权衡）")
    print("| 攻击 | 策略 | C-D | C-X | D-X |")
    print("|---|---|---|---|---|")
    for condition in conditions:
        for policy in ("FirstFitReconfiguration", "PrioritySwapReconfiguration"):
            matches = [item for item in result.dominance_orders
                       if item.condition == condition and item.policy == policy]
            def relation(item):
                value = item.result.relation
                if value == "TRADE_OFF_INCOMPARABLE":
                    value += (f"(A:{','.join(item.result.a_better)};"
                              f"B:{','.join(item.result.b_better)})")
                return value
            print(f"| {condition} | {_POLICY[policy]} | "
                  + " | ".join(relation(item) for item in matches) + " |")
    print("支配判断要求 churn/keep 的有效样本数对应相等且非零；多波没有这些单波指标时返回 INSUFFICIENT_DATA。")


if __name__ == "__main__":
    main()
