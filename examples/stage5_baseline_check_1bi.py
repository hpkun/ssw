"""打印 1B-I 固定反例的静态、单指标与多维动态对照，不写文件。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.baselines import run_diagnostic_counterexamples


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _policy(name: str) -> str:
    return {
        "NoReconfiguration": "No",
        "FirstFitReconfiguration": "FF",
        "PrioritySwapReconfiguration": "PS",
        "_MinimalBindingChange": "绑定 A",
        "_ExtraHealthyBindingChange": "绑定 B",
    }[name]


def main() -> None:
    rows = run_diagnostic_counterexamples()
    print("静态结构与单指标消融（M2=融合可行性；M3=Q(H)；M4=全过程 R_rec）")
    print("| 案例 | 策略 | M1a | M1b | M2 | M3 | M4 | 结构取样口径 |")
    print("|---|---|---:|---:|---|---:|---:|---|")
    for row in rows:
        print(f"| {row.case} | {_policy(row.policy)} | {_fmt(row.m1a)} | "
              f"{_fmt(row.m1b)} | {row.m2.value} | {_fmt(row.m3)} | "
              f"{_fmt(row.m4)} | {row.snapshot_scope} |")
    print("\nSSW 分层动态指标（B4 为融合证据区间；时间单位 s）")
    print("| 案例 | 策略 | P_act | P_late | T_rec | ΔR | B4 | C_churn | S_keep | min_Q | cancelled | S_persist |")
    print("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for row in rows:
        b4 = f"[{_fmt(row.b4_low)},{_fmt(row.b4_upper)}]"
        cancelled = "N/A" if row.cancelled is None else str(row.cancelled)
        print(f"| {row.case} | {_policy(row.policy)} | {_fmt(row.p_act)} | "
              f"{_fmt(row.p_late)} | {_fmt(row.t_rec)} | {_fmt(row.delta_r)} | "
              f"{b4} | {_fmt(row.churn)} | {_fmt(row.keep)} | "
              f"{_fmt(row.min_q)} | {cancelled} | {_fmt(row.s_persist)} |")
    print("说明：多波次 M1a/M1b/M2 在最后一波累计网络快照计算；M3/M4 与过程量取完整观察窗。")
    print("C_churn 和 S_keep 分别描述绑定变化与健康任务配置保持，不直接代表真实服务中断或通信开销。")


if __name__ == "__main__":
    main()
