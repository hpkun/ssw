"""第二阶段多场景演示：从项目根目录直接运行。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.metrics import (actual_reconfiguration_result, affected_recovery_ratio,
                         compare_runs, evaluate_scenarios, reconfiguration_time,
                         scenario_feasibility)
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.reporting import run_and_save_batch
from ssw.scenarios import multi_disturbance_scenarios
from ssw.simulation import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW 多场景演示")
    parser.add_argument("--no-save", action="store_true", help="只显示终端结果")
    parser.add_argument("--no-plot", action="store_true", help="保存数据但跳过绘图")
    parser.add_argument("--output-dir", default="outputs", help="结果根目录")
    args = parser.parse_args()
    scenarios = multi_disturbance_scenarios()
    policy = FirstFitReconfiguration()
    saved = None
    if not args.no_save:
        saved = run_and_save_batch(scenarios, policy, output_root=args.output_dir,
                                   plot=not args.no_plot)
    print("场景 | F | Y | ρ_aff | T_rec | R_rec | R_no | ΔR")
    for index, scenario in enumerate(scenarios, 1):
        if saved is None:
            kwargs = dict(horizon=scenario.horizon, disturbance_time=scenario.disturbance_time,
                          decision_delay=scenario.decision_delay,
                          transition_delay=scenario.transition_delay,
                          max_reconfig_time=scenario.max_reconfig_time)
            rec = run_simulation(scenario.network, scenario.initial_assignments,
                                 scenario.disturbance, policy, **kwargs)
            no = run_simulation(scenario.network, scenario.initial_assignments,
                                scenario.disturbance, NoReconfiguration(), **kwargs)
            comparison = compare_runs(rec, no)
            feasibility = scenario_feasibility(rec.post_disturbance_network,
                                               scenario.initial_assignments)
            success = actual_reconfiguration_result(rec)
            ratio = affected_recovery_ratio(rec)
            duration = reconfiguration_time(rec)
        else:
            record = saved.records[index - 1]
            comparison = record.comparison
            feasibility = record.feasibility_result.status
            success = record.actual_success
            ratio = record.affected_recovery
            duration = record.reconfig_time
        print(f"{index} | {feasibility.value} | {success} | "
              f"{ratio:.3f} | "
              f"{duration if duration is not None else '-'} | "
              f"{comparison.r_rec:.3f} | {comparison.r_no:.3f} | {comparison.delta_r:.3f}")
    summary = saved.summary if saved is not None else evaluate_scenarios(scenarios, policy)
    print(f"汇总：K={summary.total_scenarios}, 可行={summary.feasible_count}, "
          f"不可行={summary.infeasible_count}, 未知={summary.unknown_count}")
    print(f"P_pot=[{summary.p_pot_lower:.3f}, {summary.p_pot_upper:.3f}], "
          f"P_unk={summary.p_unk:.3f}, P_act={summary.p_act:.3f}, "
          f"mean ρ_aff={summary.mean_affected_recovery:.3f}")
    print(f"mean T_rec={summary.mean_reconfig_time}, "
          f"mean R_rec={summary.mean_r_rec:.3f}, mean R_no={summary.mean_r_no:.3f}, "
          f"mean ΔR={summary.mean_delta_r:.3f}")
    if saved is not None:
        for warning in saved.warnings:
            print("提示：", warning)
        print("结果已保存至:", saved.output_dir)


if __name__ == "__main__":
    main()
