"""第二阶段多场景演示：从项目根目录直接运行。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.metrics import (actual_reconfiguration_result, affected_recovery_ratio,
                         compare_runs, evaluate_scenarios, reconfiguration_time,
                         scenario_feasibility)
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.scenarios import multi_disturbance_scenarios
from ssw.simulation import run_simulation


def main() -> None:
    scenarios = multi_disturbance_scenarios()
    policy = FirstFitReconfiguration()
    print("场景 | F | Y | ρ_aff | T_rec | R_rec | R_no | ΔR")
    for index, scenario in enumerate(scenarios, 1):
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
        duration = reconfiguration_time(rec)
        print(f"{index} | {feasibility.value} | {actual_reconfiguration_result(rec)} | "
              f"{affected_recovery_ratio(rec):.3f} | "
              f"{duration if duration is not None else '-'} | "
              f"{comparison.r_rec:.3f} | {comparison.r_no:.3f} | {comparison.delta_r:.3f}")
    summary = evaluate_scenarios(scenarios, policy)
    print(f"汇总：K={summary.total_scenarios}, 可行={summary.feasible_count}, "
          f"不可行={summary.infeasible_count}, 未知={summary.unknown_count}")
    print(f"P_pot=[{summary.p_pot_lower:.3f}, {summary.p_pot_upper:.3f}], "
          f"P_unk={summary.p_unk:.3f}, P_act={summary.p_act:.3f}, "
          f"mean ρ_aff={summary.mean_affected_recovery:.3f}")
    print(f"mean T_rec={summary.mean_reconfig_time}, "
          f"mean R_rec={summary.mean_r_rec:.3f}, mean R_no={summary.mean_r_no:.3f}, "
          f"mean ΔR={summary.mean_delta_r:.3f}")


if __name__ == "__main__":
    main()
