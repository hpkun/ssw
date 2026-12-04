"""A-2b 覆盖 ON/OFF、四规则与任务剖面审计；只打印 Markdown。"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.air_combat import (compute_spatial_candidate_selectivity,
                            evaluate_spatial_disturbance_batch,
                            generate_air_combat_mission_network,
                            generate_fixed_radius_jamming,
                            make_coverage_off_twin)
from ssw.indicators import (_local_resource_replacement_coverage,
                            _task_link_bypass_coverage,
                            evaluate_policies_with_evidence)
from ssw.models import Assignment, Disturbance, Network, Node, Resource, Task
from ssw.policies import (FirstFitReconfiguration, NoReconfiguration,
                          PrioritySwapReconfiguration,
                          SpatialNearestReconfiguration)
from ssw.scenarios import Scenario
from ssw.simulation import EventKind, TransitionDelayModel, run_simulation
from ssw.validation import validate_configuration


def n(value):
    return "N/A" if value is None else f"{value:.3f}"


def interval(low, high):
    return f"[{n(low)},{n(high)}]"


def disturbances_for(bundle, seed):
    network = bundle.network
    fronts = tuple(generate_fixed_radius_jamming(
        network, (165, y), 25).disturbance for y in (40, 100, 160))
    node_ids = [node.node_id for node in network.nodes]
    count = round(.10 * len(node_ids))
    random_nodes = tuple(Disturbance(failed_nodes=tuple(
        Random(seed + index).sample(node_ids, count))) for index in range(3))
    return fronts + random_nodes


def _weight_flip_rows():
    nodes = (Node("N", position=(0, 0)),)
    resources = (Resource("S1", "N", "S", 2, effective_range=10),
                 Resource("S2", "N", "S", 2, effective_range=10),
                 Resource("SB", "N", "S", 2, effective_range=10),
                 Resource("D", "N", "D", 4),
                 Resource("A", "N", "A", 4, effective_range=10))
    initial = (Assignment("T1", "S1", "D", "A"),
               Assignment("T2", "S2", "D", "A"))
    disturbance = Disturbance(failed_resources=("S1", "S2"))
    rows = []
    for weights in ((3.0, 1.0), (1.0, 3.0)):
        tasks = tuple(Task(f"T{index + 1}", demand=2, weight=weight,
                           target_position=(0, 0), mission_type="WEIGHT_CONTROL")
                      for index, weight in enumerate(weights))
        network = Network(nodes, resources, (), tasks)
        assert validate_configuration(network, initial).valid
        disturbed = network.apply_disturbance(disturbance)
        plan = PrioritySwapReconfiguration(max_relocations=0).plan(disturbed, initial)
        assert plan is not None
        valid = validate_configuration(disturbed, plan).task_valid
        served = tuple(task.task_id for task in tasks if valid[task.task_id])
        quality = sum(task.weight for task in tasks if valid[task.task_id]) / sum(
            task.weight for task in tasks)
        rows.append((weights, served, quality))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SSW A-2b 空间覆盖消融审计")
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(f"参数：seed={args.seed}，budget={args.budget}；每规模 3 个前沿压制与 3 个随机节点损毁，同扰动严格配对。")
    print("\n表 1｜空间选择性与 Coverage OFF/ON 严格配对消融")
    print("| N | 覆盖 | φ min/mean/max | 受扰/6 | A4 | A5 | 融合 P_pot | P_unk | FF P_act | FF R_rec | SpatialNearest 500 单次规划均值 ms |")
    print("|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    bundles = {}
    disturbances = {}
    for size in (30, 100, 500):
        on = generate_air_combat_mission_network(size, seed=args.seed)
        off = make_coverage_off_twin(on)
        bundles[size] = on
        hits = disturbances_for(on, args.seed)
        disturbances[size] = hits
        assert on.network.nodes == off.network.nodes
        assert on.network.resources == off.network.resources
        assert on.network.links == off.network.links
        assert on.initial_assignments == off.initial_assignments
        assert all(replace(left, target_position=None) == right
                   for left, right in zip(on.network.tasks, off.network.tasks))
        for label, bundle in (("OFF", off), ("ON", on)):
            selectivity = compute_spatial_candidate_selectivity(bundle.network)
            batch = evaluate_spatial_disturbance_batch(
                bundle.network, bundle.initial_assignments, hits,
                policies=(FirstFitReconfiguration(),),
                feasibility_budget=args.budget, label=f"{size}_{label}")
            ff = batch.conditional_recovery[0]
            timing = None
            if size == 500 and label == "ON":
                disturbed = bundle.network.apply_disturbance(
                    Disturbance(failed_resources=(bundle.initial_assignments[0].s,)))
                policy = SpatialNearestReconfiguration()
                durations = []
                for _ in range(3):
                    start = perf_counter()
                    plan = policy.plan(disturbed, bundle.initial_assignments)
                    durations.append((perf_counter() - start) * 1000)
                    assert plan is not None and validate_configuration(disturbed, plan).valid
                timing = fmean(durations)
            print(f"| {size} | {label} | "
                  f"{n(selectivity.phi_min)}/{n(selectivity.phi_mean)}/{n(selectivity.phi_max)} | "
                  f"{batch.affected_samples}/6 | "
                  f"{n(_local_resource_replacement_coverage(bundle.network,bundle.initial_assignments))} | "
                  f"{n(_task_link_bypass_coverage(bundle.network,bundle.initial_assignments))} | "
                  f"{interval(ff.p_pot_low,ff.p_pot_upper)} | {n(ff.p_unk)} | "
                  f"{n(ff.p_act)} | {n(ff.mean_r_rec)} | {n(timing)} |")
    on = bundles[100]
    off = make_coverage_off_twin(on)
    print("\n表 1b｜100 节点扇区执行平台渐进耗损下 Coverage OFF/ON 分离对照")
    print("仅失效 y < y_cut 且角色为 UAV_STRIKE 或 MANNED_MULTI 的节点；每行一组确定性扰动。")
    print("| y_cut km | 失效节点数 | 覆盖 | 融合 P_pot | P_unk | FF P_act | FF ρ_aff | FF R_rec |")
    print("|---:|---:|---|---|---:|---:|---:|---:|")
    for y_cut in (60.0, 95.0, 125.0):
        failed = tuple(node.node_id for node in on.network.nodes
                       if node.position[1] < y_cut
                       and on.node_roles[node.node_id] in ("UAV_STRIKE", "MANNED_MULTI"))
        disturbance = Disturbance(failed_nodes=failed)
        for label, bundle in (("OFF", off), ("ON", on)):
            result = evaluate_spatial_disturbance_batch(
                bundle.network, bundle.initial_assignments, (disturbance,),
                policies=(FirstFitReconfiguration(),),
                feasibility_budget=args.budget, label=f"sector_{y_cut:g}_{label}")
            ff = result.conditional_recovery[0]
            print(f"| {y_cut:.1f} | {len(failed)} | {label} | "
                  f"{interval(ff.p_pot_low,ff.p_pot_upper)} | {n(ff.p_unk)} | "
                  f"{n(ff.p_act)} | {n(ff.mean_affected_recovery)} | "
                  f"{n(ff.mean_r_rec)} |")
    model = TransitionDelayModel(1.0, .05, .025)
    scenarios = tuple(Scenario(
        on.network, on.initial_assignments, disturbance=disturbance,
        horizon=12.0, max_reconfig_time=3.5,
        transition_delay_model=model, name=f"paired_{index + 1}")
        for index, disturbance in enumerate(disturbances[100])
        if any(not value for value in validate_configuration(
            on.network.apply_disturbance(disturbance), on.initial_assignments).task_valid.values()))
    policies = (NoReconfiguration(), FirstFitReconfiguration(),
                PrioritySwapReconfiguration(), SpatialNearestReconfiguration())
    evaluated = evaluate_policies_with_evidence(
        scenarios, policies, feasibility_budget=args.budget)
    print("\n表 2｜100 节点 Coverage ON，参数化时延、T_max=3.5s、H=12s；仅受扰场景")
    print(f"受扰场景数={len(scenarios)}；时延模型=(1.0, 0.05, 0.025)。")
    print("| 策略 | 融合 P_pot | P_unk | P_act | P_eff | B4 | R_rec | ΔR | T_rec s | P_late | C_churn | S_keep | T_cpu ms |")
    print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in evaluated.reports:
        base = item.base_report
        print(f"| {item.policy_name} | {interval(item.p_pot_low,item.p_pot_upper)} | "
              f"{n(item.p_unk)} | {n(base.p_act)} | {n(base.p_eff)} | "
              f"{interval(item.realization_rate_low,item.realization_rate_upper)} | "
              f"{n(base.mean_r_rec)} | {n(base.mean_delta_r)} | "
              f"{n(base.mean_reconfig_time)} | {n(base.overtime_recovery_rate)} | "
              f"{n(base.mean_binding_churn)} | {n(base.mean_healthy_preservation)} | "
              f"{n(base.mean_policy_compute_ms)} |")
    print("\n表 3｜100 节点三类空间任务剖面恢复率与纯权重翻转")
    print("| 任务剖面 | 策略 | 受扰任务数 | 时限内恢复数 | 恢复率 |")
    print("|---|---|---:|---:|---:|")
    for policy in policies[1:]:
        counts = {kind: [0, 0] for kind in ("SEAD_TST", "DCA_OCA", "ISR_STRIKE")}
        for scenario in scenarios:
            run = run_simulation(
                scenario.network, scenario.initial_assignments,
                scenario.disturbance, policy, horizon=scenario.horizon,
                max_reconfig_time=scenario.max_reconfig_time,
                transition_delay_model=scenario.transition_delay_model)
            disturbed = next(sample for sample in run.samples
                             if sample.kind == EventKind.DISTURBANCE)
            recovered = {task_id for sample in run.samples
                         if sample.kind == EventKind.ACTIVATION
                         and sample.time <= scenario.max_reconfig_time
                         for task_id, valid in sample.task_satisfaction.items() if valid}
            for task in scenario.network.tasks:
                if not disturbed.task_satisfaction[task.task_id]:
                    counts[task.mission_type][0] += 1
                    counts[task.mission_type][1] += task.task_id in recovered
        for kind, (affected, restored) in counts.items():
            print(f"| {kind} | {type(policy).__name__} | {affected} | "
                  f"{restored} | {n(restored / affected if affected else None)} |")
    print("固定位置/需求/扰动，仅交换两项 demand=2 任务权重：")
    print("| T1/T2 权重 | PrioritySwap 恢复任务 | 恢复后加权 Q |")
    print("|---|---|---:|")
    for weights, served, quality in _weight_flip_rows():
        print(f"| {weights[0]:.1f}/{weights[1]:.1f} | {','.join(served)} | {n(quality)} |")


if __name__ == "__main__":
    main()
