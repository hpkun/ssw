"""A-4 评价模型与实验结果统一导出；现有实验函数仍是唯一数值来源。"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter
from typing import Any, Iterable, Mapping

from .air_combat import (compute_spatial_candidate_selectivity,
                         evaluate_spatial_disturbance_batch,
                         generate_air_combat_mission_network, generate_air_combat_network,
                         generate_fixed_radius_jamming, make_coverage_off_twin,
                         run_role_targeted_strike_comparison)
from .analysis import (run_normative_indicator_correlation_analysis,
                       run_normative_indicator_sensitivity_analysis)
from .baselines import (run_diagnostic_counterexamples,
                        run_hub_tie_breaking_repeat_check,
                        run_nonzero_unknown_validation_slice,
                        run_stage5_baseline_batch_comparison)
from .design_loop import DESIGN_VARIANTS, run_design_optimization_validation
from .experiments import generate_attack_disturbance
from .indicators import (INDICATOR_SPECS, _capacity_redundancy,
                         _local_resource_replacement_coverage, _node_dispersion,
                         _task_link_bypass_coverage, evaluate_policies_with_evidence)
from .models import Disturbance
from .policies import (FirstFitReconfiguration, NoReconfiguration,
                       PrioritySwapReconfiguration, SpatialNearestReconfiguration)
from .scaling import generate_heterogeneous_network, generate_scale_scenarios
from .scenarios import Scenario
from .simulation import EventKind, TransitionDelayModel, run_simulation
from .validation import validate_configuration


CSV_NAMES = (
    "01_indicator_system_20_and_gains.csv",
    "02_evidence_fusion_and_unknown_slice.csv",
    "03_static_vs_dynamic_baselines.csv",
    "04_normative_correlation_20x20.csv",
    "05_normative_sensitivity.csv",
    "06_air_combat_spatial_and_role_strikes.csv",
    "07_spatial_coverage_ablation_and_profiles.csv",
    "08_design_optimization_loop_100_and_500.csv",
)
FIGURE_NAMES = (
    "fig_s1_evidence_fusion_and_b4",
    "fig_s2_static_vs_dynamic_reversal",
    "fig_s3_normative_correlation_heatmap",
    "fig_s4_normative_sensitivity_heatmap",
    "fig_s5_air_combat_spatial_and_coverage",
    "fig_s6_design_optimization_loop_100",
    "fig_s7_scale_500_verification",
)


@dataclass(frozen=True)
class SummaryExportResult:
    report: Path
    csv_files: tuple[Path, ...]
    json_file: Path
    figure_files: tuple[Path, ...]
    warnings: tuple[str, ...]
    summary: Mapping[str, Any]


@dataclass(frozen=True)
class _Table:
    headers: tuple[str, ...]
    rows: tuple[Mapping[str, Any], ...]


def _table(headers: Iterable[str], rows: Iterable[Mapping[str, Any]]) -> _Table:
    return _Table(tuple(headers), tuple(dict(row) for row in rows))


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_plain(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return str(value)


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _indicator_table() -> _Table:
    definitions = {
        "A1": "F/N；上界=(F+U)/N，U 保留未决", 
        "A2": "三功能平均 max(0,(可用总容量-总需求)/可用总容量)",
        "A3": "三功能平均(1-最大节点功能容量/该功能总容量)",
        "A4": "初始配置中满足类型、单跳与覆盖的单槽位可替代比例",
        "A5": "初始跨节点关键跳可经其他合法资源绕行的比例",
        "B1": "规定时限内主动改变配置且全部任务恢复的场景比例",
        "B2": "规定时限内至少一项受扰任务恢复的场景比例",
        "B3": "场景等权的受扰任务加权恢复比例均值",
        "B4": "已证可行兑现率；证据区间为[S/(F+U),S/F]",
        "B5": "观察期终点的任务加权满足度 Q(H) 均值",
        "C1": "全过程分段恒定积分 R_rec=(1/H)∫Q_rec(t)dt 的均值",
        "C2": "全过程韧性净增益 R_rec-R_no 的均值",
        "C3": "Σ(R_rec-R_no)/Σ(1-R_no)",
        "C4": "时限内有效恢复条件下的扰动至激活时间均值",
        "C5": "时限后实际生效而时限内无受扰恢复的场景比例",
        "D1": "首个生效配置中变更绑定槽数/(3×任务数)",
        "D2": "初始健康任务中保持原绑定的比例",
        "D3": "期末存活可用资源的最大占用量/容量",
        "D4": "期末存活可用资源剩余容量/总容量",
        "D5": "策略 plan 调用墙钟耗时的场景均值",
    }
    rows = []
    for spec in INDICATOR_SPECS:
        unit = "s" if spec.code == "C4" else "ms" if spec.code == "D5" else "ratio"
        rule = ("融合证据区间；UNKNOWN 不算不可行" if spec.code == "A1" else
                "F=0 时 B4 区间缺值；U>0 不作点值秩相关" if spec.code == "B4" else
                "无生效激活时缺值" if spec.code in ("D1", "D2") else
                "无定义分母或有效样本时缺值；不可用处留空")
        rows.append(dict(编码=spec.code, 一级维度=spec.l1_dimension,
                         二级指标=spec.l2_name, 字段=spec.field_name,
                         数学与物理含义=definitions[spec.code], 量纲=unit,
                         极性=spec.direction, 区间与缺值规则=rule))
    rows.extend((
        dict(编码="运行提升", 一级维度="运行层动态重构效果", 二级指标="同构型主动策略相对 No",
             字段="delta_r / mean_affected_recovery / delta_p_act / delta_p_eff",
             数学与物理含义="ΔR=R_π-R_No；ρ_aff 为受扰任务恢复比例；ΔP_act 与 ΔP_eff 为比例差",
             量纲="ratio", 极性="↑", 区间与缺值规则="按同场景对照；B4 保留共享分母区间"),
        dict(编码="体系提升", 一级维度="体系层结构设计优化效果", 二级指标="同策略变体相对 G_base",
             字段="potential_relation / delta_p_pot_low / delta_sys_p_act / delta_sys_r_rec / delta_sys_churn / dominance",
             数学与物理含义="潜力区间保守判序；其余为同策略变体减基线；4D/2D 按共同有效样本索引 Pareto 判序",
             量纲="ratio", 极性="逐维", 区间与缺值规则="无共同有效样本不判支配；缺值留空"),
    ))
    return _table(("编码", "一级维度", "二级指标", "字段", "数学与物理含义",
                   "量纲", "极性", "区间与缺值规则"), rows)


def _evidence_table(seed: int, quick: bool):
    reps, budget = (2, 100) if quick else (10, 2000)
    policies = (NoReconfiguration(), FirstFitReconfiguration(),
                PrioritySwapReconfiguration())
    rows = []
    scale_records = []
    for size in (20, 50, 100, 250, 500):
        scenarios = generate_scale_scenarios(
            size, replicates=reps, disturbance_ratio=.10, seed=seed)
        start = perf_counter()
        evaluated = evaluate_policies_with_evidence(
            scenarios, policies, feasibility_budget=budget)
        elapsed = (perf_counter() - start) * 1000
        shared = evaluated.shared
        scale_records.append((size, shared))
        for report in evaluated.reports:
            rows.append(dict(类别="规模基准", 条件=f"{size}节点", 样本数=reps,
                             预算=budget, 策略=report.policy_name,
                             原P_pot下界=shared.raw_p_pot_low,
                             原P_pot上界=shared.raw_p_pot_upper,
                             原P_unk=shared.raw_p_unk,
                             融合P_pot下界=shared.p_pot_low,
                             融合P_pot上界=shared.p_pot_upper,
                             融合P_unk=shared.p_unk,
                             搜索证可行=shared.feasible_by_search,
                             仅见证证可行=shared.feasible_by_witness_only,
                             搜索证不可行=shared.infeasible_by_search,
                             NC2证不可行=shared.infeasible_by_nc,
                             未决数=shared.unknown_count,
                             P_act=report.base_report.p_act,
                             B4下界=report.realization_rate_low,
                             B4上界=report.realization_rate_upper,
                             策略求解耗时ms=report.base_report.mean_policy_compute_ms,
                             批次总墙钟ms=elapsed))
    unknown = run_nonzero_unknown_validation_slice()
    for item in unknown.rows:
        for policy in item.policies:
            rows.append(dict(类别="正预算非零UNKNOWN", 条件="A-1受控切片",
                             样本数=item.total, 预算=item.budget, 策略=policy.policy,
                             融合P_pot下界=item.p_pot_low,
                             融合P_pot上界=item.p_pot_upper,
                             融合P_unk=item.p_unk, 搜索证可行=None,
                             仅见证证可行=None, 搜索证不可行=None,
                             NC2证不可行=None, 未决数=item.unknown_count,
                             P_act=policy.p_act, B4下界=policy.b4_low,
                             B4上界=policy.b4_upper,
                             共享FF对PS=item.shared_ff_vs_ps,
                             独立区间FF对PS=item.conservative_ff_vs_ps,
                             NC2通过数=item.nc_pass_count))
    headers = ("类别", "条件", "样本数", "预算", "策略", "原P_pot下界", "原P_pot上界",
               "原P_unk", "融合P_pot下界", "融合P_pot上界", "融合P_unk",
               "搜索证可行", "仅见证证可行", "搜索证不可行", "NC2证不可行", "未决数",
               "P_act", "B4下界", "B4上界", "共享FF对PS", "独立区间FF对PS",
               "NC2通过数", "策略求解耗时ms", "批次总墙钟ms")
    return _table(headers, rows), scale_records, unknown


def _baseline_table(seed: int, quick: bool):
    reps, budget = (2, 100) if quick else (10, 2000)
    counterexamples = run_diagnostic_counterexamples()
    batch = run_stage5_baseline_batch_comparison(
        replicates=reps, feasibility_budget=budget, seed=seed)
    hub = run_hub_tie_breaking_repeat_check(
        replicates=reps, feasibility_budget=budget, seed=seed)
    rows = []
    for item in counterexamples:
        rows.append(dict(类别="1B-I反例", 条件=item.case, 策略=item.policy,
                         M1a=item.m1a, M1b=item.m1b, M2=item.m2.value,
                         Q_final=item.m3, R_rec=item.m4, Delta_R=item.delta_r,
                         P_act=item.p_act, C_churn=item.churn,
                         CANCELLED=item.cancelled, 最低Q=item.min_q,
                         快照口径=item.snapshot_scope))
    for item in batch.b3:
        rows.append(dict(类别="1B-II三构型", 条件=item.condition,
                         子组=item.group, 构型=item.architecture,
                         策略=item.policy, 样本数=item.n,
                         M1a=item.m1a, M1b=item.m1b,
                         M2下界=item.m2_low, M2上界=item.m2_upper,
                         P_unk=item.p_unk, Q_final=item.m3,
                         R_rec=item.m4, Delta_R=item.delta_r,
                         P_act=item.p_act, C_churn=item.churn,
                         CANCELLED=item.cancelled, 最低Q=item.min_q,
                         快照口径=item.snapshot_scope))
    for item in hub.rows:
        for label, stat in (("M1a", item.m1a), ("M1b", item.m1b),
                            ("M2下界", item.m2_low), ("M2上界", item.m2_upper),
                            ("R_rec_FF", item.m4_first_fit),
                            ("R_rec_PS", item.m4_priority_swap)):
            rows.append(dict(类别="hub并列破除重复", 条件="hub k=20",
                             构型=item.architecture, 策略=label,
                             样本数=hub.replicates,
                             唯一扰动数=item.unique_disturbances,
                             均值=stat.mean, 最小=stat.minimum,
                             最大=stat.maximum, 标准差=stat.std,
                             FF反转次数=hub.reversal_first_fit_count,
                             PS反转次数=hub.reversal_priority_swap_count))
    headers = ("类别", "条件", "子组", "构型", "策略", "样本数", "唯一扰动数",
               "M1a", "M1b", "M2", "M2下界", "M2上界", "P_unk", "Q_final",
               "R_rec", "Delta_R", "P_act", "C_churn", "CANCELLED", "最低Q",
               "快照口径", "均值", "最小", "最大", "标准差", "FF反转次数", "PS反转次数")
    return _table(headers, rows), counterexamples, batch, hub


def _analysis_tables(seed: int, quick: bool):
    reps_corr, reps_sens, budget = (2, 2, 100) if quick else (6, 8, 500)
    corr = run_normative_indicator_correlation_analysis(
        replicates=reps_corr, feasibility_budget=budget, seed=seed)
    sens = run_normative_indicator_sensitivity_analysis(
        replicates=reps_sens, feasibility_budget=budget, seed=seed)
    codes = tuple(spec.code for spec in INDICATOR_SPECS)
    matrix = _table(("指标", *codes),
                    (dict(指标=code, **{right: corr.matrix[i][j]
                                        for j, right in enumerate(codes)})
                     for i, code in enumerate(codes)))
    sensitivity = _table(
        ("因素", "对照类型", "指标", "低值", "高值", "变化量", "量纲", "响应", "备注"),
        (dict(因素=item.factor, 对照类型=item.control_type,
              指标=item.indicator_code, 低值=item.low_value,
              高值=item.high_value, 变化量=item.delta, 量纲=item.unit,
              响应=item.response, 备注=item.note) for item in sens.entries))
    return matrix, sensitivity, corr, sens


def _air_combat_table(seed: int, quick: bool):
    budget = 100 if quick else 2000
    random_reps = 2 if quick else 10
    center_reps = 3 if quick else 15
    rows: list[dict[str, Any]] = []
    bundles = {size: generate_air_combat_network(size, seed=seed)
               for size in (30, 100, 500)}
    for size, bundle in bundles.items():
        stats = bundle.stats
        rows.append(dict(类别="规模结构", 条件="初始网络", 节点数=size,
                         资源数=stats.num_resources,
                         E_phys=stats.physical_edge_count,
                         E_active=stats.active_edge_count,
                         边长最小km=stats.link_length_min_km,
                         边长均值km=stats.link_length_mean_km,
                         边长最大km=stats.link_length_max_km,
                         跨组边比=stats.cross_group_link_ratio,
                         S容量=stats.capacity_by_function["S"],
                         D容量=stats.capacity_by_function["D"],
                         A容量=stats.capacity_by_function["A"],
                         S大容量数=stats.cap_ge2_count_by_function["S"],
                         D大容量数=stats.cap_ge2_count_by_function["D"],
                         A大容量数=stats.cap_ge2_count_by_function["A"],
                         A2=_capacity_redundancy(bundle.network),
                         A3=_node_dispersion(bundle.network),
                         A4=_local_resource_replacement_coverage(
                             bundle.network, bundle.initial_assignments),
                         A5=_task_link_bypass_coverage(
                             bundle.network, bundle.initial_assignments),
                         初始合法=validate_configuration(
                             bundle.network, bundle.initial_assignments).valid))
        node_ids = [node.node_id for node in bundle.network.nodes]
        failed = max(1, round(size * .10))
        disturbances = tuple(Disturbance(failed_nodes=tuple(
            Random(seed + i).sample(node_ids, failed)))
            for i in range(random_reps))
        batch = evaluate_spatial_disturbance_batch(
            bundle.network, bundle.initial_assignments, disturbances,
            feasibility_budget=budget, label=f"random_{size}")
        rows.extend(_spatial_rows("随机节点打击", f"k={failed}", size, batch))
    base = bundles[100]
    for label, center in (("后方", (30, 100)), ("中段", (100, 100)),
                          ("前沿", (165, 100))):
        for radius in (25, 45, 65):
            hit = generate_fixed_radius_jamming(base.network, center, radius,
                                                initial_assignments=base.initial_assignments)
            batch = evaluate_spatial_disturbance_batch(
                base.network, base.initial_assignments, (hit,),
                feasibility_budget=budget, label=f"{label}_{radius}")
            rows.extend(_spatial_rows("固定圆心压制", f"{label} r={radius}km", 100, batch))
    rng = Random(seed)
    centers = tuple((rng.uniform(0, 200), rng.uniform(0, 200))
                    for _ in range(center_reps))
    for radius in (25, 45, 65):
        hits = tuple(generate_fixed_radius_jamming(
            base.network, center, radius, initial_assignments=base.initial_assignments)
            for center in centers)
        batch = evaluate_spatial_disturbance_batch(
            base.network, base.initial_assignments, hits,
            feasibility_budget=budget, label=f"random_centers_{radius}")
        rows.extend(_spatial_rows("随机圆心压制", f"r={radius}km", 100, batch))
    roles = run_role_targeted_strike_comparison(
        base, replicates=random_reps, feasibility_budget=budget, seed=seed)
    for batch in roles:
        rows.extend(_spatial_rows("角色定向打击", batch.label, 100, batch))
    headers = ("类别", "条件", "节点数", "资源数", "E_phys", "E_active",
               "边长最小km", "边长均值km", "边长最大km", "跨组边比",
               "S容量", "D容量", "A容量", "S大容量数", "D大容量数", "A大容量数",
               "A2", "A3", "A4", "A5", "初始合法", "样本数", "受扰数",
               "p_impact", "平均命中节点", "平均失效节点", "平均失效资源",
               "平均失效边", "M1a", "M1b", "post_Q", "策略",
               "P_pot下界", "P_pot上界", "P_unk", "P_act", "B4下界",
               "B4上界", "受扰恢复率", "R_rec", "Delta_R", "C_churn")
    return _table(headers, rows), bundles, roles


def _spatial_rows(category: str, condition: str, size: int, batch) -> list[dict[str, Any]]:
    out = []
    for item in batch.conditional_recovery:
        out.append(dict(类别=category, 条件=condition, 节点数=size,
                        样本数=batch.total_samples, 受扰数=batch.affected_samples,
                        p_impact=batch.p_impact,
                        平均命中节点=batch.mean_jammed_nodes,
                        平均失效节点=batch.mean_failed_nodes,
                        平均失效资源=batch.mean_failed_resources,
                        平均失效边=batch.mean_failed_links,
                        M1a=batch.mean_m1a, M1b=batch.mean_m1b,
                        post_Q=batch.mean_post_q, 策略=item.policy_name,
                        P_pot下界=item.p_pot_low,
                        P_pot上界=item.p_pot_upper,
                        P_unk=item.p_unk, P_act=item.p_act,
                        B4下界=item.b4_low, B4上界=item.b4_upper,
                        受扰恢复率=item.mean_affected_recovery,
                        R_rec=item.mean_r_rec, Delta_R=item.mean_delta_r,
                        C_churn=item.mean_churn))
    return out


def _coverage_disturbances(bundle, seed: int) -> tuple[Disturbance, ...]:
    network = bundle.network
    fronts = tuple(generate_fixed_radius_jamming(
        network, (165, y), 25).disturbance for y in (40, 100, 160))
    node_ids = [node.node_id for node in network.nodes]
    count = round(.10 * len(node_ids))
    random_nodes = tuple(Disturbance(failed_nodes=tuple(
        Random(seed + i).sample(node_ids, count))) for i in range(3))
    return fronts + random_nodes


def _coverage_table(seed: int, quick: bool):
    budget = 100 if quick else 2000
    rows: list[dict[str, Any]] = []
    on_bundles = {}
    paired = {}
    for size in (30, 100, 500):
        on = generate_air_combat_mission_network(size, seed=seed)
        off = make_coverage_off_twin(on)
        on_bundles[size] = on
        hits = _coverage_disturbances(on, seed)
        paired[size] = hits
        for coverage, bundle in (("OFF", off), ("ON", on)):
            phi = compute_spatial_candidate_selectivity(bundle.network)
            batch = evaluate_spatial_disturbance_batch(
                bundle.network, bundle.initial_assignments, hits,
                policies=(FirstFitReconfiguration(),),
                feasibility_budget=budget, label=f"{size}_{coverage}")
            item = batch.conditional_recovery[0]
            rows.append(dict(类别="规模配对消融", 条件=f"{size}节点",
                             节点数=size, 覆盖=coverage,
                             样本数=batch.total_samples, 受扰数=batch.affected_samples,
                             phi最小=phi.phi_min, phi均值=phi.phi_mean,
                             phi最大=phi.phi_max,
                             A4=_local_resource_replacement_coverage(
                                 bundle.network, bundle.initial_assignments),
                             A5=_task_link_bypass_coverage(
                                 bundle.network, bundle.initial_assignments),
                             P_pot下界=item.p_pot_low,
                             P_pot上界=item.p_pot_upper, P_unk=item.p_unk,
                             策略=item.policy_name, P_act=item.p_act,
                             受扰恢复率=item.mean_affected_recovery,
                             R_rec=item.mean_r_rec))
    on = on_bundles[100]
    off = make_coverage_off_twin(on)
    for y_cut in (60.0, 95.0, 125.0):
        failed = tuple(node.node_id for node in on.network.nodes
                       if node.position[1] < y_cut
                       and on.node_roles[node.node_id] in ("UAV_STRIKE", "MANNED_MULTI"))
        disturbance = Disturbance(failed_nodes=failed)
        for coverage, bundle in (("OFF", off), ("ON", on)):
            batch = evaluate_spatial_disturbance_batch(
                bundle.network, bundle.initial_assignments, (disturbance,),
                policies=(FirstFitReconfiguration(),),
                feasibility_budget=budget,
                label=f"sector_{y_cut:g}_{coverage}")
            item = batch.conditional_recovery[0]
            rows.append(dict(类别="扇区渐进耗损", 条件=f"y_cut={y_cut:g}km",
                             节点数=100, 覆盖=coverage, 失效节点数=len(failed),
                             样本数=1, 受扰数=batch.affected_samples,
                             P_pot下界=item.p_pot_low,
                             P_pot上界=item.p_pot_upper, P_unk=item.p_unk,
                             策略=item.policy_name, P_act=item.p_act,
                             受扰恢复率=item.mean_affected_recovery,
                             R_rec=item.mean_r_rec))
    model = TransitionDelayModel(1.0, .05, .025)
    scenarios = tuple(Scenario(
        on.network, on.initial_assignments, disturbance=disturbance,
        horizon=12.0, max_reconfig_time=3.5,
        transition_delay_model=model, name=f"paired_{i + 1}")
        for i, disturbance in enumerate(paired[100])
        if any(not value for value in validate_configuration(
            on.network.apply_disturbance(disturbance),
            on.initial_assignments).task_valid.values()))
    policies = (NoReconfiguration(), FirstFitReconfiguration(),
                PrioritySwapReconfiguration(), SpatialNearestReconfiguration())
    evaluated = evaluate_policies_with_evidence(
        scenarios, policies, feasibility_budget=budget)
    for item in evaluated.reports:
        base = item.base_report
        rows.append(dict(类别="四策略时限对照", 条件="Coverage ON H=12 Tmax=3.5",
                         节点数=100, 覆盖="ON", 样本数=len(scenarios),
                         受扰数=len(scenarios), 策略=item.policy_name,
                         P_pot下界=item.p_pot_low,
                         P_pot上界=item.p_pot_upper, P_unk=item.p_unk,
                         P_act=base.p_act, P_eff=base.p_eff,
                         B4下界=item.realization_rate_low,
                         B4上界=item.realization_rate_upper,
                         受扰恢复率=base.mean_affected_recovery,
                         R_rec=base.mean_r_rec, Delta_R=base.mean_delta_r,
                         T_rec_s=base.mean_reconfig_time,
                         P_late=base.overtime_recovery_rate,
                         C_churn=base.mean_binding_churn,
                         S_keep=base.mean_healthy_preservation,
                         T_cpu_ms=base.mean_policy_compute_ms))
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
            rows.append(dict(类别="任务剖面恢复率", 条件=kind, 节点数=100,
                             覆盖="ON", 策略=type(policy).__name__,
                             受扰任务数=affected, 时限内恢复数=restored,
                             剖面恢复率=restored / affected if affected else None))
    headers = ("类别", "条件", "节点数", "覆盖", "样本数", "受扰数", "失效节点数",
               "phi最小", "phi均值", "phi最大", "A4", "A5",
               "P_pot下界", "P_pot上界", "P_unk", "策略", "P_act", "P_eff",
               "B4下界", "B4上界", "受扰恢复率", "R_rec", "Delta_R",
               "T_rec_s", "P_late", "C_churn", "S_keep", "T_cpu_ms",
               "受扰任务数", "时限内恢复数", "剖面恢复率")
    return _table(headers, rows), on


def _design_table(seed: int, seed_diag: int, seed_val: int, quick: bool):
    options = (dict(replicates=2, multi_wave_replicates=2,
                    scale_500_replicates=2, feasibility_budget=100,
                    scale_500_budget=100) if quick else {})
    result = run_design_optimization_validation(
        seed_net=seed, seed_diag=seed_diag, seed_val=seed_val, **options)
    rows: list[dict[str, Any]] = []
    for size, stats in ((100, result.static_100), (500, result.static_500)):
        for name in DESIGN_VARIANTS:
            item = stats[name]
            rows.append(dict(类别="静态构型", 工况="初始网络", 节点数=size,
                             构型=name, 资源数=item.num_resources,
                             E_active=item.active_edges, S容量=item.capacity_s,
                             D容量=item.capacity_d, A容量=item.capacity_a,
                             A2=item.a2, A3=item.a3, A4=item.a4,
                             A5=item.a5, 跨组边比=item.cross_group_link_ratio,
                             最大节点容量占比=item.max_node_capacity_share,
                             核心槽大容量占比=item.lead_slot_cap_ge2_share))
    for item in (result.diagnosis.adaptive, result.diagnosis.jamming):
        rows.append(dict(类别="独立诊断", 工况=item.label, 节点数=100,
                         构型="G_base", 样本数=item.samples,
                         NC2证不可行数=item.nc_infeasible_count,
                         P_pot下界=item.p_pot_low, P_pot上界=item.p_pot_upper,
                         P_unk=item.p_unk, 策略="SpatialNearestReconfiguration",
                         P_act=item.spatial_p_act, P_late=item.spatial_p_late,
                         R_rec=item.spatial_r_rec,
                         U_max=item.spatial_post_max_utilization,
                         C_churn=item.spatial_churn,
                         容量集中短板=result.diagnosis.capacity_concentration_bottleneck,
                         链路旁路短板=result.diagnosis.link_bypass_bottleneck))
    runtime = {(item.condition, item.variant, item.policy): item
               for item in result.runtime_gains}
    system = {(item.condition, item.variant, item.policy): item
              for item in result.system_gains}
    for item in result.condition_summaries:
        key = (item.condition, item.variant, item.policy)
        run = runtime.get(key)
        design = system.get(key)
        rows.append(dict(类别="冻结验证", 工况=item.condition,
                         节点数=item.num_nodes, 构型=item.variant,
                         策略=item.policy, 样本数=item.n,
                         P_pot下界=item.p_pot_low,
                         P_pot上界=item.p_pot_upper, P_unk=item.p_unk,
                         P_act=item.p_act, P_eff=item.p_eff,
                         rho_aff=item.mean_affected_recovery,
                         R_rec=item.mean_r_rec, Delta_R=item.mean_delta_r,
                         Q_final=item.mean_final_q, Q_min=item.mean_min_q,
                         C_churn=item.mean_churn, S_keep=item.mean_keep,
                         T_cpu_ms=item.mean_policy_compute_ms,
                         B4下界=item.b4_low, B4上界=item.b4_upper,
                         运行Delta_R=run.delta_r if run else None,
                         运行Delta_P_act=run.delta_p_act if run else None,
                         运行Delta_P_eff=run.delta_p_eff if run else None,
                         共享B4对FF=run.vs_first_fit_b4 if run else None,
                         潜力区间关系=design.potential_relation if design else None,
                         体系Delta_P_pot_low=design.delta_p_pot_low if design else None,
                         体系Delta_P_act=design.delta_sys_p_act if design else None,
                         体系Delta_R_rec=design.delta_sys_r_rec if design else None,
                         体系Delta_C_churn=design.delta_sys_churn if design else None,
                         体系Delta_Q_final=design.delta_sys_final_q if design else None,
                         体系Delta_Q_min=design.delta_sys_min_q if design else None,
                         四维支配=design.four_dim_dominance if design else None,
                         二维支配=design.two_dim_dominance if design else None))
    headers = ("类别", "工况", "节点数", "构型", "策略", "样本数", "资源数",
               "E_active", "S容量", "D容量", "A容量", "A2", "A3", "A4", "A5",
               "跨组边比", "最大节点容量占比", "核心槽大容量占比",
               "NC2证不可行数", "容量集中短板", "链路旁路短板",
               "P_pot下界", "P_pot上界", "P_unk", "P_act", "P_eff",
               "rho_aff", "R_rec", "Delta_R", "Q_final", "Q_min",
               "P_late", "U_max", "C_churn", "S_keep", "T_cpu_ms",
               "B4下界", "B4上界", "运行Delta_R", "运行Delta_P_act",
               "运行Delta_P_eff", "共享B4对FF", "潜力区间关系",
               "体系Delta_P_pot_low", "体系Delta_P_act", "体系Delta_R_rec",
               "体系Delta_C_churn", "体系Delta_Q_final", "体系Delta_Q_min",
               "四维支配", "二维支配")
    return _table(headers, rows), result


def _load_plotting():
    """仅实际绘图时导入可选 Matplotlib，并固定无界面后端。"""
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import font_manager, pyplot as plt
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                 "PingFang SC", "WenQuanYi Micro Hei", "DejaVu Sans"):
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


_ACADEMIC = {
    "blue": "#1f4e79", "teal": "#1b786c", "amber": "#d97724",
    "red": "#b83b3b", "purple": "#6b4c9a", "gray": "#7f8c8d",
    "pale": "#d9e1e8",
}
_POLICY_ZH = {
    "NoReconfiguration": "不重构(No)",
    "FirstFitReconfiguration": "首次适配(FF)",
    "PrioritySwapReconfiguration": "优先腾挪(PS)",
    "SpatialNearestReconfiguration": "空间近邻(SN)",
}
_ROLE_ZH = {
    "AEW_C2": "预警指挥", "MANNED_MULTI": "有人多用途",
    "UAV_SENSOR": "无人感知", "UAV_EDGE_C2": "无人边缘指控",
    "UAV_STRIKE": "无人打击", "random": "随机抽损",
}
_ARCH_ZH = {
    "concentrated": "集中承载", "dispersed": "均衡分散",
    "cross_linked": "跨簇连边",
}


def _academic_axis(ax, title: str, letter: str, *, boxed: bool = False) -> None:
    ax.set_facecolor("white")
    if not boxed:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=.6, alpha=.30)
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=11,
                 fontweight="bold", pad=10)


def _academic_legend(ax, **kwargs) -> None:
    ax.legend(frameon=True, facecolor="white", edgecolor=_ACADEMIC["pale"],
              framealpha=.92, fontsize=8, **kwargs)


def _bar_values(ax, bars, *, digits: int = 2, fontsize: int = 7) -> None:
    for bar in bars:
        height = bar.get_height()
        if math.isfinite(height):
            ax.annotate(f"{height:.{digits}f}",
                        (bar.get_x() + bar.get_width() / 2,
                         bar.get_y() + height),
                        xytext=(0, 3 if height >= 0 else -9),
                        textcoords="offset points", ha="center",
                        fontsize=fontsize, color="#3d464d")


def _academic_s1(plt, context):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4),
                            constrained_layout=True)
    fig.patch.set_facecolor("white")
    scales = context["scale_records"]
    x = list(range(len(scales)))
    n = [size for size, _ in scales]
    shared = [item for _, item in scales]
    stacks = (
        ("搜索证可行", "feasible_by_search", _ACADEMIC["blue"]),
        ("见证补充证可行", "feasible_by_witness_only", _ACADEMIC["teal"]),
        ("NC2 证不可行", "infeasible_by_nc", _ACADEMIC["amber"]),
    )
    bottom = [0.0] * len(x)
    for label, field, color in stacks:
        heights = [getattr(item, field) / len(item.evidence) for item in shared]
        axes[0].bar(x, heights, width=.55, bottom=bottom, color=color,
                    alpha=.72, label=label)
        bottom = [a + b for a, b in zip(bottom, heights)]
    for label, attr, style, color, marker in (
        ("原搜索未知率", "raw_p_unk", "--", _ACADEMIC["red"], "o"),
        ("融合未知率", "p_unk", "-", _ACADEMIC["blue"], "s"),
    ):
        ys = [getattr(item, attr) for item in shared]
        axes[0].plot(x, ys, linestyle=style, marker=marker, linewidth=2,
                     color=color, label=label, zorder=5)
        for xi, yi in zip(x, ys):
            axes[0].annotate(f"{yi:.2f}", (xi, yi), xytext=(0, 7),
                             textcoords="offset points", ha="center",
                             fontsize=7, color=color)
    axes[0].set_xticks(x, n)
    axes[0].set(xlabel="节点数", ylabel="样本占比", ylim=(0, 1.18))
    _academic_axis(axes[0], "20—500 节点证据构成与未决率", "a")
    _academic_legend(axes[0], loc="upper center",
                     bbox_to_anchor=(.5, -.13), ncol=3)

    selected = next(row for row in context["unknown"].rows
                    if row.budget == max(item.budget for item in context["unknown"].rows))
    policies = {item.policy: item for item in selected.policies}
    forest = [
        ("潜在可行率 P_pot", selected.p_pot_low, selected.p_pot_upper,
         _ACADEMIC["blue"], None),
        (_POLICY_ZH["PrioritySwapReconfiguration"],
         policies["PrioritySwapReconfiguration"].b4_low,
         policies["PrioritySwapReconfiguration"].b4_upper,
         _ACADEMIC["purple"], policies["PrioritySwapReconfiguration"].p_act),
        (_POLICY_ZH["FirstFitReconfiguration"],
         policies["FirstFitReconfiguration"].b4_low,
         policies["FirstFitReconfiguration"].b4_upper,
         _ACADEMIC["amber"], policies["FirstFitReconfiguration"].p_act),
        (_POLICY_ZH["NoReconfiguration"],
         policies["NoReconfiguration"].b4_low,
         policies["NoReconfiguration"].b4_upper,
         _ACADEMIC["gray"], policies["NoReconfiguration"].p_act),
    ]
    axes[1].axvspan(max(forest[1][1], forest[2][1]),
                    min(forest[1][2], forest[2][2]),
                    color=_ACADEMIC["pale"], alpha=.55, zorder=0)
    for yi, (label, low, high, color, success) in enumerate(forest):
        y = len(forest) - 1 - yi
        axes[1].hlines(y, low, high, linewidth=5, color=color, zorder=3)
        axes[1].vlines((low, high), y - .14, y + .14,
                       linewidth=1.7, color=color, zorder=3)
        count = "" if success is None else f" ({round(success * selected.total)}/{selected.total})"
        axes[1].text(1.04, y, f"[{low:.2f}, {high:.2f}]{count}",
                     va="center", fontsize=8, color="#3d464d")
    axes[1].set_yticks(range(4), [row[0] for row in reversed(forest)])
    axes[1].set(xlim=(0, 1.48), ylim=(-.55, 3.55),
                xlabel="证据区间")
    axes[1].text(.02, -.14,
                 f"预算 50/500/{selected.budget} 区间恒定；"
                 f"独立比较：{selected.conservative_ff_vs_ps}；"
                 f"共享分母：PS > FF",
                 transform=axes[1].transAxes, fontsize=7, va="top")
    _academic_axis(axes[1], "非零 UNKNOWN：保守重叠与共享判序", "b")
    return fig


def _academic_s2(plt, context):
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.8),
                            constrained_layout=True)
    fig.patch.set_facecolor("white")
    cases = (
        ("D1", "NoReconfiguration", "D1 资源失效"),
        ("D2", "FirstFitReconfiguration", "D2 首次适配死锁"),
        ("D2", "PrioritySwapReconfiguration", "D2 优先腾挪解锁"),
        ("D3_fast", "FirstFitReconfiguration", "D3 按时恢复"),
        ("D3_late", "FirstFitReconfiguration", "D3 超时恢复"),
        ("D4a_passive", "NoReconfiguration", "D4a 被动幸存"),
        ("D4a_active", "FirstFitReconfiguration", "D4a 主动重构"),
        ("D4c-1_sequential", "FirstFitReconfiguration", "D4c-1 顺序恢复"),
        ("D4c-1_cancelled", "FirstFitReconfiguration", "D4c-1 在途取消"),
    )
    index = {(item.case, item.policy): item
             for item in context["counterexamples"]}
    examples = [index[key, policy] for key, policy, _ in cases]
    ys = list(reversed(range(len(examples))))
    for y, row in zip(ys, examples):
        valid = [v for v in (row.m1a, row.m3, row.m4) if v is not None]
        axes[0].hlines(y, min(valid), max(valid),
                       color=_ACADEMIC["pale"], linewidth=3, zorder=1)
    for label, field, color, marker in (
        ("静态连通 M1a", "m1a", _ACADEMIC["blue"], "o"),
        ("期末满足 Q_final", "m3", _ACADEMIC["teal"], "^"),
        ("全过程韧性 R_rec", "m4", _ACADEMIC["red"], "D"),
    ):
        axes[0].scatter([getattr(row, field) for row in examples], ys,
                        color=color, marker=marker, s=43, zorder=3, label=label)
    axes[0].set_yticks(ys, [label for _, _, label in cases], fontsize=8)
    axes[0].set(xlim=(.32, 1.05), xlabel="指标值")
    _academic_axis(axes[0], "确定性反例的结构与全过程分离", "a")
    _academic_legend(axes[0], loc="upper center",
                     bbox_to_anchor=(.5, -.10), ncol=3)

    chosen = [item for item in context["baseline_batch"].b3
              if item.group == "B3b"
              and item.condition in ("hub", "multi_wave")
              and item.policy == "FirstFitReconfiguration"]
    by_condition = {(item.condition, item.architecture): item for item in chosen}
    architectures = ("concentrated", "dispersed", "cross_linked")
    positions = list(range(6))
    ordered = [by_condition[condition, arch]
               for condition in ("hub", "multi_wave")
               for arch in architectures]
    static = [row.m1a for row in ordered]
    dynamic = [row.m4 for row in ordered]
    for values, offset, color, label in (
        (static, -.19, _ACADEMIC["blue"], "静态连通 M1a"),
        (dynamic, .19, _ACADEMIC["amber"], "动态韧性 R_rec"),
    ):
        bars = axes[1].bar([x + offset for x in positions], values,
                           width=.36, color=color, label=label)
        for i, bar in enumerate(bars):
            group = i // 3
            ranks = sorted(values[group * 3:group * 3 + 3], reverse=True)
            rank = ranks.index(values[i]) + 1
            axes[1].annotate(f"{values[i]:.2f} #{rank}",
                             (bar.get_x() + bar.get_width() / 2,
                              bar.get_height()), xytext=(0, 3),
                             textcoords="offset points", ha="center",
                             fontsize=6.8)
    axes[1].axvline(2.5, color=_ACADEMIC["gray"], linestyle="--", linewidth=.8)
    axes[1].set_xticks(positions, [_ARCH_ZH[row.architecture] for row in ordered],
                       rotation=25, ha="right", fontsize=8)
    axes[1].set(ylabel="比例", ylim=(0, 1.11))
    axes[1].text(1, 1.06, "枢纽节点打击", ha="center", fontsize=8)
    axes[1].text(4, 1.06, "三波连续打击", ha="center", fontsize=8)
    hub = context["hub"]
    axes[1].text(.02, -.13,
                 f"hub {hub.replicates} 种子并列破除反转：FF "
                 f"{hub.reversal_first_fit_count}/{hub.replicates}；PS "
                 f"{hub.reversal_priority_swap_count}/{hub.replicates}",
                 transform=axes[1].transAxes, fontsize=7)
    _academic_axis(axes[1], "三构型静态排序与动态秩反转", "b")
    _academic_legend(axes[1], loc="upper left")
    return fig


def _academic_s3(plt, context):
    corr = context["correlation"]
    matrix = [[math.nan if value is None else value for value in row]
              for row in corr.matrix]
    codes = [spec.code for spec in INDICATOR_SPECS]
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e6e8eb")
    fig, ax = plt.subplots(figsize=(11.8, 10.5), constrained_layout=True)
    fig.patch.set_facecolor("white")
    image = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1)
    for i, row in enumerate(corr.matrix):
        for j, value in enumerate(row):
            ax.text(j, i, "—" if value is None else f"{value:.2f}",
                    ha="center", va="center", fontsize=6.3,
                    color="white" if value is not None and abs(value) >= .65
                    else "#4a5157")
    ax.set_xticks(range(20), codes, rotation=90)
    ax.set_yticks(range(20), codes)
    ax.set_xticks([v + .5 for v in range(19)], minor=True)
    ax.set_yticks([v + .5 for v in range(19)], minor=True)
    ax.grid(which="minor", color="white", linewidth=.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for edge in (4.5, 9.5, 14.5):
        ax.axvline(edge, color="#25313a", linewidth=1.8)
        ax.axhline(edge, color="#25313a", linewidth=1.8)
    _academic_axis(ax, "规范融合证据：20×20 Spearman 秩相关", "a",
                   boxed=True)
    fig.colorbar(image, ax=ax, shrink=.78, label="Spearman 秩相关系数")
    return fig


def _academic_s4(plt, context):
    sens = context["sensitivity"]
    factors = tuple(item.name for item in sens.factors)
    factor_zh = {
        "capacity_redundancy": "容量冗余提升",
        "architecture_dispersion_contrast": "承载分散对比",
        "cross_link_topology_contrast": "跨簇拓扑对比",
        "attack_intensity": "打击强度递增",
        "deadline_only": "仅收紧时限",
        "transition_delay_only": "仅增切换时延",
    }
    codes = [spec.code for spec in INDICATOR_SPECS]
    by_key = {(item.factor, item.indicator_code): item for item in sens.entries}
    raw = [[by_key[factor, code].delta for factor in factors] for code in codes]
    colors = []
    for row in raw:
        maximum = max((abs(value) for value in row if value is not None), default=0)
        colors.append([math.nan if value is None else
                       value / maximum if maximum else 0.0 for value in row])
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e6e8eb")
    fig, ax = plt.subplots(figsize=(11.8, 9.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    image = ax.imshow(colors, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i, code in enumerate(codes):
        for j, factor in enumerate(factors):
            item = by_key[factor, code]
            value = item.delta
            if value is None:
                label = "N/A"
            elif value == 0:
                label = "0"
            else:
                suffix = "s" if item.unit == "s" else "ms" if item.unit == "ms" else ""
                precision = 3 if abs(value) < .005 else 2
                label = f"{value:+.{precision}f}{suffix}"
            ax.text(j, i, label, ha="center", va="center", fontsize=7,
                    color="white" if math.isfinite(colors[i][j])
                    and abs(colors[i][j]) >= .65 else "#6f777d"
                    if value == 0 else "#3d464d")
    ax.set_xticks(range(len(factors)),
                  [factor_zh.get(factor, factor) for factor in factors],
                  rotation=25, ha="right")
    ax.set_yticks(range(20),
                  [f"{code} ({'s' if code == 'C4' else 'ms' if code == 'D5' else '比例'})"
                   for code in codes])
    ax.set_xticks([v + .5 for v in range(5)], minor=True)
    ax.set_yticks([v + .5 for v in range(19)], minor=True)
    ax.grid(which="minor", color="white", linewidth=.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for edge in (4.5, 9.5, 14.5):
        ax.axhline(edge, color="#25313a", linewidth=1.8)
    _academic_axis(ax, "按指标逐行归一化着色；格内为原始变化量", "a",
                   boxed=True)
    fig.colorbar(image, ax=ax, shrink=.75,
                 label="本指标行内归一化变化量")
    return fig


def _academic_s5(plt, context):
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.6),
                            constrained_layout=True)
    fig.patch.set_facecolor("white")
    on = context["mission_100"]
    net = on.network
    ax = axes[0, 0]
    for left, right, color, label in (
        (15, 45, "#eaf0f4", "后方预警区"),
        (85, 120, "#edf3ee", "中段有人区"),
        (135, 185, "#f7f1e9", "前沿无人区"),
        (175, 196, "#f3ecec", "目标区"),
    ):
        ax.axvspan(left, right, color=color, alpha=.7, zorder=0)
        ax.text((left + right) / 2, 197, label, ha="center",
                va="top", fontsize=7, color="#51606a")
    nodes = {node.node_id: node for node in net.nodes}
    for link in net.links:
        if link.enabled:
            start, end = nodes[link.source], nodes[link.target]
            ax.annotate("", xy=end.position, xytext=start.position,
                        arrowprops=dict(arrowstyle="->", lw=.38,
                                        color="#adb9c2", alpha=.20),
                        zorder=1)
    role_colors = {
        "AEW_C2": _ACADEMIC["blue"], "MANNED_MULTI": "#477eae",
        "UAV_SENSOR": _ACADEMIC["teal"],
        "UAV_EDGE_C2": _ACADEMIC["amber"],
        "UAV_STRIKE": _ACADEMIC["red"],
    }
    for role, color in role_colors.items():
        members = [node for node in net.nodes if on.node_roles[node.node_id] == role]
        ax.scatter([node.position[0] for node in members],
                   [node.position[1] for node in members],
                   s=24, color=color, label=_ROLE_ZH[role], zorder=3)
    mission_zh = {"SEAD_TST": "压制打击目标", "DCA_OCA": "制空目标",
                  "ISR_STRIKE": "侦察打击目标"}
    for mission, marker in (("SEAD_TST", "*"), ("DCA_OCA", "D"),
                            ("ISR_STRIKE", "x")):
        tasks = [task for task in net.tasks if task.mission_type == mission]
        ax.scatter([task.target_position[0] for task in tasks],
                   [task.target_position[1] for task in tasks],
                   marker=marker, s=38, label=mission_zh[mission],
                   color="#202b34", zorder=4)
    from matplotlib.patches import Circle
    ax.add_patch(Circle((165, 100), 25, fill=False, edgecolor=_ACADEMIC["red"],
                        linewidth=1.5, linestyle="--", zorder=5,
                        label="压制半径 25 km"))
    ax.set(xlim=(0, 200), ylim=(0, 200), xlabel="横向距离 / km",
           ylabel="纵向距离 / km", aspect="equal")
    _academic_axis(ax, "100 节点空间部署与压制区", "a", boxed=True)
    _academic_legend(ax, loc="lower left", ncol=2)

    ax = axes[0, 1]
    roles = context["role_strikes"]
    positions = list(range(len(roles)))
    series = (
        ("静态连通 M1a", [item.mean_m1a for item in roles],
         _ACADEMIC["blue"]),
        ("无重构韧性 R_no", [
            next(row.mean_r_rec for row in item.conditional_recovery
                 if row.policy_name == "NoReconfiguration")
            for item in roles], _ACADEMIC["gray"]),
        ("重构韧性 R_rec", [
            next(row.mean_r_rec for row in item.conditional_recovery
                 if row.policy_name == "FirstFitReconfiguration")
            for item in roles], _ACADEMIC["teal"]),
    )
    for i, (label, values, color) in enumerate(series):
        bars = ax.bar([x + (i - 1) * .23 for x in positions], values,
                      width=.22, color=color, label=label)
        _bar_values(ax, bars)
    ax.set_xticks(positions, [_ROLE_ZH[item.label] for item in roles],
                  rotation=15, ha="right")
    ax.set(ylabel="指标值", ylim=(0, 1.15))
    _academic_axis(ax, "等量 k=10 角色定向打击", "b")
    _academic_legend(ax, loc="upper left", ncol=2)

    ax = axes[1, 0]
    rows = context["coverage_table"].rows
    sector = [row for row in rows if row.get("类别") == "扇区渐进耗损"]
    ordered = {cover: sorted(
        (row for row in sector if row["覆盖"] == cover),
        key=lambda row: float(row["条件"].split("=")[1][:-2]))
        for cover in ("OFF", "ON")}
    xs = [float(row["条件"].split("=")[1][:-2]) for row in ordered["OFF"]]
    for cover, color, style in (
        ("OFF", _ACADEMIC["blue"], "--"),
        ("ON", _ACADEMIC["red"], "-"),
    ):
        chosen = ordered[cover]
        for field, marker, alpha, label in (
            ("受扰恢复率", "o", 1.0, "受扰恢复率 ρ_aff"),
            ("R_rec", "s", .75, "全过程韧性 R_rec"),
        ):
            ax.plot(xs, [row[field] for row in chosen], marker=marker,
                    linestyle=style, color=color, alpha=alpha,
                    linewidth=2, label=f"{cover} {label}")
    ax.fill_between(xs, [row["受扰恢复率"] for row in ordered["OFF"]],
                    [row["受扰恢复率"] for row in ordered["ON"]],
                    color=_ACADEMIC["pale"], alpha=.55)
    for x, label in zip(xs, ("近邻充足重合", "边界未决 [0,1]",
                             "超射程 NC2 证伪")):
        ax.axvline(x, linestyle="--", linewidth=.7,
                   color=_ACADEMIC["gray"], alpha=.45)
        ax.text(x, 1.08, label, ha="center", fontsize=7, color="#4b5660")
    ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.set(xlabel="执行平台耗损边界 y_cut / km", ylabel="比例",
           xlim=(51, 134), ylim=(0, 1.16))
    _academic_axis(ax, "覆盖包线 OFF/ON 三阶段分离", "c")
    _academic_legend(ax, loc="lower left", ncol=2)

    ax = axes[1, 1]
    policy_order = tuple(_POLICY_ZH)
    policy_rows = {row["策略"]: row for row in rows
                   if row.get("类别") == "四策略时限对照"}
    series = (
        ("时限内完整恢复率 P_act", "P_act", _ACADEMIC["blue"]),
        ("全过程韧性 R_rec", "R_rec", _ACADEMIC["teal"]),
        ("超时率 P_late", "P_late", _ACADEMIC["amber"]),
    )
    for i, (label, field, color) in enumerate(series):
        bars = ax.bar([x + (i - 1) * .23 for x in range(4)],
                      [policy_rows[policy][field] for policy in policy_order],
                      width=.22, color=color, label=label)
        _bar_values(ax, bars)
    ax.set_xticks(range(4), [_POLICY_ZH[name] for name in policy_order],
                  rotation=15, ha="right")
    ax.set(ylabel="比例", ylim=(0, 1.18))
    _academic_axis(ax, "紧时限四策略恢复对照", "d")
    _academic_legend(ax, loc="upper left", ncol=2)
    return fig


def _academic_s6(plt, context):
    design = context["design"]
    names = tuple(DESIGN_VARIANTS)
    stats = design.static_100
    records = {(item.condition, item.variant, item.policy): item
               for item in design.condition_summaries}
    gains = {(item.condition, item.variant, item.policy): item
             for item in design.system_gains}
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2),
                            constrained_layout=True)
    fig.patch.set_facecolor("white")
    palette = _ACADEMIC
    ax = axes[0, 0]
    static_series = (
        ("核心槽 cap≥2 占比",
         [stats[name].lead_slot_cap_ge2_share for name in names],
         palette["blue"]),
        ("关键链路绕行率 A5", [stats[name].a5 for name in names],
         palette["teal"]),
        ("跨组启用边比", [stats[name].cross_group_link_ratio for name in names],
         palette["amber"]),
    )
    for i, (label, values, color) in enumerate(static_series):
        bars = ax.bar([x + (i - 1) * .24 for x in range(5)], values,
                      width=.23, color=color, label=label)
        _bar_values(ax, bars)
    ax.set_xticks(range(5), names)
    ax.set(ylabel="比例", ylim=(0, 1.17))
    _academic_axis(ax, "五构型同预算静态短板", "a")
    _academic_legend(ax, loc="upper left", ncol=2)

    ax = axes[0, 1]
    conditions = (("V_A2_adaptive_strike_k14", "重打击 R_rec"),
                  ("V_B_paired_ew_jamming", "区域压制 P_act"))
    for policy, offset, color, label in (
        ("FirstFitReconfiguration", -.18, palette["amber"],
         _POLICY_ZH["FirstFitReconfiguration"]),
        ("SpatialNearestReconfiguration", .18, palette["teal"],
         _POLICY_ZH["SpatialNearestReconfiguration"]),
    ):
        vals = []
        for condition, _ in conditions:
            field = "mean_r_rec" if condition.startswith("V_A2") else "p_act"
            vals.extend(getattr(records[condition, name, policy], field)
                        for name in names)
        bars = ax.bar([x + offset for x in range(10)], vals,
                      width=.34, color=color, label=label)
        _bar_values(ax, bars, fontsize=6)
    ax.axvline(4.5, color=palette["gray"], linestyle="--", linewidth=.8)
    ax.set_xticks(range(10), names * 2, rotation=35, ha="right")
    ax.text(2, 1.09, "重打击 k=14：动态韧性", ha="center", fontsize=8)
    ax.text(7, 1.09, "区域压制：完整恢复率", ha="center", fontsize=8)
    ax.set(ylabel="比例", ylim=(0, 1.17))
    _academic_axis(ax, "单波冻结验证的双因素分化", "b")
    _academic_legend(ax, loc="lower center",
                     bbox_to_anchor=(.5, 1.02), ncol=2)

    ax = axes[1, 0]
    multi = "V_C_multi_wave"
    series = (
        ("首次适配 P_act", "FirstFitReconfiguration", "p_act",
         palette["amber"]),
        ("空间近邻 P_act", "SpatialNearestReconfiguration", "p_act",
         palette["teal"]),
        ("空间近邻 ρ_aff", "SpatialNearestReconfiguration",
         "mean_affected_recovery", palette["purple"]),
    )
    for i, (label, policy, field, color) in enumerate(series):
        bars = ax.bar([x + (i - 1) * .24 for x in range(5)],
                      [getattr(records[multi, name, policy], field)
                       for name in names],
                      width=.23, color=color, label=label)
        _bar_values(ax, bars)
    ax.set_xticks(range(5), names)
    ax.set(ylabel="比例", ylim=(0, 1.18))
    _academic_axis(ax, "三波对抗：2×2 正交协同阶梯", "c")
    _academic_legend(ax, loc="upper left", ncol=2)

    ax = axes[1, 1]
    comparisons = (
        ("V_A1_adaptive_strike_k10", "轻打击"),
        ("V_A2_adaptive_strike_k14", "重打击"),
        ("V_B_paired_ew_jamming", "区域压制"),
        ("V_C_multi_wave", "三波对抗"),
    )
    variants = names[1:]
    colors = (palette["blue"], palette["amber"],
              palette["teal"], palette["purple"])
    for i, (variant, color) in enumerate(zip(variants, colors)):
        vals = [gains[condition, variant,
                      "SpatialNearestReconfiguration"].delta_sys_r_rec
                for condition, _ in comparisons]
        bars = ax.bar([x + (i - 1.5) * .19 for x in range(4)],
                      [math.nan if value is None else value for value in vals],
                      width=.18, color=color, label=variant)
        _bar_values(ax, bars, digits=3, fontsize=6)
    ax.axhline(0, color="#2b3339", linewidth=1)
    ax.set_xticks(range(4), [label for _, label in comparisons])
    ax.set(ylabel="相对 G_base 的体系 Δ_sys R_rec")
    _academic_axis(ax, "受控设计的体系净韧性增益", "d")
    _academic_legend(ax, loc="upper left", ncol=2)
    return fig


def _academic_s7(plt, context):
    design = context["design"]
    names = tuple(DESIGN_VARIANTS)
    condition = "V_D_scale_500_adaptive_k65"
    policies = ("FirstFitReconfiguration", "PrioritySwapReconfiguration",
                "SpatialNearestReconfiguration")
    short = ("FF", "PS", "SN")
    colors = (_ACADEMIC["blue"], _ACADEMIC["amber"],
              _ACADEMIC["teal"])
    records = {(item.variant, item.policy): item
               for item in design.condition_summaries
               if item.condition == condition}
    gains = {(item.variant, item.policy): item
             for item in design.system_gains if item.condition == condition}
    fig = plt.figure(figsize=(14.6, 5.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    outer = fig.add_gridspec(1, 2, width_ratios=(1, 1.1))
    left = fig.add_subplot(outer[0])
    right = outer[1].subgridspec(2, 1, hspace=.12)
    upper = fig.add_subplot(right[0])
    lower = fig.add_subplot(right[1], sharex=upper)
    for i, (policy, code, color) in enumerate(zip(policies, short, colors)):
        x = [j + (i - 1) * .25 for j in range(5)]
        vals = [records[name, policy] for name in names]
        base = [records[name, "NoReconfiguration"].mean_r_rec for name in names]
        left.bar(x, base, width=.23, color=_ACADEMIC["pale"], alpha=.75,
                 label="无重构 R_no" if i == 0 else None)
        top = left.bar(x, [item.mean_delta_r for item in vals], bottom=base,
                       width=.23, color=color, label=f"{code} 运行 ΔR")
        for bar, item in zip(top, vals):
            left.annotate(f"{item.mean_r_rec:.2f}",
                          (bar.get_x() + bar.get_width() / 2,
                           item.mean_r_rec), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=6)
    for j, name in enumerate(names):
        record = records[name, "SpatialNearestReconfiguration"]
        gain = gains.get((name, "SpatialNearestReconfiguration"))
        text = (f"P_pot=[{record.p_pot_low:.0f},"
                f"{record.p_pot_upper:.0f}]")
        if gain is not None and gain.delta_sys_r_rec is not None:
            text += f"\nSN Δ_sys R={gain.delta_sys_r_rec:+.2f}"
        left.text(j, .85, text, ha="center", fontsize=6.5)
    left.set_xticks(range(5), names)
    left.set(ylabel="全过程韧性", ylim=(0, 1.19))
    _academic_axis(left, "500 节点五构型动态韧性分解", "a")
    _academic_legend(left, loc="upper center", ncol=2)

    for i, (policy, code, color) in enumerate(zip(policies, short, colors)):
        first_x = [j + (i - 1) * .26 - .055 for j in range(5)]
        second_x = [j + (i - 1) * .26 + .055 for j in range(5)]
        vals = [records[name, policy] for name in names]
        upper.bar(first_x, [item.p_act for item in vals], width=.105,
                  color=color, label=f"{code} P_act")
        upper.bar(second_x, [item.mean_affected_recovery for item in vals],
                  width=.105, color=color, alpha=.48, hatch="//",
                  label=f"{code} ρ_aff")
        lower.bar([j + (i - 1) * .25 for j in range(5)],
                  [item.mean_policy_compute_ms for item in vals],
                  width=.23, color=color, label=code)
    upper.set(ylabel="恢复率", ylim=(0, 1.14))
    upper.tick_params(axis="x", labelbottom=False)
    _academic_axis(upper, "时限内完整与受扰任务恢复", "b")
    upper.text(.02, .95,
               "深蓝=FF  琥珀=PS  青绿=SN；实色=P_act  斜线=ρ_aff",
               transform=upper.transAxes, fontsize=7.5, va="top",
               color="#3d464d")
    lower.axhline(50, color=_ACADEMIC["red"], linestyle="--",
                  linewidth=.9, label="50 ms 参考线")
    lower.set_xticks(range(5), names)
    lower.set(ylabel="单次求解 / ms")
    _academic_axis(lower, "策略求解耗时", "b-续")
    lower.annotate("50 ms 参考线", (4.45, 50), xytext=(0, 4),
                   textcoords="offset points", ha="right",
                   color=_ACADEMIC["red"], fontsize=7)
    return fig


def _render_figures_publication(context: Mapping[str, Any],
                                formats: tuple[str, ...]):
    try:
        plt = _load_plotting()
    except ImportError:
        return {}, ("matplotlib 未安装；已跳过科研配图。",)
    figures = (
        _academic_s1(plt, context), _academic_s2(plt, context),
        _academic_s3(plt, context), _academic_s4(plt, context),
        _academic_s5(plt, context), _academic_s6(plt, context),
        _academic_s7(plt, context),
    )
    rendered: dict[str, bytes] = {}
    try:
        for name, figure in zip(FIGURE_NAMES, figures):
            for fmt in formats:
                buffer = io.BytesIO()
                figure.savefig(buffer, format=fmt, dpi=300,
                               bbox_inches="tight", facecolor="white")
                rendered[f"{name}.{fmt}"] = buffer.getvalue()
    finally:
        for figure in figures:
            plt.close(figure)
    return rendered, ()


def _csv_bytes(table: _Table) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(table.headers)
    for row in table.rows:
        writer.writerow(["" if row.get(name) is None else row[name]
                         for name in table.headers])
    return buffer.getvalue().encode("utf-8-sig")


def _compact_md(headers: tuple[str, ...], rows: Iterable[Iterable[Any]]) -> str:
    """正文紧凑列用三位小数；完整列与精度留在 CSV/JSON。"""
    if len(headers) > 11:
        raise ValueError("report table is too wide")
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for values in rows:
        cells = []
        for value in values:
            if value is None:
                cells.append("—")
            elif isinstance(value, float):
                cells.append(f"{value:.3f}")
            else:
                cells.append(str(value).replace("|", "\\|").replace("\n", " "))
        if len(cells) != len(headers):
            raise AssertionError("compact table width mismatch")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _interval(low: float | None, high: float | None) -> str:
    return "—" if low is None or high is None else f"[{low:.3f}, {high:.3f}]"


def _report_publication(tables: Mapping[str, _Table],
                        context: Mapping[str, Any],
                        figures: Mapping[str, bytes],
                        warnings_list: tuple[str, ...], *,
                        seed: int, seed_diag: int,
                        seed_val: int, quick: bool) -> str:
    def csv_link(i: int) -> str:
        return f"[下载完整 CSV](assets/csv/{CSV_NAMES[i]})"

    def image_link(i: int, caption: str) -> str:
        path = FIGURE_NAMES[i] + ".png"
        return f"![{caption}](assets/figures/{path})" if path in figures else ""

    data = {i: tables[CSV_NAMES[i]].rows for i in range(8)}
    scale = context["scale_records"]
    unknown = context["unknown"]
    corr = context["correlation"]
    sens = context["sensitivity"]
    hub = context["hub"]
    design = context["design"]
    sections: list[str] = [
        "# 分布式杀伤网动态重构能力评价模型与全流程实验汇总",
        f"网络种子 {seed}；诊断种子 {seed_diag}；冻结验证种子 {seed_val}。"
        f"模式：{'快速校验' if quick else '标准全量复现'}。"
        "正文表格保留三位小数；完整列与计算精度见 CSV/JSON。",
        "## 1. 研究背景与总体架构概述",
        "研究对象是节点、资源与有向连接受损后的异构功能网络。"
        "原型包含四项核心内容：网络和任务形式化建模、可行性证据判定、"
        "因果离散事件重构仿真、结构与运行效果分层评价。"
        "规模验证覆盖 500 节点、1500 功能资源；这些是研究实验规模，"
        "不代表实装系统性能。",
        "## 2. 动态重构能力形式化评价模型",
        "### 2.1 三层五角色网络与任务链",
        "功能链为感知 S→决策 D→执行 A。五类平台角色为预警指挥、"
        "有人多用途、无人感知、无人边缘指控、无人打击。"
        "物理候选边与受控启用边分离，使用直接有向连接或同节点协作：",
        r"$$E_{\mathrm{active}}\subseteq E_{\mathrm{phys}},\qquad "
        r"S\rightarrow D\rightarrow A.$$",
        "全部任务联合检查功能类型、节点及资源可用性、有向连接和容量。"
        "感知与执行资源须满足目标的闭边界空间覆盖：",
        r"$$\|x_r-z_m\|_2\leq L_{r,f},\qquad f\in\{S,A\}.$$",
        "### 2.2 因果离散事件、任务韧性与切换时延",
        "单波记录扰动、决策完成和配置生效时刻；多波在新扰动抵达时复核"
        "在途方案，若失效则记录 CANCELLED。配置生效前不产生恢复效果。",
        r"$$Q(t)=\frac{\sum_m w_m s_m(t)}{\sum_m w_m},\qquad "
        r"s_m(t)\in\{0,1\}.$$",
        r"$$R=\frac{1}{H}\int_0^H Q(t)\,\mathrm{d}t"
        r"=\frac{1}{H}\sum_i Q_i(t_{i+1}-t_i),\qquad"
        r"\Delta R=R_{\mathrm{rec}}-R_{\mathrm{no}}.$$",
        "事件区间内 Q 恒定。A-3 验证集使用跨规模归一化的参数时延：",
        r"$$T_{\mathrm{act}}=T_{\mathrm{decision}}+T_{\mathrm{base}}"
        r"+\beta(N)N_{\mathrm{changed}}+0.025\overline d_{\mathrm{shift}},"
        r"\qquad \beta(N)=0.05\frac{100}{N}.$$",
        "### 2.3 参考策略、预算与冻结可行性证据",
        "参考策略依次为不重构(No)、首次适配(FF)、优先腾挪(PS)和空间近邻(SN)。"
        "SN 为受扰任务分配检查配额，并跳过已占满资源；单次候选检查总上限为 2000。"
        "NC2 容量链必要条件只能严格证伪；预算回溯和跨策略合法完整见证"
        "共同构成冻结证据池。预算耗尽且未证实时保留 UNKNOWN：",
        r"$$P_{\mathrm{pot}}\in\left[\frac{F}{N},\frac{F+U}{N}\right],"
        r"\qquad B4_\pi\in\left[\frac{S_\pi}{F+U},"
        r"\frac{S_\pi}{F}\right]\quad(F>0).$$",
        "其中 F 为已证可行数、U 为未决数、S 为策略时限内完整成功数；"
        "F=0 时 B4 区间未定义。",
        "## 3. 20 项一级/二级指标与两类效果提升指标",
        f"表 3-1 汇总 A 潜力、B 恢复、C 韧性、D 代价共 20 项指标，"
        f"并单列运行层与体系层效果提升定义。{csv_link(0)}",
        "### 表 3-1　指标定义与量纲",
        _compact_md(tuple(tables[CSV_NAMES[0]].headers),
                    ([row.get(h) for h in tables[CSV_NAMES[0]].headers]
                     for row in data[0])),
        "运行层与同构型 No 对照；体系层与同策略 G_base 对照。"
        "潜力区间仅在严格分离时判序；四维 Pareto 支配需共享有效样本索引，"
        "二维判序使用全样本。",
        "## 4. 实验一：可行性证据融合与规范相关性/敏感性",
        f"表 4-1 展示原搜索与融合证据在 20—500 节点的对照。{csv_link(1)}",
        "### 表 4-1　规模证据收敛",
        _compact_md(
            ("节点", "样本", "原 P_pot", "原 P_unk", "融合 P_pot",
             "融合 P_unk", "搜索可行", "见证补充", "NC2 不可行", "墙钟/ms"),
            ((size, len(item.evidence),
              _interval(item.raw_p_pot_low, item.raw_p_pot_upper),
              item.raw_p_unk, _interval(item.p_pot_low, item.p_pot_upper),
              item.p_unk, item.feasible_by_search,
              item.feasible_by_witness_only, item.infeasible_by_nc,
              next(row["批次总墙钟ms"] for row in data[1]
                   if row["类别"] == "规模基准"
                   and row["条件"] == f"{size}节点"))
             for size, item in scale)),
        "### 表 4-2　非零 UNKNOWN 与共享分母 B4",
        _compact_md(
            ("预算", "策略", "P_pot", "P_unk", "P_act", "B4",
             "共享判序", "独立区间判序"),
            ((row["预算"], _POLICY_ZH[row["策略"]],
              _interval(row["融合P_pot下界"], row["融合P_pot上界"]),
              row["融合P_unk"], row["P_act"],
              _interval(row["B4下界"], row["B4上界"]),
              row["共享FF对PS"], row["独立区间FF对PS"])
             for row in data[1] if row["类别"] == "正预算非零UNKNOWN")),
        image_link(0, "图 S1　可行性证据构成与 B4 区间"),
    ]
    codes = tuple(spec.code for spec in INDICATOR_SPECS)
    pairs = (("A1", "B1"), ("A2", "A3"), ("A4", "A5"),
             ("B1", "C1"), ("C1", "C2"), ("D1", "D2"))
    pair_rows = [("秩相关", f"{a}—{b}", None, None,
                  corr.matrix[codes.index(a)][codes.index(b)], "Spearman ρ")
                 for a, b in pairs]
    range_rows = [("结构极差", item.code, item.minimum, item.maximum,
                   item.maximum - item.minimum, "最大−最小")
                  for item in corr.structural_ranges
                  if item.minimum is not None and item.maximum is not None]
    sections.extend([
        f"规范融合口径包括 {len(corr.conditions)} 个条件、"
        f"{len(set(corr.structure_signatures))} 种真结构签名。"
        f"表 4-3 选列核心配对与结构极差；完整 20×20 矩阵见 {csv_link(3)}。",
        "### 表 4-3　核心相关性与真结构极差",
        _compact_md(("类型", "指标/配对", "低值", "高值", "ρ/极差", "口径"),
                    pair_rows + range_rows),
        image_link(2, "图 S3　20×20 规范 Spearman 相关矩阵"),
    ])
    factor_zh = {
        "capacity_redundancy": "容量冗余提升",
        "architecture_dispersion_contrast": "承载分散对比",
        "cross_link_topology_contrast": "跨簇拓扑对比",
        "attack_intensity": "打击强度递增",
        "deadline_only": "仅收紧时限",
        "transition_delay_only": "仅增切换时延",
    }
    factor_rows = []
    for factor in tuple(item.name for item in sens.factors):
        candidates = [item for item in sens.entries
                      if item.factor == factor and item.delta is not None]
        selected = max(candidates, key=lambda item: abs(item.delta))
        factor_rows.append((factor_zh.get(factor, factor),
                            selected.indicator_code, selected.low_value,
                            selected.high_value, selected.delta,
                            selected.unit, selected.response))
    sections.extend([
        f"表 4-4 每个正交因素选取绝对变化最大的响应指标，"
        f"完整 120 行明细见 {csv_link(4)}。",
        "### 表 4-4　六组正交因素的关键响应",
        _compact_md(("因素", "指标", "低值", "高值", "变化量",
                     "量纲", "响应"), factor_rows),
        image_link(3, "图 S4　逐行归一化色阶及原始变化量"),
        "**本章实验小结。** 500 节点原搜索未知率"
        f" {scale[-1][1].raw_p_unk:.3f}，融合后 {scale[-1][1].p_unk:.3f}；"
        f"正预算切片保留 {unknown.rows[-1].unknown_count}"
        f"/{unknown.rows[-1].total} 个未决场景。",
        "## 5. 实验二：静态基线不可替代性与构型秩反转",
        f"表 5-1 展示确定性诊断反例。{csv_link(2)}",
        "### 表 5-1　D1—D4c 核心诊断量",
        _compact_md(
            ("条件", "策略", "M1a", "M1b", "M2", "Q_final",
             "R_rec", "ΔR", "C_churn", "CANCELLED"),
            ((row["条件"], _POLICY_ZH.get(row["策略"], row["策略"]),
              row["M1a"], row["M1b"], row["M2"], row["Q_final"],
              row["R_rec"], row["Delta_R"], row["C_churn"],
              row["CANCELLED"])
             for row in data[2] if row["类别"] == "1B-I反例")),
        "### 表 5-2　三构型 hub / multi_wave 秩反转",
        _compact_md(
            ("扰动", "构型", "M1a", "M1b", "M2", "R_rec",
             "ΔR", "P_act", "FF 反转", "PS 反转"),
            ((row["条件"], _ARCH_ZH.get(row["构型"], row["构型"]),
              row["M1a"], row["M1b"],
              _interval(row["M2下界"], row["M2上界"]),
              row["R_rec"], row["Delta_R"], row["P_act"],
              f"{hub.reversal_first_fit_count}/{hub.replicates}"
              if row["条件"] == "hub" else "—",
              f"{hub.reversal_priority_swap_count}/{hub.replicates}"
              if row["条件"] == "hub" else "—")
             for row in data[2]
             if row["类别"] == "1B-II三构型"
             and row["条件"] in ("hub", "multi_wave")
             and row["策略"] == "FirstFitReconfiguration")),
        image_link(1, "图 S2　静态连通度与动态韧性分离"),
        "**本章实验小结。** 同构型 hub 破除并列后的反转计数为"
        f" FF {hub.reversal_first_fit_count}/{hub.replicates}、"
        f"PS {hub.reversal_priority_swap_count}/{hub.replicates}；"
        "静态连通与全过程韧性须分别报告。",
    ])
    sections.extend([
        "## 6. 实验三：空战空间网络、角色打击与覆盖包线",
        f"完整结构、压制和角色打击数据见 {csv_link(5)}。",
        "### 表 6-1　30/100/500 节点空间网络结构",
        _compact_md(
            ("节点", "资源", "E_phys", "E_active", "平均边长/km",
             "跨组边比", "S容量", "D容量", "A容量", "A2", "A5"),
            ((row["节点数"], row["资源数"], row["E_phys"],
              row["E_active"], row["边长均值km"], row["跨组边比"],
              row["S容量"], row["D容量"], row["A容量"], row["A2"],
              row["A5"])
             for row in data[5] if row["类别"] == "规模结构")),
    ])
    strike_keys = [
        ("固定圆心压制", f"{zone} r=45km")
        for zone in ("后方", "中段", "前沿")
    ] + [("角色定向打击", role) for role in
         ("AEW_C2", "MANNED_MULTI", "UAV_SENSOR", "random")]
    strike_rows = []
    for category, condition in strike_keys:
        matching = [row for row in data[5]
                    if row["类别"] == category and row["条件"] == condition]
        no = next(row for row in matching
                  if row["策略"] == "NoReconfiguration")
        ff = next(row for row in matching
                  if row["策略"] == "FirstFitReconfiguration")
        strike_rows.append((_ROLE_ZH.get(condition, condition),
                            ff["样本数"], ff["p_impact"], ff["M1a"],
                            no["R_rec"], ff["R_rec"], ff["受扰恢复率"],
                            ff["P_act"], ff["P_unk"]))
    sections.extend([
        "### 表 6-2　代表性圆心压制与等数量角色打击",
        _compact_md(("条件", "样本", "p_impact", "M1a", "R_no",
                     "FF R_rec", "ρ_aff", "FF P_act", "P_unk"),
                    strike_rows),
        f"覆盖包线配对、渐进耗损与四策略数据见 {csv_link(6)}。",
        "### 表 6-3　Coverage OFF/ON 与紧时限恢复",
        _compact_md(
            ("类型", "条件", "覆盖", "策略", "P_pot", "P_unk",
             "P_act", "ρ_aff", "R_rec", "P_late"),
            ((row["类别"], row["条件"], row["覆盖"],
              _POLICY_ZH.get(row["策略"], row["策略"]),
              _interval(row["P_pot下界"], row["P_pot上界"]),
              row["P_unk"], row["P_act"], row["受扰恢复率"],
              row["R_rec"], row.get("P_late"))
             for row in data[6]
             if row["类别"] in ("扇区渐进耗损", "四策略时限对照"))),
        image_link(4, "图 S5　空间部署、角色打击与覆盖包线"),
    ])
    sector_on = next(row for row in data[6] if row["类别"] == "扇区渐进耗损"
                     and row["条件"] == "y_cut=125km" and row["覆盖"] == "ON")
    sector_off = next(row for row in data[6] if row["类别"] == "扇区渐进耗损"
                      and row["条件"] == "y_cut=125km" and row["覆盖"] == "OFF")
    sections.append(
        "**本章实验小结。** y_cut=125 km 时 OFF 的 P_act="
        f"{sector_off['P_act']:.3f}，ON 的 P_act={sector_on['P_act']:.3f}；"
        f"ON 的受扰任务仍有 {sector_on['受扰恢复率']:.3f} 的部分恢复。")
    sections.extend([
        "## 7. 实验四：受控设计闭环与 500 节点规模验证",
        f"五构型严格同预算；独立诊断与冻结验证指纹交集为 "
        f"{len(design.diagnosis.disturbance_fingerprints & design.validation_fingerprints)}。"
        f"完整记录见 {csv_link(7)}。",
        "### 表 7-1　100/500 节点五构型同预算静态指标",
        _compact_md(
            ("节点", "构型", "资源", "E_active", "S容量", "D容量",
             "A容量", "A2", "A5", "跨组边比", "核心槽 cap≥2"),
            ((row["节点数"], row["构型"], row["资源数"],
              row["E_active"], row["S容量"], row["D容量"],
              row["A容量"], row["A2"], row["A5"], row["跨组边比"],
              row["核心槽大容量占比"])
             for row in data[7] if row["类别"] == "静态构型")),
        "### 表 7-2　G_base 独立诊断集短板归因",
        _compact_md(
            ("工况", "样本", "NC2 不可行", "P_pot", "P_unk",
             "SN P_act", "P_late", "R_rec", "容量短板", "链路短板"),
            ((row["工况"], row["样本数"], row["NC2证不可行数"],
              _interval(row["P_pot下界"], row["P_pot上界"]),
              row["P_unk"], row["P_act"], row["P_late"],
              row["R_rec"], row["容量集中短板"], row["链路旁路短板"])
             for row in data[7] if row["类别"] == "独立诊断")),
        "### 表 7-3　100 节点冻结验证与运行/体系增益",
        _compact_md(
            ("工况", "构型", "策略", "P_pot", "P_act", "ρ_aff",
             "R_rec", "运行 ΔR", "体系 ΔP_act", "体系 ΔR_rec", "四维支配"),
            ((row["工况"], row["构型"], _POLICY_ZH[row["策略"]],
              _interval(row["P_pot下界"], row["P_pot上界"]),
              row["P_act"], row["rho_aff"], row["R_rec"],
              row["运行Delta_R"], row["体系Delta_P_act"],
              row["体系Delta_R_rec"], row["四维支配"])
             for row in data[7] if row["类别"] == "冻结验证"
             and row["节点数"] == 100
             and row["策略"] in ("FirstFitReconfiguration",
                                "SpatialNearestReconfiguration"))),
        image_link(5, "图 S6　100 节点受控设计闭环"),
        "### 表 7-4　500 节点 / 1500 资源规模验证",
        _compact_md(
            ("构型", "策略", "P_pot", "P_act", "ρ_aff", "R_rec",
             "运行 ΔR", "体系 ΔP_act", "体系 ΔR_rec", "T_cpu/ms"),
            ((row["构型"], _POLICY_ZH[row["策略"]],
              _interval(row["P_pot下界"], row["P_pot上界"]),
              row["P_act"], row["rho_aff"], row["R_rec"],
              row["运行Delta_R"], row["体系Delta_P_act"],
              row["体系Delta_R_rec"], row["T_cpu_ms"])
             for row in data[7] if row["类别"] == "冻结验证"
             and row["节点数"] == 500
             and row["策略"] in ("FirstFitReconfiguration",
                                "PrioritySwapReconfiguration",
                                "SpatialNearestReconfiguration"))),
        image_link(6, "图 S7　500 节点规模验证"),
    ])
    heavy = next(row for row in data[7] if row["类别"] == "冻结验证"
                 and row["工况"] == "V_D_scale_500_adaptive_k65"
                 and row["构型"] == "V12"
                 and row["策略"] == "SpatialNearestReconfiguration")
    sections.extend([
        "**本章实验小结。** 500 节点 V12/SN 的融合潜力下界"
        f" {heavy['P_pot下界']:.3f}、P_act={heavy['P_act']:.3f}、"
        f"相对 G_base 的体系 ΔR_rec={heavy['体系Delta_R_rec']:.3f}；"
        "潜力与策略兑现分别解释。",
        "## 8. 方法论边界、假设与数据文件索引",
        "空间位置、通信半径、作用距离和切换时延均为参数化研究假设。"
        "UNKNOWN 表示未决；受控预声明构型不等于自动全局寻优；"
        "T_cpu 是墙钟测量，随机器负载波动。"
        + (" 导出警告：" + "；".join(warnings_list) if warnings_list else ""),
        "### 完整 CSV 数据",
        *[f"- [{name}](assets/csv/{name})" for name in CSV_NAMES],
        "### JSON 与配图",
        "- [evaluation_summary_bundle.json](assets/json/evaluation_summary_bundle.json)",
        *[f"- [{name}](assets/figures/{name})" for name in figures],
    ])
    return "\n\n".join(part for part in sections if part) + "\n"


def export_evaluation_summary_bundle(
    output_dir: Path | str = "docs", *, seed: int = 42,
    seed_diag: int = 1042, seed_val: int = 2042,
    plot: bool = True, formats: tuple[str, ...] = ("png", "svg"),
    quick: bool = False,
) -> SummaryExportResult:
    """完成内存计算与绘图后统一写盘；无效入参不会创建目标目录。"""
    if not isinstance(output_dir, (Path, str)) or not str(output_dir).strip():
        raise ValueError("output_dir must be a nonempty path")
    for label, value in (("seed", seed), ("seed_diag", seed_diag),
                         ("seed_val", seed_val)):
        if type(value) is not int:
            raise ValueError(f"{label} must be an integer")
    if seed_diag == seed_val:
        raise ValueError("diagnostic and validation seeds must differ")
    if type(plot) is not bool or type(quick) is not bool:
        raise ValueError("plot and quick must be booleans")
    if (type(formats) is not tuple or not formats or
            any(fmt not in ("png", "svg") for fmt in formats) or
            len(set(formats)) != len(formats)):
        raise ValueError("formats must be a nonempty unique tuple of png/svg")
    target = Path(output_dir)

    indicator = _indicator_table()
    evidence, scale_records, unknown = _evidence_table(seed, quick)
    baseline, counterexamples, baseline_batch, hub = _baseline_table(seed, quick)
    correlation_table, sensitivity_table, correlation, sensitivity = _analysis_tables(seed, quick)
    air, air_bundles, role_strikes = _air_combat_table(seed, quick)
    coverage, mission_100 = _coverage_table(seed, quick)
    design, design_result = _design_table(seed, seed_diag, seed_val, quick)
    tables = dict(zip(CSV_NAMES, (indicator, evidence, baseline, correlation_table,
                                  sensitivity_table, air, coverage, design)))
    context = dict(scale_records=scale_records, unknown=unknown,
                   counterexamples=counterexamples, baseline_batch=baseline_batch,
                   hub=hub, correlation=correlation, sensitivity=sensitivity,
                   air_bundles=air_bundles, role_strikes=role_strikes,
                   coverage_table=coverage, mission_100=mission_100,
                   design=design_result)
    figures, notes = _render_figures_publication(context, formats) if plot else ({}, ())
    report_text = _report_publication(tables, context, figures, notes, seed=seed,
                          seed_diag=seed_diag, seed_val=seed_val, quick=quick)
    summary = dict(
        seed=seed, seed_diag=seed_diag, seed_val=seed_val, quick=quick,
        scale_500=dict(raw_p_unk=scale_records[-1][1].raw_p_unk,
                       fused_p_unk=scale_records[-1][1].p_unk,
                       fused_p_pot_low=scale_records[-1][1].p_pot_low,
                       fused_p_pot_upper=scale_records[-1][1].p_pot_upper),
        unknown_control=dict(nc_pass=unknown.control_nc_pass,
                             exhaustive_status=unknown.control_exhaustive_status.value),
        correlation=dict(scope=correlation.scope,
                         condition_count=len(correlation.conditions),
                         structural_signature_count=len(set(correlation.structure_signatures)),
                         structural_ranges=[dict(code=item.code,
                                                 minimum=item.minimum,
                                                 maximum=item.maximum)
                                            for item in correlation.structural_ranges],
                         paired_counts=correlation.paired_counts,
                         cross_cluster_link_counts=correlation.cross_cluster_link_counts),
        hub=dict(replicates=hub.replicates,
                 reversal_first_fit_count=hub.reversal_first_fit_count,
                 reversal_priority_swap_count=hub.reversal_priority_swap_count),
        design=dict(fingerprint_overlap=len(
            design_result.diagnosis.disturbance_fingerprints &
            design_result.validation_fingerprints),
                    paired_jamming_accepted=design_result.paired_jamming_accepted,
                    paired_jamming_attempts=design_result.paired_jamming_attempts),
        warnings=notes, figures=tuple(figures),
        tables={name: dict(headers=table.headers, rows=table.rows)
                for name, table in tables.items()},
    )
    json_text = json.dumps(_plain(summary), ensure_ascii=False, indent=2)
    csv_data = {name: _csv_bytes(table) for name, table in tables.items()}

    csv_dir = target / "assets" / "csv"
    json_dir = target / "assets" / "json"
    figure_dir = target / "assets" / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    if figures:
        figure_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = []
    for name in CSV_NAMES:
        path = csv_dir / name
        path.write_bytes(csv_data[name])
        csv_paths.append(path)
    json_path = json_dir / "evaluation_summary_bundle.json"
    json_path.write_text(json_text, encoding="utf-8")
    image_paths = []
    for name, content in figures.items():
        path = figure_dir / name
        path.write_bytes(content)
        image_paths.append(path)
    report_path = target / "evaluation_model_and_experiments_summary.md"
    report_path.write_text(report_text, encoding="utf-8")
    return SummaryExportResult(report_path, tuple(csv_paths), json_path,
                               tuple(image_paths), notes, _plain(summary))
