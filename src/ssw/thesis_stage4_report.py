"""第四阶段补充实验的数据、配图与中文审计报告导出。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .thesis_stage4 import Stage4Result
from .thesis_stage4_plotting import FIGURE_NAMES, render_stage4_figures


@dataclass(frozen=True)
class Stage4Export:
    directory: Path
    csv_paths: tuple[Path, ...]
    json_path: Path
    image_paths: tuple[Path, ...]
    report_path: Path
    warnings: tuple[str, ...]


def _csv(path: Path, rows: tuple[dict, ...]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _f(value: float | None, precision: int = 3) -> str:
    return "—" if value is None else f"{value:.{precision}f}"


def _p(value: float | None) -> str:
    if value is None:
        return "—"
    return "<0.001" if 0 < value < .001 else f"{value:.3f}"


def _report(data: Stage4Result, images: tuple[Path, ...],
            csv_paths: tuple[Path, ...], warnings: tuple[str, ...]) -> str:
    lines = [
        "# 第四阶段：独立网络样本与难度梯度综合评估",
        "",
        f"模式：{'快速验收' if data.quick else '正式补充实验'}；"
        f"实验墙钟 {_f(data.wall_seconds, 2)} s；"
        f"独立拓扑运行 {len(data.ensemble_rows)} 条，500 节点运行"
        f" {len(data.scale_rows)} 条，难度网格运行 {len(data.stress_rows)} 条。",
        "",
        "## 1. 实验设计、统计单位与限制",
        "",
        "- 网络样本：100 节点同预算五构型使用"
        f" {len(data.parameters['network_seeds_100'])} 个独立几何种子；"
        f"500 节点 G_base/V12 使用 {len(data.parameters['network_seeds_500'])} 个。"
        "同种子内构型与策略共享空间中心或失效节点集合。",
        "- 难度网格：每节点启用出边数 3/5/7 × 初始未绑定高容量资源"
        "降级比例 0/50/100% × 定向失效节点数 4/10/18，"
        f"每格 {len(data.parameters['stress_network_seeds'])} 个独立几何种子。"
        "降级仅作用于初始未绑定资源，原配置仍须合法。",
        "- 区域压制中心在指定矩形中无条件抽样；不以任务必须受损为入选条件。"
        "故报告同时列出实际受扰样本数，跨实验不能把条件样本与无条件样本混为一谈。",
        "- 95% 区间为固定种子的 2,000 次百分位 bootstrap 描述性区间；"
        "配对差值按同一网络种子计算，符号检验忽略平局。"
        "独立种子仅改变平台坐标和相应连接，角色编成及十节点资源模板仍固定；"
        "这些区间不覆盖所有可能网络模型的不确定性。",
        "- 本报告复用既有 13 项指标与既有四策略；参数化时延和二值任务满足度"
        "仍是原型边界，不代表实装装备的实测参数。",
        "",
        "## 2. 固定拓扑伪重复审计",
        "",
        "| 定向损毁 k | 名义重复 | 不同失效集合 | 初始失效任务均值 | 独立性判读 |",
        "| ---: | ---: | ---: | ---: | --- |",
    ]
    for row in data.audit_rows:
        label = "确定性案例，不能按重复攻击估计区间" if row["unique_attack_sets"] == 1 else "攻击集合有变化"
        lines.append(f"| {row['k']} | {row['nominal_replicates']} | "
                     f"{row['unique_attack_sets']} | {_f(row['mean_affected_tasks'], 1)} | {label} |")
    lines += ["", "100 节点 k=10 的固定拓扑攻击集合完全相同。"
              "下文 k=10 的不确定性来自独立网络几何种子，而非同一网络上重复抽样。", "",
              "## 3. 独立拓扑样本：五构型与四策略", "",
              "表内 WP 与按时恢复率来自每个独立网络的配对运行；"
              "区间是 WP 的 bootstrap 区间。", "",
              "| 场景 | 构型 | 策略 | 网络数 | 受扰网络数 | WP 均值 [95%区间] | X21 | ΔR |",
              "| --- | --- | --- | ---: | ---: | --- | ---: | ---: |"]
    for condition in ("S1_area_r40", "S2_targeted_k10pct"):
        for variant in ("G_base", "V1", "V2", "V12", "V3"):
            for policy in ("FirstFitReconfiguration", "SpatialNearestReconfiguration"):
                row = next(r for r in data.summary_rows
                           if r["cohort"] == "independent_topology"
                           and r["condition"] == condition and r["variant"] == variant
                           and r["policy"] == policy)
                lines.append(f"| {condition[:2]} | {variant} | "
                             f"{policy.replace('Reconfiguration', '')} | "
                             f"{row['unique_topologies']} | {row['affected_samples']} | "
                             f"{_f(row['wp_mean'])} [{_f(row['wp_ci_low'])}, "
                             f"{_f(row['wp_ci_high'])}] | {_f(row['timely_mean'])} | "
                             f"{_f(row['delta_r_mean'])} |")
    lines += ["", "### 配对差值与结论强度", "",
              "| 规模/场景 | 比较 | 指标 | n | 均值 [95%区间] | 胜/负/平 | 符号检验 p |",
              "| --- | --- | --- | ---: | --- | --- | ---: |"]
    for row in data.paired_rows:
        if row["metric"] != "wp":
            continue
        lines.append(f"| {row['network_n']}N {row['condition'][:2]} | "
                     f"{row['comparison']} | WP | {row['samples']} | "
                     f"{_f(row['mean_difference'])} "
                     f"[{_f(row['ci_low'])}, {_f(row['ci_high'])}] | "
                     f"{row['wins']}/{row['losses']}/{row['ties']} | "
                     f"{_p(row['sign_test_p'])} |")
    paired = {(r["network_n"], r["condition"], r["comparison"]): r
              for r in data.paired_rows if r["metric"] == "wp"}
    area_arch = paired[100, "S1_area_r40", "构型 V12−G_base"]
    area_policy = paired[100, "S1_area_r40", "策略 SN−FF"]
    strike_arch = paired[100, "S2_targeted_k10pct", "构型 V12−G_base"]
    strike_policy = paired[100, "S2_targeted_k10pct", "策略 SN−FF"]
    lines += ["", "### 结果解释", "",
              f"100 节点区域压制 S1 中，SN 策略下 V12 相对 G_base 的配对 WP 差值为 "
              f"{_f(area_arch['mean_difference'])}，在 G_base 上 SN 相对 FF 为 "
              f"{_f(area_policy['mean_difference'])}；两者均按 20 个独立网络"
              "成对计算。",
              f"定向毁伤 S2 在 SN 下的构型差值为 {_f(strike_arch['mean_difference'])}，"
              f"但 G_base 上 SN−FF 为 {_f(strike_policy['mean_difference'])}。"
              "这表明策略优势依赖扰动和构型，不能概括为 SN 对 FF 全面占优。",
              "V3 为仅增联的阴性构型；其数值接近 G_base，说明当前模板下"
              "增加非互补连接没有自动形成可兑现的功能替代。", ""]
    lines += ["", "区间跨零时只报告均值差，不宣称方案有统计上稳健的优势。"
              "多项比较的 p 值仅供描述，不作未经校正的总体显著性宣称。", "",
              "## 4. 客观可行性证据与策略兑现", "",
              "| 100 节点场景 | 构型 | 样本 | 已证可行 | 已证不可行 | 未决 | 原搜索未决 | 合法终态见证 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for condition in ("S1_area_r40", "S2_targeted_k10pct"):
        for variant in ("G_base", "V12"):
            rows = [r for r in data.evidence_rows if r["condition"] == condition
                    and r["variant"] == variant]
            counts = {status: sum(r["fused_status"] == status for r in rows)
                      for status in ("FEASIBLE", "INFEASIBLE", "UNKNOWN")}
            raw_unknown = sum(r["search_status"] == "UNKNOWN" for r in rows)
            witness = sum(r["verified_witness"] for r in rows)
            lines.append(f"| {condition[:2]} | {variant} | {len(rows)} | "
                         f"{counts['FEASIBLE']} | {counts['INFEASIBLE']} | "
                         f"{counts['UNKNOWN']} | {raw_unknown} | {witness} |")
    lines += ["", "必要条件通过只能表示尚未证伪；搜索预算用尽保持 UNKNOWN。"
              "只有严格反证或完整合法配置才改变融合状态。"
              "可行性证据没有被额外塞入固定的 13 项综合指数。", "",
              "## 5. 连接—备用容量—毁伤强度难度网格", "",
              "以下只展示空间近邻策略的 27 格汇总；完整逐样本数据及"
              " FirstFit、PrioritySwap、No 对照见 CSV。", "",
              "| 每节点出边 | 储备降级 | 失效 k | 受扰网络 | WP | 按时恢复率 X21 | ΔR |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for edge in (3, 5, 7):
        for reserve in (0.0, .5, 1.0):
            for k in (4, 10, 18):
                row = next(r for r in data.summary_rows
                           if r["cohort"] == "difficulty_grid"
                           and r["edge_quota"] == edge and r["reserve_cut"] == reserve
                           and r["intensity"] == k
                           and r["policy"] == "SpatialNearestReconfiguration")
                lines.append(f"| {edge} | {reserve:.0%} | {k} | "
                             f"{row['affected_samples']}/{row['samples']} | "
                             f"{_f(row['wp_mean'])} | {_f(row['timely_mean'])} | "
                             f"{_f(row['delta_r_mean'])} |")
    stress_zero = next(r for r in data.summary_rows
                       if r["cohort"] == "difficulty_grid" and r["edge_quota"] == 5
                       and r["reserve_cut"] == 1.0 and r["intensity"] == 4
                       and r["policy"] == "SpatialNearestReconfiguration")
    lines += ["", "在当前生成器和扰动规则下，备用高容量资源 100% 降级时 "
              f"WP={_f(stress_zero['wp_mean'])}、ΔR={_f(stress_zero['delta_r_mean'])}，"
              f"但 R_rec={_f(stress_zero['r_rec_mean'])}。WP 的几何乘积"
              "出现零值不等于全部任务在全程失效；必须联读 Q(t)、R_rec 与"
              "受扰任务恢复率。",
              "增加出边对无备用容量的格点不能单独消除容量瓶颈；"
              "在 50% 降级和较强打击下，出边变化才呈现可见差异。", ""]
    lines += ["", "## 6. 500 节点 / 1500 资源独立网络复核", "",
              "| 场景 | 构型 | 策略 | 网络数 | WP [95%区间] | X21 | ΔR |",
              "| --- | --- | --- | ---: | --- | ---: | ---: |"]
    for condition in ("S1_area_r40", "S2_targeted_k10pct"):
        for variant in ("G_base", "V12"):
            for policy in ("FirstFitReconfiguration", "SpatialNearestReconfiguration"):
                row = next(r for r in data.summary_rows
                           if r["cohort"] == "scale_500"
                           and r["condition"] == condition and r["variant"] == variant
                           and r["policy"] == policy)
                lines.append(f"| {condition[:2]} | {variant} | "
                             f"{policy.replace('Reconfiguration', '')} | "
                             f"{row['samples']} | {_f(row['wp_mean'])} "
                             f"[{_f(row['wp_ci_low'])}, {_f(row['wp_ci_high'])}] | "
                             f"{_f(row['timely_mean'])} | {_f(row['delta_r_mean'])} |")
    scale_lookup = {(r["condition"], r["variant"], r["policy"]): r
                    for r in data.summary_rows if r["cohort"] == "scale_500"}
    strike_ff_base = scale_lookup["S2_targeted_k10pct", "G_base",
                                  "FirstFitReconfiguration"]
    strike_ff_v12 = scale_lookup["S2_targeted_k10pct", "V12",
                                 "FirstFitReconfiguration"]
    lines += ["", "500 节点样本中，V12 与 SN 的组合在 S1/S2 都保持较高按时"
              "恢复率；但定向毁伤 S2 下，FF 的 V12 综合指数"
              f" {_f(strike_ff_v12['wp_mean'])} 低于 G_base 的"
              f" {_f(strike_ff_base['wp_mean'])}。"
              "构型变更与策略存在交互，不能把 V12 对某一策略的改善外推"
              "到所有策略。该复核只有 8 个独立几何种子。", ""]
    lines += ["", "## 7. 论文配图", "",
              "全部图采用无界面 Figure/Agg 输出 300 DPI PNG 与 SVG；"
              "含网络样本审计、误差区间、配对效应、难度热力图、动态轨迹和证据分解。", ""]
    existing = {path.stem for path in images if path.suffix == ".png"}
    for name in FIGURE_NAMES:
        if name in existing:
            lines += [f"![{name}](figures/{name}.png)", ""]
    if not images:
        lines += ["本次环境未提供 matplotlib；数据与正文仍已导出。", ""]
    lines += ["## 8. 原始数据、解释边界与文献方法参照", ""]
    lines += [f"- [下载 {path.name}]({path.name})" for path in csv_paths]
    lines += ["- [完整结构化数据](summary_metrics.json)", "",
              "本实验仍为固定十节点角色模板的合成空战网络；"
              "不同种子改变空间几何与连接，不能替代真实作战记录。"
              "二值任务、直接单跳通信和参数化时延应作为外推边界。", "",
              "配图组织和验证层次参考公开研究："
              "[Systems 2024 复合节点与抗毁/恢复曲线]"
              "(https://www.mdpi.com/2079-8954/12/1/31)、"
              "[Systems 2025 分层链路与情景对照]"
              "(https://www.mdpi.com/2079-8954/13/10/928)、"
              "[RESS 2026 多网络实例与任务层验证]"
              "(https://shi.buaa.edu.cn/_resources/group1/M00/00/3C/wKgAm2myqECAbt_eANYumkrxHaU762.pdf)，"
              "[异构功能链网络的参数敏感性与策略消融]"
              "(https://pmc.ncbi.nlm.nih.gov/articles/PMC13306794/)。"
              "图表数据均来自本项目实验，不复用文献图像或数值。", ""]
    if warnings:
        lines += ["导出提示：" + "；".join(warnings), ""]
    return "\n".join(lines) + "\n"


def export_stage4(data: Stage4Result,
                  output_dir: str | Path = "outputs/thesis_stage4_expansion",
                  *, plots: bool = True) -> Stage4Export:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    tables = {
        "01_fixed_topology_replicate_audit.csv": data.audit_rows,
        "02_independent_topology_runs_100n.csv": data.ensemble_rows,
        "03_independent_topology_runs_500n.csv": data.scale_rows,
        "04_difficulty_grid_runs.csv": data.stress_rows,
        "05_feasibility_evidence.csv": data.evidence_rows,
        "06_condition_summary.csv": data.summary_rows,
        "07_paired_effects.csv": data.paired_rows,
        "08_representative_trajectories.csv": data.trajectory_rows,
    }
    csv_paths = []
    for name, rows in tables.items():
        path = destination / name
        _csv(path, rows)
        csv_paths.append(path)
    json_path = destination / "summary_metrics.json"
    json_path.write_text(json.dumps(asdict(data), ensure_ascii=False, indent=2),
                         encoding="utf-8")
    images: tuple[Path, ...] = ()
    warnings = []
    if plots:
        try:
            images = render_stage4_figures(data, destination / "figures")
        except ImportError as exc:
            warnings.append(f"matplotlib unavailable: {exc}")
    report = destination / "stage4_validation_report.md"
    report.write_text(_report(data, images, tuple(csv_paths), tuple(warnings)),
                      encoding="utf-8")
    return Stage4Export(destination, tuple(csv_paths), json_path, images,
                        report, tuple(warnings))
