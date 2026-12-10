"""四级综合评估的独立 CSV/JSON/Markdown 出口。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .comprehensive_eval import DEFAULT_WEIGHTS, INDICATOR_SPECS
from .thesis_experiments import ThesisExperimentsResult
from .thesis_plotting import FIGURE_NAMES, POLICY_SHORT, render_thesis_figures


@dataclass(frozen=True)
class ThesisExportResult:
    output_dir: Path
    csv_paths: tuple[Path, ...]
    json_path: Path
    image_paths: tuple[Path, ...]
    report_path: Path
    warnings: tuple[str, ...]


def _write_csv(path: Path, rows: Iterable[Mapping]) -> None:
    records = tuple(rows)
    columns = tuple(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (list, dict, tuple)) else value
                             for key, value in row.items()})


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(headers: tuple[str, ...], rows: Iterable[Iterable]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    out.extend("| " + " | ".join(_fmt(value) for value in row) + " |"
               for row in rows)
    return out


def _select(data: ThesisExperimentsResult, experiment: str, condition: str,
            policy: str = "SpatialNearestReconfiguration", variant: str | None = None,
            n: int | None = None) -> dict | None:
    return next((r for r in data.condition_rows if r["experiment"] == experiment
                 and r["condition"] == condition and r["policy"] == policy
                 and (variant is None or r["variant"] == variant)
                 and (n is None or r["nodes"] == n)), None)


def _report(data: ThesisExperimentsResult, images: tuple[Path, ...],
            csv_paths: tuple[Path, ...], warnings: tuple[str, ...]) -> str:
    lines = [
        "# 空中作战分布式杀伤网四级递进动态重构能力综合评估",
        "",
        f"模式：{'快速验收' if data.quick else '正式全量'}；"
        f"实验墙钟时间 {data.wall_seconds:.3f} s；500 节点逐字段复现："
        f"{'一致' if data.reproducible_500 else '不一致'}。",
        "",
        "## 1. 模型与配对实验原则",
        "",
        "每个扰动样本以同一初始构型、配置和扰动序列配对运行主动策略与"
        "NoReconfiguration。S→D→A 链同时遵守功能、存活、空间覆盖、"
        "有向单跳连接与多任务容量竞争约束。软件耗时和内存另列，绝不进入作战能力得分。",
        "",
        "## 2. 四级指标体系与边界",
        "",
        r"$$Q_\pi(t)=\frac{\sum_m w_m s_m(t)}{\sum_m w_m},\quad s_m(t)\in\{0,1\}. $$",
        r"$$R_\pi=\frac{1}{H}\int_0^H Q_\pi(t)\,\mathrm{d}t,\quad "
        r"\Delta R_\pi=R_\pi-R_{\mathrm{no}}.$$",
        r"$$I_1=\tfrac14\sum_{j=1}^4X_{1j},\quad "
        r"I_k=\tfrac13\sum_{j=1}^3X_{kj}\;(k=2,3,4).$$",
        r"$$I_{\mathrm{DRC}}^{\mathrm{WP}}=\prod_{k=1}^4 I_k^{\lambda_k},\quad "
        r"I_{\mathrm{DRC}}^{\mathrm{WS}}=\sum_{k=1}^4\lambda_k I_k,\quad "
        r"\boldsymbol{\lambda}_0=(0.20,0.30,0.30,0.20).$$",
        "",
        "结构指标取初始状态，恢复指标按连续 1→0→1 事件计算。"
        "新波来临而仍未恢复时，失效计时不重置。无中断时 X21=X22=1；"
        "有中断且无生效激活时 X41=X42=X43=0。",
        "",
        *(_table(("编号", "中文名称", "维度", "符号", "定义"),
                 ((s.code, s.name, s.dimension, s.symbol, s.formula)
                  for s in INDICATOR_SPECS))),
        "",
        "## 3. 套件一：结构梯度、空间消融与综合算子",
        "",
        "### Exp 1A：结构参数单因素梯度",
        "",
        *(_table(("因素", "梯度", "X11", "X12", "X13", "X14", "I1"),
                 ((r["factor"], r["level"], *(r[c] for c in
                  ("X11", "X12", "X13", "X14", "I1")))
                  for r in data.structural_rows))),
        "",
        "### Exp 1B：Coverage ON/OFF 配对消融",
        "",
        *(_table(("边界/km", "覆盖", "X13", "X14", "X21", "R", "WP"),
                 ((r["intensity"], r["variant"], r["X13"], r["X14"],
                   r["X21"], r["X32"], r["wp"])
                  for r in data.condition_rows if r["experiment"] == "1B" and
                  r["policy"] == "SpatialNearestReconfiguration"))),
        "",
        "### Exp 1C：13 项区分度与相关性",
        "",
        "相关性沿用原实验套件一至三的 3364 条逐样本记录；规模套件 4A 不纳入本表。",
        "",
        *(_table(("指标", "最小", "最大", "极差", "变异系数"),
                 ((r["indicator"], r["minimum"], r["maximum"], r["range"],
                   r["cv"]) for r in data.correlation_rows))),
        "",
        "### Exp 1D：WP / WS 与 500 组随机权重",
        "",
        *(_table(("数据集", "Top-1 一致率", "成对偏序保持率", "平均 Kendall τ"),
                 ((r["dataset"], r["top1_hit_rate"], r["pairwise_stability"],
                   r["kendall_tau"]) for r in data.weight_rows
                  if r["profile"] == "随机500组"))),
        "",
        "## 4. 套件二：三类典型空战对抗扰动",
        "",
        "表内数值均来自正式配对仿真；X21 是受扰事件按时恢复率，"
        "WP、WS 为逐样本先计算综合指数再按条件取均值；WP 的标准差和"
        "95% 正态近似区间也由同一批逐样本 WP 计算。"
        "均值指标再算 WP 仅保存在 wp_from_mean_indicators 辅助字段。",
        "",
        *(_table(("实验", "工况", "策略", "N_rep", "X21", "R", "ΔR", "WP", "WS", "取消/样本"),
                 ((r["experiment"], r["condition"], POLICY_SHORT[r["policy"]],
                   r["replicates"], r["X21"], r["X32"], r["mean_delta_r"],
                   r["wp"], r["ws"], r["mean_cancelled_plans"])
                  for r in data.condition_rows
                  if r["experiment"] in ("2A", "2B", "2C")))),
        "",
        "## 5. 套件三：同预算构型与策略协同升级",
        "",
        "G_base、V1、V2、V12、V3 共用平台坐标、任务、三类功能容量总额与"
        "活跃有向边配额。下表展示空间近邻策略的四维分解；CSV 同时保留"
        "全部策略和逐样本结果。",
        "",
        *(_table(("工况", "构型", "I1", "I2", "I3", "I4", "WP", "ΔR"),
                 ((r["condition"], r["variant"], *(r[f"I{i}"] for i in range(1,5)),
                   r["wp"], r["mean_delta_r"]) for r in data.condition_rows
                  if r["experiment"] == "3" and
                  r["policy"] == "SpatialNearestReconfiguration"))),
        "",
        "## 6. 套件四：规模扩展、运行性能与复现",
        "",
        *(_table(("节点", "资源", "策略", "I1", "I2", "I3", "I4", "WP"),
                 ((r["nodes"], r["resources"], POLICY_SHORT[r["policy"]],
                   *(r[f"I{i}"] for i in range(1,5)), r["wp"])
                  for r in data.condition_rows if r["experiment"] == "4A" and
                  r["condition"] == "S2" and r["variant"] == "V12"))),
        "",
        *(_table(("节点", "策略", "规划均值/ms", "规划P95/ms", "规划最大/ms",
                  "场景结算/ms", "峰值内存/MB"),
                 ((r["nodes"], POLICY_SHORT[r["policy"]], r["planning_mean_ms"],
                   r["planning_p95_ms"], r["planning_max_ms"],
                   r["full_scenario_elapsed_ms"], r["peak_memory_mb"])
                  for r in data.performance_rows))),
        "",
        f"500 节点 / 1500 资源确定性双次重跑："
        f"{'全部轨迹、13 项指标、4 个子指数和综合指数一致' if data.reproducible_500 else '发现不一致'}；"
        f"最大综合指数偏差 {data.maximum_replay_deviation:.3f}。",
        "",
        "## 7. 核心量化结论与解释边界",
        "",
    ]
    on = _select(data, "1B", "y_cut_125.0_ON")
    off = _select(data, "1B", "y_cut_125.0_OFF")
    if on and off:
        lines.append(f"- 125 km 扇区耗损下，Coverage ON/OFF 的按时恢复率"
                     f"分别为 {on['X21']:.3f}/{off['X21']:.3f}，WP 分别为"
                     f" {on['wp']:.3f}/{off['wp']:.3f}；覆盖假设改变了估计结果。")
    for exp, cond, label in (("2A", "r40", "区域压制 r=40 km"),
                             ("2B", "k10", "定向打击 k=10"),
                             ("2C", "dt2", "高频三波间隔 2 s")):
        row = _select(data, exp, cond)
        if row:
            lines.append(f"- {label}：空间近邻 WP={row['wp']:.3f}，"
                         f"X21={row['X21']:.3f}，全过程韧性 R={row['X32']:.3f}。")
    base = _select(data, "3", "S2", variant="G_base")
    v12 = _select(data, "3", "S2", variant="V12")
    if base and v12:
        lines.append(f"- 同预算 S2 条件下 V12 相对 G_base 的空间近邻 WP 差为"
                     f" {v12['wp']-base['wp']:+.3f}，以配对结果判读收益。")
    lines.extend([
        "- WP 对零维度敏感，WS 作为线性算子对照；负 ΔR 保留符号，"
        "仅 X33 按定义截断。",
        "- 时延系数属参数化模型，内存与 CPU 数值受运行机器与采样方式影响，"
        "不代表实装装备实时性能。",
        "",
        "## 8. 图表与完整数据",
        "",
    ])
    for name in FIGURE_NAMES:
        if any(path.stem == name and path.suffix == ".png" for path in images):
            lines.extend([f"![{name}](figures/{name}.png)", ""])
    if not images:
        lines.extend(["当前环境未提供 matplotlib；本次仅输出数据与正文。", ""])
    lines.extend([f"- [下载 {path.name}]({path.name})" for path in csv_paths])
    if warnings:
        lines.extend(["", "导出提示：" + "；".join(warnings)])
    return "\n".join(lines) + "\n"


def export_thesis_evaluation(
    data: ThesisExperimentsResult,
    output_dir: str | Path = "outputs/thesis_drc_evaluation",
    *, plots: bool = True,
) -> ThesisExportResult:
    """CSV 为 UTF-8 BOM；缺失 matplotlib 时仅降级配图。"""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    tables = {
        "01_indicator_definitions.csv": tuple(asdict(s) for s in INDICATOR_SPECS),
        "02_structural_gradients.csv": data.structural_rows,
        "03_per_replicate_indicators.csv": data.replicate_rows,
        "04_batch_condition_summary.csv": data.condition_rows,
        "05_indicator_variation.csv": data.correlation_rows,
        "06_indicator_correlation_matrix.csv": data.correlation_matrix,
        "07_weight_sensitivity.csv": data.weight_rows,
        "08_architecture_effect_decomposition.csv": data.effect_rows,
        "09_software_performance.csv": data.performance_rows,
        "10_dynamic_trajectories.csv": tuple(
            dict(experiment=r["experiment"], condition=r["condition"],
                 variant=r["variant"], policy=r["policy"],
                 time=s["time"], kind=s["kind"], q=s["q"])
            for r in data.trajectories for s in r["samples"]),
    }
    csv_paths = []
    for filename, rows in tables.items():
        path = target / filename
        _write_csv(path, rows)
        csv_paths.append(path)
    json_path = target / "summary_metrics.json"
    json_path.write_text(json.dumps(asdict(data), ensure_ascii=False, indent=2),
                         encoding="utf-8")
    image_paths: tuple[Path, ...] = ()
    warnings = []
    if plots:
        try:
            image_paths = render_thesis_figures(data, target / "figures")
        except ImportError as exc:
            warnings.append(f"matplotlib unavailable: {exc}")
    report_path = target / "thesis_evaluation_report.md"
    report_path.write_text(_report(data, image_paths, tuple(csv_paths),
                                   tuple(warnings)), encoding="utf-8")
    return ThesisExportResult(target, tuple(csv_paths), json_path,
                              image_paths, report_path, tuple(warnings))
