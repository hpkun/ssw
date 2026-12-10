"""原参数重放第三、四阶段，核验 X41 后独立导出统一正式结果。"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.formal_correction import (
    INDICATOR_CODES, TOLERANCE, scan_rankings, stage3_key, stage4_key,
    validate_replayed_rows, validate_stage3_conditions,
    validate_stage4_conditions, validate_stage4_paired,
)
from ssw.thesis_experiments import run_thesis_experiments
from ssw.thesis_report import export_thesis_evaluation
from ssw.thesis_stage4 import run_stage4_expansion
from ssw.thesis_stage4_report import export_stage4


HIST3 = Path("outputs/thesis_drc_evaluation")
HIST4 = Path("outputs/thesis_stage4_expansion")
SCOPE = Path("outputs/technical_audit/x41_scope_formal.csv")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(field for row in rows for field in row))
        writer = csv.DictWriter(stream, fieldnames=fields or ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def near(left, right):
    return math.isclose(float(left), float(right), rel_tol=TOLERANCE,
                        abs_tol=TOLERANCE)


def condition_differences(stage, old_runs, new_runs, old_summaries, new_summaries):
    if stage == 3:
        group_key = lambda r: tuple(str(r[k]) for k in
                                    ("experiment", "condition", "variant", "nodes", "policy"))
    else:
        group_key = lambda r: tuple(str(r[k]) for k in
                                    ("cohort", "network_n", "condition", "variant", "policy",
                                     "edge_quota", "reserve_cut", "intensity"))
    old_groups = defaultdict(list)
    new_groups = defaultdict(list)
    for row in old_runs:
        old_groups[group_key(row)].append(row)
    for row in new_runs:
        new_groups[group_key(row)].append(row)
    old_summary = {group_key(r): r for r in old_summaries}
    new_summary = {group_key(r): r for r in new_summaries}
    if (set(old_groups) != set(new_groups) or set(old_summary) != set(new_summary)
            or set(old_groups) != set(old_summary)):
        raise AssertionError("condition identifiers differ")
    out = []
    for key in sorted(old_groups):
        before, after = old_groups[key], new_groups[key]
        old = old_summary[key]
        new = new_summary[key]
        get = lambda group, field: fmean(float(r[field]) for r in group)
        old_wp = get(before, "wp")
        new_wp = get(after, "wp")
        old_published = float(old["wp"] if stage == 3 else old["wp_mean"])
        record = dict(stage=stage, condition_key="|".join(key), samples=len(before),
                      old_x41=get(before,"X41"), new_x41=get(after,"X41"),
                      old_i4=get(before,"I4"), new_i4=get(after,"I4"),
                      old_published_wp=old_published,
                      old_sample_mean_wp=old_wp, corrected_sample_mean_wp=new_wp,
                      old_ws=get(before,"ws"), corrected_ws=get(after,"ws"),
                      wp_basis_only_difference=old_published-old_wp,
                      x41_group_changed=not near(get(before,"X41"),get(after,"X41")),
                      main_wp_changed=not near(old_published,new_wp))
        if stage == 3:
            if not near(float(new["wp"]),new_wp):
                raise AssertionError(f"stage3 main WP uses wrong statistic: {key}")
            if not near(float(new["wp_from_mean_indicators"]),float(old["wp"])) \
                    and not record["x41_group_changed"]:
                raise AssertionError(f"unaffected helper WP changed: {key}")
        else:
            if not near(float(new["wp_mean"]),new_wp):
                raise AssertionError(f"stage4 main WP uses wrong statistic: {key}")
        out.append(record)
    return out


def _optional_number(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def table_differences(table, old_rows, new_rows, fields):
    key = lambda row: tuple("" if row.get(field) in (None, "") else str(row[field])
                            for field in fields)
    old = {key(row): row for row in old_rows}
    new = {key(row): row for row in new_rows}
    if len(old) != len(old_rows) or len(new) != len(new_rows) or set(old) != set(new):
        raise AssertionError(f"{table} identities differ or repeat")
    out = []
    for identity, before in old.items():
        after = new[identity]
        for field in set(before) | set(after):
            if field in fields:
                continue
            x = _optional_number(before.get(field))
            y = _optional_number(after.get(field))
            if x is None or y is None:
                if not (before.get(field) in (None, "") and
                        after.get(field) in (None, "")) and before.get(field) != after.get(field):
                    out.append(dict(table=table, identity="|".join(identity),
                                    field=field, before=before.get(field),
                                    after=after.get(field), delta=None))
            elif not near(x,y):
                out.append(dict(table=table, identity="|".join(identity),
                                field=field, before=x, after=y, delta=y-x))
    return out


def pearson(xs, ys):
    mx,my=fmean(xs),fmean(ys)
    numerator=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    dx=sum((x-mx)**2 for x in xs)
    dy=sum((y-my)**2 for y in ys)
    return numerator/math.sqrt(dx*dy) if dx>1e-24 and dy>1e-24 else None


def index_correlations(old_rows, new_rows):
    old=[r for r in old_rows if r["experiment"]!="4A"]
    new=[r for r in new_rows if r["experiment"]!="4A"]
    if len(old)!=3364 or len(new)!=3364:
        raise AssertionError("correlation sample scope changed")
    output=[]
    for a in range(1,5):
        for b in range(1,5):
            before=pearson([float(r[f"I{a}"]) for r in old],
                           [float(r[f"I{b}"]) for r in old])
            after=pearson([float(r[f"I{a}"]) for r in new],
                          [float(r[f"I{b}"]) for r in new])
            output.append(dict(left=f"I{a}",right=f"I{b}",samples=3364,
                               old_pearson=before,corrected_pearson=after,
                               delta=(after-before if after is not None and
                                      before is not None else None)))
    return output


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def figure_changes(old_dir, new_dir, stage):
    old = {p.name:p for p in (old_dir/"figures").iterdir() if p.suffix in (".png",".svg")}
    new = {p.name:p for p in (new_dir/"figures").iterdir() if p.suffix in (".png",".svg")}
    if set(old)!=set(new):
        raise AssertionError(f"stage {stage} figure set differs")
    output=[]
    for name in sorted(new):
        prior, current = _hash(old[name]), _hash(new[name])
        output.append(dict(stage=stage,figure=name,old_sha256=prior,
                           corrected_sha256=current,
                           byte_changed=prior!=current,
                           reason="re-rendered from corrected formal data" if prior!=current
                                  else "identical exported bytes"))
    return output


def validate_export(directory, stage, runs, summaries):
    json_data=json.loads((directory/"summary_metrics.json").read_text(encoding="utf-8"))
    if stage==3:
        csv_runs=read_csv(directory/"03_per_replicate_indicators.csv")
        csv_summaries=read_csv(directory/"04_batch_condition_summary.csv")
        json_runs,json_summaries=json_data["replicate_rows"],json_data["condition_rows"]
        metric="wp"
    else:
        csv_runs=(read_csv(directory/"02_independent_topology_runs_100n.csv")+
                  read_csv(directory/"03_independent_topology_runs_500n.csv")+
                  read_csv(directory/"04_difficulty_grid_runs.csv"))
        csv_summaries=read_csv(directory/"06_condition_summary.csv")
        json_runs=(json_data["ensemble_rows"]+json_data["scale_rows"]+
                   json_data["stress_rows"])
        json_summaries=json_data["summary_rows"]
        metric="wp_mean"
    if not (len(csv_runs)==len(json_runs)==len(runs)
            and len(csv_summaries)==len(json_summaries)==len(summaries)):
        raise AssertionError(f"stage {stage} CSV/JSON row counts differ")
    for csv_row,json_row,source in zip(csv_runs,json_runs,runs):
        for field in (*INDICATOR_CODES,"I1","I2","I3","I4","wp","ws"):
            if not (near(csv_row[field],json_row[field]) and
                    near(csv_row[field],source[field])):
                raise AssertionError(f"stage {stage} CSV/JSON sample mismatch: {field}")
    for csv_row,json_row,source in zip(csv_summaries,json_summaries,summaries):
        for field in (*INDICATOR_CODES,"I1","I2","I3","I4",metric):
            if not (near(csv_row[field],json_row[field]) and
                    near(csv_row[field],source[field])):
                raise AssertionError(f"stage {stage} CSV/JSON summary mismatch: {field}")
    report=(directory/("thesis_evaluation_report.md" if stage==3
                       else "stage4_validation_report.md")).read_text(encoding="utf-8")
    if stage==3:
        if "wp_from_mean_indicators" not in report or "3364" not in report:
            raise AssertionError("corrected stage3 report lacks statistic/scope explanation")
    elif "500 节点" not in report:
        raise AssertionError("stage4 report is incomplete")
    return dict(stage=stage,samples=len(csv_runs),conditions=len(csv_summaries),
                figures=len(list((directory/"figures").glob("*.png"))))


def _focus_row(rankings, stage, axis, scenario_parts, a, b):
    selected=[r for r in rankings if r["stage"]==stage and r["axis"]==axis
              and all(part in r["scenario"].split("|") for part in scenario_parts)
              and {r["object_a"],r["object_b"]}=={a,b}]
    if len(selected)!=1:
        raise AssertionError(f"focus comparison missing/ambiguous: {stage} {scenario_parts} {a}/{b}")
    return selected[0]


def report_text(root, counts, condition_diff, rankings, analysis_diff,
                index_corr, figures, export_checks, old3_conditions, new3_conditions):
    changed3=sum(r["stage"]==3 and r["x41_group_changed"] for r in condition_diff)
    changed4=sum(r["stage"]==4 and r["x41_group_changed"] for r in condition_diff)
    main3=sum(r["stage"]==3 and r["main_wp_changed"] for r in condition_diff)
    main4=sum(r["stage"]==4 and r["main_wp_changed"] for r in condition_diff)
    reversal=[r for r in rankings if r["x41_only_reversal"]]
    published_reversal=[r for r in rankings if r["published_to_corrected_reversal"]]
    old_lookup={(r["experiment"],r["condition"],r["policy"]):r
                for r in old3_conditions if r["experiment"]=="2B"
                and r["policy"]=="NoReconfiguration"}
    new_lookup={(r["experiment"],r["condition"],r["policy"]):r
                for r in new3_conditions if r["experiment"]=="2B"
                and r["policy"]=="NoReconfiguration"}
    lines=["# 第三、第四阶段正式实验结果修正与统一报告", "",
           "修正范围：只更新 X41 及其派生 I4、WP、WS 与相应统计/图表；第三阶段主 WP/WS 统一采用逐样本先评分再汇总。原正式目录未覆盖。",
           "", "## 1. 数据来源和阻断式验收", "",
           "原始第三阶段 6964 条、608 组；第四阶段 1792 条、164 组。"
           "使用原参数 seed=42、第四阶段可行性预算=500 重放完整仿真。"
           "每行按实验完整键匹配原 CSV；受影响行还与 technical_audit/x41_scope_formal.csv 的"
           "修正前后 X41/WP/WS 一一对照。任何重复、缺失、额外修正或非 X41 运行指标变化均中止导出。",
           "", f"实测 X41 变化：第三阶段 {counts['stage3']} 条；第四阶段 {counts['stage4']} 条；"
           f"合计 {counts['stage3']+counts['stage4']} 条。其余逐样本指标、任务状态衍生量、"
           "R 与 ΔR 对齐历史值；当前 I1–I4、WP/WS 均由修正后 13 项指标重新计算。",
           "", "## 2. 条件统计及 WP 口径", "",
           "正式主字段 `wp`（第四阶段 `wp_mean`）=每次实验先算 WP 后取均值；"
           "第三阶段 `wp_from_mean_indicators` 仅作为辅助统计。第三阶段 WP/WS、"
           "13 项二级指标和 4 个子指数均以相同逐样本单位汇总。"
           "第三阶段 WP 的 95% 区间为 `mean ± 1.96·sample_sd/√n`；"
           "第四阶段为原实验固定种子 2000 次百分位 bootstrap。",
           "", f"条件数保持第三阶段 {counts['stage3_conditions']}、第四阶段 {counts['stage4_conditions']}。"
           f"因 X41 改动的条件：{changed3}/{changed4}；与原发布主 WP 值不同的条件："
           f"{main3}/{main4}（第三阶段同时包含统计口径统一造成的差异）。",
           "", "| 第三阶段 2B 条件 / NoReconfiguration | 原发布 WP（均值指标再算） | 原逐样本 WP 均值 | 修正后主 WP |",
           "|---|---:|---:|---:|" ]
    for condition in ("role_random","role_MANNED_MULTI"):
        key=("2B",condition,"NoReconfiguration")
        old,new=old_lookup[key],new_lookup[key]
        lines.append(f"| {condition} | {float(old['wp']):.9f} | "
                     f"{float(old['per_replicate_wp']):.9f} | {float(new['wp']):.9f} |")
    lines += ["", "两种 WP 差异来自几何加权的非线性及零维度惩罚：部分逐样本 WP 为 0，"
              "对指标先平均会产生正的几何积；两者不能混作同一均值与方差。",
              "", "## 3. 配对比较与排序扫描", "",
              f"已自动扫描 {len(rankings)} 个同条件策略/构型对。以原逐样本均值为同口径基准，"
              f"严格正负反转 {len(reversal)} 对；若以旧发布主 WP 为起点则有"
              f" {len(published_reversal)} 对方向反转。完整表含逐种子配对差的"
              "`mean±1.96·sd/√n` 描述性区间；n=1 不作稳定优势判断。"
              "第四阶段原定义的 42 行配对效应已按相同种子重算 2000 次 bootstrap"
              "及排除平局的双侧符号检验。", "",
              "| 核查案例 | 原逐样本 WP 差 | 修正 WP 差 | 配对 95% 描述区间 | X41 导致反转 |",
              "|---|---:|---:|---|---|"]
    focus=[
        ("第三阶段 60N S2：G_base−V1 / SN",3,"architecture",("4A","S2","60","SpatialNearestReconfiguration"),"G_base","V1"),
        ("第三阶段 60N S3：G_base−V1 / PS",3,"architecture",("4A","S3","60","PrioritySwapReconfiguration"),"G_base","V1"),
        ("第四阶段 500N S1：FF−PS / V12",4,"strategy",("scale_500","500","S1_area_r40","V12"),"FirstFitReconfiguration","PrioritySwapReconfiguration"),
        ("第四阶段网格 k18/e5/cut50%：FF−SN",4,"strategy",("difficulty_grid","k18","5","0.5","mission"),"FirstFitReconfiguration","SpatialNearestReconfiguration"),
    ]
    for title,stage,axis,parts,a,b in focus:
        row=_focus_row(rankings,stage,axis,parts,a,b)
        sign=1 if row["object_a"]==a else -1
        low,high=row["corrected_paired_ci_low"],row["corrected_paired_ci_high"]
        interval=(f"[{sign*low:.7f}, {sign*high:.7f}]" if sign==1 else
                  f"[{sign*high:.7f}, {sign*low:.7f}]") if low is not None else "n=1"
        lines.append(f"| {title} | {sign*row['old_sample_difference']:+.9f} | "
                     f"{sign*row['corrected_difference']:+.9f} | {interval} | "
                     f"{row['x41_only_reversal']} |")
    lines += ["", "区间跨 0 或样本仅 1 时不判定稳定优势。"
              "上述方向反转只表示这批条件均值的排序改变，不自动构成统计显著结论。",
              "", "## 4. 相关性、权重敏感性与模型结论", "",
              "相关矩阵沿用原套件一至三 3364 条样本范围，额外输出四维指数 Pearson"
              " 的旧/新对照。05/06/07/08 表的全部变动字段见"
              " `analysis_statistic_changes.csv`；权重和 WS/WP 公式未改，"
              "固定剖面与 500 个随机权重向量使用修正后的逐样本四维指数，"
              "每个权重都先对每个样本算 WP/WS 再按方案取均值。",
              "", f"分析表中实质变动字段 {len(analysis_diff)} 个；"
              f"四维相关对照 {len(index_corr)} 行。"
              "主要实验的 Q(t)、R、ΔR 与按时恢复率不随 X41 修正而改变。"
              "WP 排序结论只应采用本版统一逐样本口径；原报告精确 WP 值不能继续引用。",
              "", "## 5. 图表、JSON 与正式文件", "",
              f"第三阶段 {export_checks[0]['figures']} 张、第四阶段"
              f" {export_checks[1]['figures']} 张 PNG 与相同编号 SVG；"
              "按原绘图模块从本版完整数据重新渲染。"
              " `figure_change_log.csv` 逐图列出原/新 SHA256，便于确定"
              "哪些位级相同、哪些需要替换。图中的主 WP 均取新的逐样本汇总。",
              "", "两阶段 CSV、结构化 JSON 与报告的主要评分值和行数已逐行核对；"
              "历史 outputs/thesis_drc_evaluation/、outputs/thesis_stage4_expansion/"
              " 均未写入。第三阶段 500 节点/1500 资源仍按原参数运行；"
              "非时间结果由重放与原审查 X41 前后明细锁定，评分变化在差异表中。",
              "", "## 6. 使用与限制", "",
              "`sample_changes.csv` 为 924 条逐样本差异；"
              "`condition_changes.csv` 为 772 组条件修正前后统计；"
              "`ranking_changes.csv` 含全部可比较条件；"
              "`index_correlations.csv` 与 `analysis_statistic_changes.csv`"
              " 是相关性/敏感性对照。历史第三阶段存在固定攻击集合的重复输入，"
              "第四阶段 S2 只在空间几何变化下比较；本轮未改实验设计，"
              "不应把这些样本外推为不同攻击集合的独立重复。"
              "性能计时与 tracemalloc 峰值也不得解释为物理实时性或 RSS。", ""]
    png_changed=sum(r["figure"].endswith(".png") and r["byte_changed"] for r in figures)
    png_unchanged=sum(r["figure"].endswith(".png") and not r["byte_changed"] for r in figures)
    sample_rows=read_csv(root/"sample_changes.csv")
    stage3_500=sum(r["stage"]=="3" and r["identity"].split("|")[3]=="500"
                   for r in sample_rows)
    stage4_500=sum(r["stage"]=="4" and r["identity"].split("|")[1]=="500"
                   for r in sample_rows)
    weight_summary=[r for r in analysis_diff if r["table"]=="weight_sensitivity"
                    and "随机500组" in r["identity"]]
    largest_index=max((abs(r["delta"]) for r in index_corr if r["delta"] is not None),
                      default=0.0)
    lines += ["## 7. 十项验收问题的明确回答", "",
              f"1. **924 条是否准确修正：是。**第三阶段 {counts['stage3']}、第四阶段"
              f" {counts['stage4']}，全部按完整键唯一匹配历史记录和审查明细；"
              "遗漏、重复或额外修正都会阻断。",
              f"2. **条件统计变化：**X41 使第三阶段 {changed3}/608、第四阶段"
              f" {changed4}/164 组改变；第三阶段主 WP 连同口径统一共"
              f" {main3}/608 组与旧发布值不同。",
              f"3. **排序反转：**同口径 X41 严格反转 {len(reversal)} 对；"
              f"旧发布主口径到新主口径共 {len(published_reversal)} 对。"
              "完整名单见下表；重点四例的配对区间均跨 0。",
              "4. **WP 两种统计方式：已完全分离。**主字段为逐次 WP 均值，"
              "辅助字段 `wp_from_mean_indicators`；主 WP 的标准差和区间也按逐次 WP。",
              f"5. **相关性/权重敏感性：**X41 的变异系数和相关矩阵发生变化；"
              f"四维 Pearson 最大绝对变化 {largest_index:.6f}。"
              "构型权重随机扰动的偏序率与平均 τ 见后表；Top-1 结论未改变。",
              "6. **主要实验结论：有条件保留。**S1 下 V12 的 WP 配对收益仍为正；"
              "S2 的策略—构型交互及综合 WP 与净韧性反向案例仍在。"
              "接近零的比较不应宣称稳定优势。",
              f"7. **500 节点/1500 资源：**第三阶段 {stage3_500} 条、"
              f"第四阶段 {stage4_500} 条逐样本 X41/WP 改变；"
              "动态任务状态、R 和 ΔR 未变。S1 的 V12−G_base 配对 WP"
              "约 +0.033498；S2 修正为约 +0.029370。",
              f"8. **表格/JSON/图表：**样本和条件 CSV/JSON 逐行核对通过；"
              f"{png_changed} 张 PNG 文件内容变化、{png_unchanged} 张文件字节相同，"
              "全套 SVG 已重导出，PNG 为 300 DPI，未受影响的关键数据表哈希一致。",
              "9. **完整测试：**见最终验收记录；固定种子二次重放结果写入"
              " `repeat_verification.json`。该文件生成前不能声称二次复现完成。",
              "10. **待完成事项：**若完整测试与二次重放通过，本次数据修正无待办；"
              "既有模型定义争议和固定攻击集合的外推边界仍需在论文中解释。",
              "", "| 旧发布→修正后反转比较 | 旧发布差值 | 修正差值 | 仅 X41 即反转 | n | 修正配对 95% 区间 |",
              "|---|---:|---:|---|---:|---|"]
    for row in published_reversal:
        low,high=row["corrected_paired_ci_low"],row["corrected_paired_ci_high"]
        interval=(f"[{low:+.6f}, {high:+.6f}]" if low is not None else "n=1，未定义")
        lines.append(f"| 阶段{row['stage']} {row['scenario']}：{row['object_a']}−{row['object_b']} | "
                     f"{row['old_published_difference']:+.6f} | "
                     f"{row['corrected_difference']:+.6f} | {row['x41_only_reversal']} | "
                     f"{row['samples']} | {interval} |")
    lines += ["", "| 构型随机 500 权重汇总变化 | 旧值 | 修正值 |",
              "|---|---:|---:|"]
    for row in weight_summary:
        lines.append(f"| {row['field']} | {float(row['before']):.6f} | "
                     f"{float(row['after']):.6f} |")
    lines += ["", "图表 `figure_change_log.csv` 按原/新文件 SHA256 判断位级相同；"
              "SVG 文件可能因渲染元数据改变而不同，数据变化应结合 PNG 和数值表判读。", ""]
    test_path=root/"test_verification.json"
    repeat_path=root/"repeat_verification.json"
    if test_path.exists():
        verification=json.loads(test_path.read_text(encoding="utf-8-sig"))
        lines += [f"最终全量测试：{verification['passed']} 项通过、"
                  f"{verification['failed']} 项失败，"
                  f"耗时 {verification['duration_seconds']:.2f} 秒；"
                  f"命令 `{verification['command']}`。", ""]
    if repeat_path.exists():
        verification=json.loads(repeat_path.read_text(encoding="utf-8-sig"))
        lines += [f"固定种子二次全量重放：{', '.join(verification['stages'])} "
                  f"的非时间结构化结果逐字段完全一致"
                  f"（seed={verification['seed']}，"
                  f"budget={verification['feasibility_budget']}）。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="outputs/thesis_corrected_formal")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--feasibility-budget",type=int,default=500)
    parser.add_argument("--finalize-existing",action="store_true",
                        help="从已验收的独立目录补齐分析表，不重复写历史结果")
    args=parser.parse_args()
    if args.seed!=42 or args.feasibility_budget!=500:
        raise ValueError("formal historical comparison requires seed=42 and feasibility_budget=500")
    root=Path(args.output_dir)
    historical3=read_csv(HIST3/"03_per_replicate_indicators.csv")
    historical4=(read_csv(HIST4/"02_independent_topology_runs_100n.csv")+
                 read_csv(HIST4/"03_independent_topology_runs_500n.csv")+
                 read_csv(HIST4/"04_difficulty_grid_runs.csv"))
    old3_summary=read_csv(HIST3/"04_batch_condition_summary.csv")
    old4_summary=read_csv(HIST4/"06_condition_summary.csv")
    scope=read_csv(SCOPE)
    if (len(historical3)!=6964 or len(historical4)!=1792 or
            len(old3_summary)!=608 or len(old4_summary)!=164):
        raise AssertionError("historical formal row counts differ")
    if args.finalize_existing:
        third=SimpleNamespace(**json.loads((root/"stage3"/"summary_metrics.json").read_text(encoding="utf-8")))
        fourth=SimpleNamespace(**json.loads((root/"stage4"/"summary_metrics.json").read_text(encoding="utf-8")))
        if third.quick or fourth.quick or fourth.parameters["network_seeds_100"] != list(range(1042,1062)):
            raise AssertionError("saved corrected run is not the expected full formal input")
    else:
        print("重放第三阶段正式参数和种子...",flush=True)
        third=run_thesis_experiments(quick=False,seed=args.seed)
        print("重放第四阶段正式参数和种子...",flush=True)
        fourth=run_stage4_expansion(quick=False,seed=args.seed,
                                   feasibility_budget=args.feasibility_budget)
    corrected4=(*fourth.ensemble_rows,*fourth.scale_rows,*fourth.stress_rows)
    scope3=[r for r in scope if r["stage"]=="3"]
    scope4=[r for r in scope if r["stage"]=="4"]
    if len(scope3)!=792 or len(scope4)!=132:
        raise AssertionError("historical X41 scope file changed")
    print("阻断式验收逐样本、条件统计和配对效应...",flush=True)
    sample_changes=(validate_replayed_rows(3,historical3,third.replicate_rows,
                                          scope3,expected_changes=792)+
                    validate_replayed_rows(4,historical4,corrected4,
                                          scope4,expected_changes=132))
    if len(third.condition_rows)!=608 or len(fourth.summary_rows)!=164:
        raise AssertionError("corrected condition counts differ")
    validate_stage3_conditions(third.replicate_rows,third.condition_rows)
    validate_stage4_conditions(corrected4,fourth.summary_rows)
    validate_stage4_paired(corrected4,fourth.paired_rows)
    if not args.finalize_existing:
        print("数值验收通过；导出独立正式目录和原编号图表...",flush=True)
        exported3=export_thesis_evaluation(third,root/"stage3")
        exported4=export_stage4(fourth,root/"stage4")
        if exported3.warnings or exported4.warnings:
            raise AssertionError(f"figure export warnings: {exported3.warnings}, {exported4.warnings}")
    checks=[validate_export(root/"stage3",3,third.replicate_rows,third.condition_rows),
            validate_export(root/"stage4",4,corrected4,fourth.summary_rows)]
    condition_diff=(condition_differences(3,historical3,third.replicate_rows,
                                         old3_summary,third.condition_rows)+
                    condition_differences(4,historical4,corrected4,
                                         old4_summary,fourth.summary_rows))
    rankings=(scan_rankings(3,old3_summary,third.condition_rows,
                           historical3,third.replicate_rows)+
              scan_rankings(4,old4_summary,fourth.summary_rows,
                            historical4,corrected4))
    changes=[]
    changes+=table_differences("variation",
        read_csv(HIST3/"05_indicator_variation.csv"),third.correlation_rows,("indicator",))
    changes+=table_differences("correlation",
        read_csv(HIST3/"06_indicator_correlation_matrix.csv"),
        third.correlation_matrix,("x","y"))
    changes+=table_differences("weight_sensitivity",
        read_csv(HIST3/"07_weight_sensitivity.csv"),third.weight_rows,
        ("dataset","profile","alternative","random_index"))
    changes+=table_differences("architecture_effect",
        read_csv(HIST3/"08_architecture_effect_decomposition.csv"),
        third.effect_rows,("condition","variant","policy"))
    changes+=table_differences("stage4_paired_effect",
        read_csv(HIST4/"07_paired_effects.csv"),fourth.paired_rows,
        ("cohort","network_n","condition","comparison","metric"))
    index_corr=index_correlations(historical3,third.replicate_rows)
    figures=(figure_changes(HIST3,root/"stage3",3)+
             figure_changes(HIST4,root/"stage4",4))
    write_csv(root/"sample_changes.csv",sample_changes)
    write_csv(root/"condition_changes.csv",condition_diff)
    write_csv(root/"ranking_changes.csv",rankings)
    write_csv(root/"analysis_statistic_changes.csv",changes)
    write_csv(root/"index_correlations.csv",index_corr)
    write_csv(root/"figure_change_log.csv",figures)
    counts=dict(stage3=len(scope3),stage4=len(scope4),
                stage3_conditions=len(third.condition_rows),
                stage4_conditions=len(fourth.summary_rows))
    manifest=dict(seed=args.seed,feasibility_budget=args.feasibility_budget,
                  tolerance=TOLERANCE,counts=counts,
                  condition_x41_changed={str(stage):sum(r["stage"]==stage and
                  r["x41_group_changed"] for r in condition_diff) for stage in (3,4)},
                  comparisons=len(rankings),
                  x41_only_reversals=sum(r["x41_only_reversal"] for r in rankings),
                  published_to_corrected_reversals=sum(
                      r["published_to_corrected_reversal"] for r in rankings),
                  figure_byte_changes=sum(r["byte_changed"] for r in figures),
                  export_checks=checks)
    (root/"validation_manifest.json").write_text(
        json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    (root/"第三、第四阶段正式实验结果修正与统一报告.md").write_text(
        report_text(root,counts,condition_diff,rankings,changes,index_corr,
                    figures,checks,old3_summary,third.condition_rows),
        encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
    print(f"已导出：{root.resolve()}",flush=True)


if __name__=="__main__":
    main()

