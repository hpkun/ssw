"""核对修正正式导出；--repeat 以原种子再跑两阶段并精确比较非时间数据。"""

import argparse
import hashlib
import json
import math
import sys
from itertools import combinations
from math import prod
from random import Random
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.thesis_experiments import run_thesis_experiments
from ssw.thesis_stage4 import run_stage4_expansion
from ssw.comprehensive_eval import WEIGHT_PROFILES


ROOT = Path("outputs/thesis_corrected_formal")
OLD3 = Path("outputs/thesis_drc_evaluation")
OLD4 = Path("outputs/thesis_stage4_expansion")
UNCHANGED = (
    (OLD3, ROOT/"stage3", "01_indicator_definitions.csv"),
    (OLD3, ROOT/"stage3", "02_structural_gradients.csv"),
    (OLD3, ROOT/"stage3", "10_dynamic_trajectories.csv"),
    (OLD4, ROOT/"stage4", "01_fixed_topology_replicate_audit.csv"),
    (OLD4, ROOT/"stage4", "05_feasibility_evidence.csv"),
    (OLD4, ROOT/"stage4", "08_representative_trajectories.csv"),
)
TIMING_KEYS = {"wall_seconds", "performance_rows", "scenario_elapsed_ms",
               "planning_times_ms", "planning_mean_ms", "planning_p95_ms",
               "planning_max_ms", "scenario_mean_ms"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def without_timing(value):
    if isinstance(value, dict):
        return {k:without_timing(v) for k,v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [without_timing(v) for v in value]
    return value


def verify_weight_sensitivity(stage3):
    """独立以逐样本四维值复算固定和 500 组随机权重输出。"""
    rows=stage3["replicate_rows"]
    options={
        "构型": {name:[tuple(r[f"I{i}"] for i in range(1,5)) for r in rows
                    if r["experiment"]=="3" and r["condition"]=="S2"
                    and r["variant"]==name and
                    r["policy"]=="SpatialNearestReconfiguration"]
                 for name in ("G_base","V1","V2","V12","V3")},
        "策略": {name:[tuple(r[f"I{i}"] for i in range(1,5)) for r in rows
                    if r["experiment"]=="2A" and r["condition"]=="r40"
                    and r["policy"]==name]
                 for name in ("NoReconfiguration","FirstFitReconfiguration",
                              "PrioritySwapReconfiguration","SpatialNearestReconfiguration")},
    }
    saved={(r["dataset"],r["profile"],r["alternative"],r.get("random_index")):
           r for r in stage3["weight_rows"]}
    if len(saved)!=len(stage3["weight_rows"]):
        raise AssertionError("duplicate corrected weight rows")
    for dataset,groups in options.items():
        names=sorted(groups)
        if any(not groups[name] for name in names):
            raise AssertionError("empty weight alternative")

        def scores(weights):
            return {name:(fmean(prod(value**weight for value,weight in zip(v,weights))
                                for v in groups[name]),
                          fmean(sum(value*weight for value,weight in zip(v,weights))
                                for v in groups[name])) for name in names}

        for profile,weights in WEIGHT_PROFILES.items():
            for name,(wp,ws) in scores(weights).items():
                saved_row=saved[dataset,profile,name,None]
                if not (math.isclose(wp,saved_row["wp"],abs_tol=1e-12)
                        and math.isclose(ws,saved_row["ws"],abs_tol=1e-12)):
                    raise AssertionError("fixed weight profile differs from sample-first calculation")
        rng=Random(42)
        hits,orders,taus=[],[],[]
        for index in range(500):
            while True:
                first=[rng.uniform(.10,.50) for _ in range(3)]
                fourth=1-sum(first)
                if .10<=fourth<=.50:
                    weights=(*first,fourth)
                    break
            score=scores(weights)
            wp={name:score[name][0] for name in names}
            ws={name:score[name][1] for name in names}
            hit=max(names,key=lambda n:(wp[n],n))==max(names,key=lambda n:(ws[n],n))
            top=sorted(wp.values(),reverse=True)
            signs=[((wp[a]>wp[b])-(wp[a]<wp[b]),
                    (ws[a]>ws[b])-(ws[a]<ws[b])) for a,b in combinations(names,2)]
            order=fmean(a==b for a,b in signs)
            tau=fmean(a*b for a,b in signs)
            hits.append(hit);orders.append(order);taus.append(tau)
            row=saved[dataset,"随机扰动","ALL",index]
            if not (math.isclose(top[0]-top[1],row["wp_top_gap"],abs_tol=1e-12)
                    and math.isclose(tau,row["kendall_tau"],abs_tol=1e-12)
                    and int(hit)==row["top1_hit"]):
                raise AssertionError("random weight result differs from sample-first calculation")
        aggregate=saved[dataset,"随机500组","ALL",None]
        if not all(math.isclose(actual,aggregate[field],abs_tol=1e-12)
                   for field,actual in (("top1_hit_rate",fmean(hits)),
                                        ("pairwise_stability",fmean(orders)),
                                        ("kendall_tau",fmean(taus)))):
            raise AssertionError("random weight summary differs")


def verify_files():
    for old,new,name in UNCHANGED:
        if digest(old/name)!=digest(new/name):
            raise AssertionError(f"unrelated historical data changed: {name}")
    for stage,count in (("stage3",8),("stage4",13)):
        folder=ROOT/stage/"figures"
        pngs=sorted(folder.glob("*.png"))
        if len(pngs)!=count or len(list(folder.glob("*.svg")))!=count:
            raise AssertionError(f"{stage} figure count differs")
        from PIL import Image
        for png in pngs:
            if not png.with_suffix(".svg").exists():
                raise AssertionError(f"missing SVG for {png.name}")
            with Image.open(png) as picture:
                dpi=picture.info.get("dpi",(0,0))
                if any(abs(value-300)>1 for value in dpi):
                    raise AssertionError(f"PNG is not 300 DPI: {png.name}: {dpi}")
    manifest=json.loads((ROOT/"validation_manifest.json").read_text(encoding="utf-8"))
    if manifest["counts"]!={"stage3":792,"stage4":132,
                             "stage3_conditions":608,"stage4_conditions":164}:
        raise AssertionError("formal correction counts differ")
    stage3=json.loads((ROOT/"stage3"/"summary_metrics.json").read_text(encoding="utf-8"))
    for row in stage3["weight_rows"]:
        if row["profile"]!="基准权重":
            continue
        if row["dataset"]=="构型":
            chosen=[r for r in stage3["replicate_rows"]
                    if r["experiment"]=="3" and r["condition"]=="S2"
                    and r["variant"]==row["alternative"]
                    and r["policy"]=="SpatialNearestReconfiguration"]
        else:
            chosen=[r for r in stage3["replicate_rows"]
                    if r["experiment"]=="2A" and r["condition"]=="r40"
                    and r["policy"]==row["alternative"]]
        if not chosen or not math.isclose(row["wp"],fmean(r["wp"] for r in chosen),
                                          rel_tol=1e-12,abs_tol=1e-12):
            raise AssertionError("weight profile does not use sample-first WP")
    verify_weight_sensitivity(stage3)
    return manifest


def verify_repeat():
    verified=[]
    for stage,run in (("stage3",lambda:run_thesis_experiments(quick=False,seed=42)),
                      ("stage4",lambda:run_stage4_expansion(quick=False,seed=42,
                                                               feasibility_budget=500))):
        print(f"固定种子重跑 {stage}...",flush=True)
        saved=json.loads((ROOT/stage/"summary_metrics.json").read_text(encoding="utf-8"))
        repeated=asdict(run())
        left=without_timing(saved)
        right=without_timing(repeated)
        if left!=right:
            for key in left:
                if left[key]!=right[key]:
                    raise AssertionError(f"{stage} non-time result changed: {key}")
            raise AssertionError(f"{stage} non-time result changed")
        print(f"{stage} 全部非时间类结构化结果逐字段完全一致",flush=True)
        verified.append(stage)
    (ROOT/"repeat_verification.json").write_text(
        json.dumps(dict(seed=42, feasibility_budget=500,
                        stages=verified, non_time_exact=True),
                   ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat",action="store_true")
    args=parser.parse_args()
    manifest=verify_files()
    print("历史不变量、图数、SVG 配对和 PNG 300 DPI 验收通过",flush=True)
    if args.repeat:
        verify_repeat()
    print(json.dumps(dict(counts=manifest["counts"],
                          repeated=bool(args.repeat)),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
