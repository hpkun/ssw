"""只读复算既有第三、第四阶段 CSV；审查产物写入独立目录。"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.design_loop import (build_air_combat_design_variants,
                             generate_adaptive_capacity_strike,
                             verify_design_variants_equal_budget)
from ssw.thesis_stage4 import _policies, _reserve_downgrade, _scenario
from ssw.air_combat import (generate_air_combat_mission_network,
                            generate_fixed_radius_jamming)
from ssw.comprehensive_eval import evaluate_batch_comprehensive
from ssw.feasibility import (FeasibilityResult, FeasibilityStatus,
                             check_necessary_conditions,
                             find_feasible_configuration,
                             fuse_feasibility_evidence)
from ssw.validation import validate_configuration


CODES = ("X11", "X12", "X13", "X14", "X21", "X22", "X23", "X31",
         "X32", "X33", "X41", "X42", "X43")
WEIGHTS = (.2, .3, .3, .2)
S3 = Path("outputs/thesis_drc_evaluation")
S4 = Path("outputs/thesis_stage4_expansion")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, name):
    return float(row[name])


def near(left, right, tol=1e-11):
    return math.isclose(float(left), float(right), abs_tol=tol, rel_tol=tol)


def indices(row):
    values = [number(row, code) for code in CODES]
    parts = (fmean(values[:4]), fmean(values[4:7]),
             fmean(values[7:10]), fmean(values[10:13]))
    wp = math.prod(p**w for p, w in zip(parts, WEIGHTS))
    ws = sum(p*w for p, w in zip(parts, WEIGHTS))
    return parts, wp, ws


def bootstrap(values, seed, draws=2000):
    values = tuple(values)
    if len(values) == 1:
        return values[0], values[0]
    rng = Random(seed)
    estimates = sorted(fmean(values[rng.randrange(len(values))]
                             for _ in values) for _ in range(draws))
    return estimates[int(.025*draws)], estimates[min(draws-1, int(.975*draws))]


def rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0]*len(values)
    start = 0
    while start < len(order):
        end = start+1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        midrank = (start+end-1)/2+1
        for j in range(start,end):
            result[order[j]] = midrank
        start = end
    return result


def pearson(x, y):
    mx, my = fmean(x), fmean(y)
    numerator = sum((a-mx)*(b-my) for a, b in zip(x, y))
    dx = sum((a-mx)**2 for a in x)
    dy = sum((b-my)**2 for b in y)
    return numerator/math.sqrt(dx*dy) if dx > 1e-24 and dy > 1e-24 else None


def sign_p(wins, losses):
    n = wins+losses
    return None if n == 0 else min(1.0, 2*sum(math.comb(n, i)
                         for i in range(min(wins, losses)+1))/2**n)


def must_equal(label, a, b, findings, tol=1e-11):
    if not near(a, b, tol):
        findings.append(dict(check=label, expected=a, observed=b))


def check_runs(rows, stage, findings):
    for i, row in enumerate(rows):
        parts, wp, ws = indices(row)
        for j, part in enumerate(parts, 1):
            must_equal(f"{stage} row {i} I{j}", part, row[f"I{j}"], findings)
        must_equal(f"{stage} row {i} WP", wp, row["wp"], findings)
        must_equal(f"{stage} row {i} WS", ws, row["ws"], findings)
        must_equal(f"{stage} row {i} X32-delta", number(row, "X32") -
                   number(row, "r_no"), row["delta_r"], findings)


def check_stage3(runs, summaries, correlation, variation, findings):
    key = lambda r: (r["experiment"], r["condition"], r["variant"],
                     r["nodes"], r["policy"])
    grouped = defaultdict(list)
    for row in runs:
        grouped[key(row)].append(row)
    if len(grouped) != len(summaries):
        findings.append(dict(check="stage3 condition count", expected=len(grouped),
                             observed=len(summaries)))
    wp_gap = []
    for row in summaries:
        group = grouped[key(row)]
        if len(group) != int(row["replicates"]):
            findings.append(dict(check="stage3 replicates", expected=len(group),
                                 observed=row["replicates"]))
        means = {code: fmean(number(item, code) for item in group)
                 for code in CODES}
        for code in CODES:
            must_equal(f"stage3 condition {code}", means[code], row[code], findings)
        _, batch_wp, batch_ws = indices(means)
        must_equal("stage3 WP of mean indices", batch_wp, row["wp"], findings)
        must_equal("stage3 WS of mean indices", batch_ws, row["ws"], findings)
        sample_wp = [number(item, "wp") for item in group]
        must_equal("stage3 mean of sample WP", fmean(sample_wp),
                   row["per_replicate_wp"], findings)
        sd = stdev(sample_wp) if len(sample_wp) > 1 else 0
        must_equal("stage3 WP sample sd", sd, row["wp_sd"], findings)
        must_equal("stage3 WP normal CI half-width", 1.96*sd/math.sqrt(len(group)),
                   row["wp_ci95"], findings)
        wp_gap.append(batch_wp-fmean(sample_wp))
    # 原流程在规模套件 4A 之前计算 1C 相关性；分母为 3364 而非全部 6964。
    correlation_runs = [row for row in runs if row["experiment"] != "4A"]
    corr_lookup = {(r["x"], r["y"]): r for r in correlation}
    columns = {code: [number(row, code) for row in correlation_runs]
               for code in CODES}
    ranks = {code: rank(columns[code]) for code in CODES}
    for left in CODES:
        x = columns[left]
        for right in CODES:
            y = columns[right]
            recorded = corr_lookup[left, right]
            for title, observed, expected in (
                ("pearson", recorded["pearson"], pearson(x, y)),
                ("spearman", recorded["spearman"], pearson(ranks[left], ranks[right])),
            ):
                if expected is None:
                    if observed != "":
                        findings.append(dict(check=f"stage3 {title} {left}/{right}",
                                             expected=None, observed=observed))
                else:
                    must_equal(f"stage3 {title} {left}/{right}", expected,
                               observed, findings, tol=1e-9)
    for row in variation:
        values = [number(sample, row["indicator"])
                  for sample in correlation_runs]
        must_equal("variation min", min(values), row["minimum"], findings)
        must_equal("variation max", max(values), row["maximum"], findings)
    return dict(groups=len(grouped), correlation_samples=len(correlation_runs),
                max_wp_of_mean_minus_mean_wp=max(wp_gap),
                min_wp_of_mean_minus_mean_wp=min(wp_gap),
                nonzero_wp_aggregation_gap=sum(abs(g)>1e-12 for g in wp_gap))


def check_stage4(runs, summaries, paired, findings):
    key = lambda r: (r["cohort"], r["network_n"], r["condition"], r["variant"],
                     r["policy"], r["edge_quota"], r["reserve_cut"], r["intensity"])
    grouped = defaultdict(list)
    for row in runs:
        grouped[key(row)].append(row)
    for index, (group_key, group) in enumerate(sorted(grouped.items())):
        row = next(r for r in summaries if key(r) == group_key)
        if len(group) != int(row["samples"]):
            findings.append(dict(check="stage4 samples", expected=len(group),
                                 observed=row["samples"]))
        values = [number(item, "wp") for item in group]
        low, high = bootstrap(values, 42+130_000+index)
        for name, expected in (("wp_mean", fmean(values)),
                               ("wp_sd", stdev(values) if len(values)>1 else 0),
                               ("wp_ci_low", low), ("wp_ci_high", high),
                               ("timely_mean", fmean(number(item, "X21") for item in group)),
                               ("delta_r_mean", fmean(number(item, "delta_r") for item in group))):
            must_equal(f"stage4 group {group_key} {name}", expected, row[name], findings)
    comparison = {"构型 V12−G_base": ("V12", "SpatialNearestReconfiguration", "G_base", "SpatialNearestReconfiguration"),
                  "策略 SN−FF": ("G_base", "SpatialNearestReconfiguration", "G_base", "FirstFitReconfiguration"),
                  "协同 V12+SN−G_base+FF": ("V12", "SpatialNearestReconfiguration", "G_base", "FirstFitReconfiguration"),
                  "联合−增联 V12−V2": ("V12", "SpatialNearestReconfiguration", "V2", "SpatialNearestReconfiguration")}
    indexed = {(r["cohort"], r["network_n"], r["condition"],
                r["topology_seed"], r["variant"], r["policy"]): r for r in runs
               if r["cohort"] != "difficulty_grid"}
    for index, row in enumerate(paired):
        va, pa, vb, pb = comparison[row["comparison"]]
        cohort, n, condition = row["cohort"], row["network_n"], row["condition"]
        seeds = sorted({r["topology_seed"] for r in runs
                        if r["cohort"] == cohort and r["condition"] == condition
                        and r["network_n"] == n})
        differences = [number(indexed[cohort,n,condition,s,va,pa],row["metric"])
                       - number(indexed[cohort,n,condition,s,vb,pb],row["metric"])
                       for s in seeds if (cohort,n,condition,s,va,pa) in indexed
                       and (cohort,n,condition,s,vb,pb) in indexed]
        low, high = bootstrap(differences, 42+140_000+index)
        wins = sum(d>1e-12 for d in differences)
        losses = sum(d< -1e-12 for d in differences)
        for name, expected in (("mean_difference", fmean(differences)),
                               ("ci_low",low),("ci_high",high),
                               ("samples",len(differences)),("wins",wins),
                               ("losses",losses),("ties",len(differences)-wins-losses)):
            must_equal(f"stage4 paired {index} {name}",expected,row[name],findings)
        expected_p=sign_p(wins,losses)
        if expected_p is None:
            if row["sign_test_p"] != "":
                findings.append(dict(check=f"stage4 paired {index} p",
                                     expected=None,observed=row["sign_test_p"]))
        else:
            must_equal(f"stage4 paired {index} p",expected_p,row["sign_test_p"],findings)
    return dict(groups=len(grouped), paired_rows=len(paired))


def check_weight_profiles(condition_rows, weight_rows, findings):
    profiles = {"均衡等权": (.25,.25,.25,.25),
                "基准权重": WEIGHTS,
                "恢复时效优先": (.15,.45,.25,.15),
                "动态韧性优先": (.15,.25,.45,.15),
                "效费代价优先": (.15,.25,.25,.35)}
    alternatives = {
        "构型": {r["variant"]: tuple(number(r,f"I{i}") for i in range(1,5))
                 for r in condition_rows if r["experiment"] == "3" and
                 r["condition"] == "S2" and r["policy"] == "SpatialNearestReconfiguration"},
        "策略": {r["policy"]: tuple(number(r,f"I{i}") for i in range(1,5))
                 for r in condition_rows if r["experiment"] == "2A" and
                 r["condition"] == "r40"},
    }
    checked = 0
    for row in weight_rows:
        if row["profile"] not in profiles:
            continue
        values = alternatives[row["dataset"]][row["alternative"]]
        weights = profiles[row["profile"]]
        wp = math.prod(v**w for v,w in zip(values,weights))
        ws = sum(v*w for v,w in zip(values,weights))
        must_equal("weight profile WP",wp,row["wp"],findings)
        must_equal("weight profile WS",ws,row["ws"],findings)
        checked += 1
    return checked


def check_weight_random(condition_rows, weight_rows, findings):
    """独立重做拒绝采样与 WP/WS 排序统计，不调用被审查实现。"""
    alternatives = {
        "构型": {r["variant"]: tuple(number(r, f"I{i}") for i in range(1, 5))
               for r in condition_rows if r["experiment"] == "3" and
               r["condition"] == "S2" and r["policy"] == "SpatialNearestReconfiguration"},
        "策略": {r["policy"]: tuple(number(r, f"I{i}") for i in range(1, 5))
               for r in condition_rows if r["experiment"] == "2A" and
               r["condition"] == "r40"},
    }
    for dataset, options in alternatives.items():
        names = sorted(options)
        rng = Random(42)
        hits, orders, taus = [], [], []
        saved = {int(r["random_index"]): r for r in weight_rows
                 if r["dataset"] == dataset and r["profile"] == "随机扰动"}
        for index in range(500):
            while True:
                first = [rng.uniform(.10, .50) for _ in range(3)]
                fourth = 1-sum(first)
                if .10 <= fourth <= .50:
                    weights = (*first, fourth)
                    break
            wp = {name: math.prod(value**weight for value, weight
                  in zip(options[name], weights)) for name in names}
            ws = {name: sum(value*weight for value, weight
                  in zip(options[name], weights)) for name in names}
            hit = max(names, key=lambda name: (wp[name], name)) == max(
                names, key=lambda name: (ws[name], name))
            top = sorted(wp.values(), reverse=True)
            signs = [((wp[a] > wp[b])-(wp[a] < wp[b]),
                      (ws[a] > ws[b])-(ws[a] < ws[b]))
                     for a,b in combinations(names,2)]
            order = fmean(a == b for a,b in signs)
            tau = fmean(a*b for a,b in signs)
            hits.append(hit); orders.append(order); taus.append(tau)
            row = saved[index]
            must_equal("random weight WP gap", top[0]-top[1],
                       row["wp_top_gap"], findings)
            must_equal("random weight tau", tau, row["kendall_tau"], findings)
            must_equal("random weight top hit", int(hit), row["top1_hit"], findings)
        aggregate = next(r for r in weight_rows if r["dataset"] == dataset
                         and r["profile"] == "随机500组")
        for title, expected in (("top1_hit_rate", fmean(hits)),
                                ("pairwise_stability", fmean(orders)),
                                ("kendall_tau", fmean(taus))):
            must_equal("random weight aggregate " + title, expected,
                       aggregate[title], findings)
    return 1000


def distribution(stage, rows):
    output = []
    for code in CODES:
        values = [number(r,code) for r in rows]
        mean = fmean(values)
        output.append(dict(stage=stage, indicator=code, samples=len(values),
                           minimum=min(values),maximum=max(values),mean=mean,
                           variance=fmean((x-mean)**2 for x in values),
                           zero_fraction=sum(abs(x)<1e-12 for x in values)/len(values),
                           full_fraction=sum(abs(x-1)<1e-12 for x in values)/len(values),
                           unique_values=len(set(values))))
    return output


def concordance(stage, rows, key_fn):
    grouped = defaultdict(list)
    for row in rows:
        grouped[key_fn(row)].append(row)
    output = []
    for other in ("X23","X32","X21","delta_r"):
        for composite in ("wp","ws"):
            counts = Counter()
            for group in grouped.values():
                for a,b in combinations(group,2):
                    diff1=number(a,composite)-number(b,composite)
                    diff2=number(a,other)-number(b,other)
                    s1=(diff1>1e-12)-(diff1< -1e-12)
                    s2=(diff2>1e-12)-(diff2< -1e-12)
                    label=("both_tied" if s1==s2==0 else
                           "composite_tied" if s1==0 else
                           "outcome_tied" if s2==0 else
                           "concordant" if s1==s2 else "discordant")
                    counts[label]+=1
            output.append(dict(stage=stage,composite=composite,outcome=other,
                               **{name:counts[name] for name in
                                  ("concordant","discordant","composite_tied",
                                   "outcome_tied","both_tied")}))
    return output


def input_identity(stage4_100, stage4_500, stress, findings):
    summary={}
    for n, rows in ((100,stage4_100),(500,stage4_500)):
        seeds=sorted({int(r["topology_seed"]) for r in rows})
        coordinates=[]
        links=[]
        targets=[]
        for seed in seeds:
            variants=build_air_combat_design_variants(n,seed_net=seed)
            verify_design_variants_equal_budget(variants)
            reference=variants["G_base"]
            network=reference.network
            if not (len(network.nodes)==n and len(network.resources)==3*n
                    and len(network.tasks)==n//5 and
                    sum(link.enabled for link in network.links)==5*n
                    and len({r.resource_id for r in network.resources})==3*n
                    and validate_configuration(network,reference.initial_assignments).valid):
                findings.append(dict(check=f"{n}N generated network invariant",
                                     expected="valid sizes and initial assignments",
                                     observed=seed))
            coordinates.append(tuple(node.position for node in network.nodes))
            links.append(tuple((link.source,link.target) for link in network.links
                               if link.enabled))
            targets.append(tuple(task.target_position for task in network.tasks))
        chosen=[r for r in rows if r["variant"]=="G_base" and
                r["policy"]=="SpatialNearestReconfiguration"]
        summary[str(n)]={
            "network_seeds":len(seeds), "unique_coordinates":len(set(coordinates)),
            "unique_enabled_link_sets":len(set(links)),
            "unique_target_sets":len(set(targets)),
            "by_condition":{condition:dict(
                attack_sets=len({r["attack_fingerprint"] for r in chosen
                                 if r["condition"]==condition}),
                immediate_q_values=len({r["q_after_damage"] for r in chosen
                                        if r["condition"]==condition}),
                wp_values=len({r["wp"] for r in chosen
                               if r["condition"]==condition}))
                for condition in sorted({r["condition"] for r in chosen})}}
        # 定向打击要求同一网络种子下五构型/两构型和四策略共用物理失效集合。
        for seed in seeds:
            subset=[r for r in rows if int(r["topology_seed"])==seed
                    and r["condition"]=="S2_targeted_k10pct"]
            if len({r["attack_fingerprint"] for r in subset})!=1:
                findings.append(dict(check=f"{n}N targeted paired attack",
                                     expected=1,observed=seed))
    grid=defaultdict(list)
    for row in stress:
        grid[(row["topology_seed"],row["edge_quota"],
              row["reserve_cut"],row["intensity"])].append(row)
    if not (len(grid)==8*3*3*3 and all(len(group)==4 for group in grid.values())):
        findings.append(dict(check="stress 27-cell coverage",
                             expected="216 paired cases, four policies each",
                             observed=(len(grid),Counter(map(len,grid.values())))))
    for seed in sorted({int(row["topology_seed"]) for row in stress}):
        for edge in (3,5,7):
            bundle=generate_air_combat_mission_network(100,seed=seed,
                                                        edges_per_node=edge)
            used={rid for a in bundle.initial_assignments for rid in a.resource_ids}
            previous=set()
            for cut in (0,.5,1):
                changed=_reserve_downgrade(bundle.network,bundle.initial_assignments,
                                            cut,seed+120_000)
                affected={a.resource_id for a,b in zip(bundle.network.resources,
                                                       changed.resources)
                          if a.capacity!=b.capacity}
                if not (previous<=affected and all(rid not in used for rid in affected)
                        and validate_configuration(changed,bundle.initial_assignments).valid):
                    findings.append(dict(check="reserve cut configuration",
                                         expected="nested unused capacity only",
                                         observed=(seed,edge,cut)))
                previous=affected
    summary["difficulty_grid"]={"cases":len(grid),"cells":27,
                                "network_seeds":len({r["topology_seed"] for r in stress})}
    return summary


def witness_revalidation(saved_evidence, findings):
    lookup={(int(r["topology_seed"]),r["condition"],r["variant"]):r
            for r in saved_evidence}
    output=[]
    for seed in sorted({key[0] for key in lookup}):
        variants=build_air_combat_design_variants(100,seed_net=seed)
        rng=Random(seed+90_000)
        center=(rng.uniform(115.0,155.0),rng.uniform(25.0,175.0))
        strike=generate_adaptive_capacity_strike(variants["G_base"].network,10,
                                                 tie_seed=seed+100_000)
        for condition in ("S1_area_r40","S2_targeted_k10pct"):
            for name in ("G_base","V12"):
                bundle=variants[name]
                disturbance=(generate_fixed_radius_jamming(
                    bundle.network,center,40).disturbance
                    if condition=="S1_area_r40" else strike)
                scenario=_scenario(bundle.network,bundle.initial_assignments,
                                   disturbance,f"audit_{seed}_{condition}_{name}")
                batch=evaluate_batch_comprehensive((scenario,),
                                                    _policies(100))
                damaged=bundle.network.apply_disturbance(disturbance)
                nc=check_necessary_conditions(damaged)
                budget=int(lookup[seed,condition,name]["search_budget"])
                search=(find_feasible_configuration(damaged,
                    bundle.initial_assignments,budget=budget)
                    if nc.feasible_possible else
                    FeasibilityResult(FeasibilityStatus.UNKNOWN,None,0))
                valid={run.policy_name:validate_configuration(
                    damaged,run.result.final_assignments).valid
                    for run in batch.runs}
                fused=fuse_feasibility_evidence(
                    damaged,search,
                    (tuple(run.result.final_assignments) for run in batch.runs),
                    nc_result=nc)
                saved=lookup[seed,condition,name]
                if not (fused.status.value==saved["fused_status"]
                        and search.status.value==saved["search_status"]
                        and ("VERIFIED_WITNESS" in fused.sources)==
                        (saved["verified_witness"]=="True")
                        and "|".join(fused.sources)==saved["sources"]):
                    findings.append(dict(check="witness evidence replay",
                                         expected=fused.status.value,
                                         observed=(seed,condition,name,saved["fused_status"])))
                output.append(dict(seed=seed,condition=condition,variant=name,
                                   raw_search=search.status.value,
                                   nc_possible=nc.feasible_possible,
                                   fused=fused.status.value,
                                   valid_witnesses=sum(valid.values()),
                                   valid_policy_names="|".join(name for name,yes in valid.items()
                                                               if yes)))
    return output


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ["check"])
        writer.writeheader()
        writer.writerows(rows)


def check_json_mirrors(stage3, stage3_summary, stage4_100, stage4_500,
                       stress, evidence, findings):
    """核对正式 JSON 与对应 CSV 的行序及关键数值，避免导出时错位。"""
    j3=json.loads((S3/"summary_metrics.json").read_text(encoding="utf-8"))
    j4=json.loads((S4/"summary_metrics.json").read_text(encoding="utf-8"))
    pairs=(("stage3 runs",stage3,j3["replicate_rows"],("wp","X41","delta_r")),
           ("stage3 groups",stage3_summary,j3["condition_rows"],("wp","per_replicate_wp")),
           ("stage4 100",stage4_100,j4["ensemble_rows"],("wp","delta_r")),
           ("stage4 500",stage4_500,j4["scale_rows"],("wp","delta_r")),
           ("stage4 grid",stress,j4["stress_rows"],("wp","delta_r")),
           ("stage4 evidence",evidence,j4["evidence_rows"],()))
    for label, csv_rows, json_rows, numeric_fields in pairs:
        if len(csv_rows)!=len(json_rows):
            findings.append(dict(check=label+" JSON count",expected=len(csv_rows),
                                 observed=len(json_rows)))
            continue
        for i,(left,right) in enumerate(zip(csv_rows,json_rows)):
            for field in numeric_fields:
                must_equal(f"{label} JSON {i} {field}",left[field],right[field],findings)
    return {label:len(csv_rows) for label,csv_rows,_,_ in pairs}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="outputs/technical_audit")
    args=parser.parse_args()
    destination=Path(args.output_dir)
    destination.mkdir(parents=True,exist_ok=True)
    stage3=read_csv(S3/"03_per_replicate_indicators.csv")
    stage3_summary=read_csv(S3/"04_batch_condition_summary.csv")
    stage4_100=read_csv(S4/"02_independent_topology_runs_100n.csv")
    stage4_500=read_csv(S4/"03_independent_topology_runs_500n.csv")
    stress=read_csv(S4/"04_difficulty_grid_runs.csv")
    stage4=stage4_100+stage4_500+stress
    findings=[]
    check_runs(stage3,"stage3",findings)
    check_runs(stage4,"stage4",findings)
    summaries={
        "stage3":check_stage3(stage3,stage3_summary,
                              read_csv(S3/"06_indicator_correlation_matrix.csv"),
                              read_csv(S3/"05_indicator_variation.csv"),findings),
        "stage4":check_stage4(stage4,read_csv(S4/"06_condition_summary.csv"),
                              read_csv(S4/"07_paired_effects.csv"),findings),
    }
    summaries["weight_profile_rows_checked"]=check_weight_profiles(
        stage3_summary,read_csv(S3/"07_weight_sensitivity.csv"),findings)
    summaries["weight_random_rows_checked"]=check_weight_random(
        stage3_summary,read_csv(S3/"07_weight_sensitivity.csv"),findings)
    summaries["inputs"]=input_identity(stage4_100,stage4_500,stress,findings)
    summaries["row_counts"]={"stage3_runs":len(stage3),
                              "stage3_conditions":len(stage3_summary),
                              "stage4_100":len(stage4_100),
                              "stage4_500":len(stage4_500),
                              "stage4_stress":len(stress),
                              "stage4_evidence":len(read_csv(S4/"05_feasibility_evidence.csv"))}
    evidence=read_csv(S4/"05_feasibility_evidence.csv")
    summaries["json_mirror_rows"]=check_json_mirrors(
        stage3,stage3_summary,stage4_100,stage4_500,stress,evidence,findings)
    summaries["evidence"]={status:sum(r["fused_status"]==status for r in evidence)
                            for status in ("FEASIBLE","INFEASIBLE","UNKNOWN")}
    summaries["evidence"]["raw_unknown"]=sum(r["search_status"]=="UNKNOWN"
                                                  for r in evidence)
    summaries["evidence"]["marked_witness"]=sum(r["verified_witness"]=="True"
                                                    for r in evidence)
    witnesses=witness_revalidation(evidence,findings)
    write_csv(destination/"witness_revalidation.csv",witnesses)
    summaries["evidence"]["revalidated_scenarios"]=len(witnesses)
    summaries["evidence"]["all_have_valid_complete_witness"]=all(
        r["valid_witnesses"]>0 for r in witnesses)
    distributions=distribution("3",stage3)+distribution("4",stage4)
    write_csv(destination/"indicator_distribution.csv",distributions)
    comparisons=concordance("3",stage3,lambda r:r["scenario"])
    comparisons+=concordance("4",stage4,lambda r:(r["cohort"],r["topology_seed"],
                        r["condition"],r["variant"],r["edge_quota"],
                        r["reserve_cut"],r["intensity"]))
    write_csv(destination/"composite_outcome_concordance.csv",comparisons)
    summaries["numeric_mismatch_count"]=len(findings)
    (destination/"independent_data_audit.json").write_text(
        json.dumps(summaries,ensure_ascii=False,indent=2),encoding="utf-8")
    write_csv(destination/"numeric_mismatches.csv",findings)
    print(json.dumps(summaries["row_counts"],ensure_ascii=False))
    print("numeric mismatches:",len(findings))
    print("input identity:",json.dumps(summaries["inputs"],ensure_ascii=False))
    if findings:
        print("first mismatch:",findings[0])
        raise SystemExit(1)


if __name__=="__main__":
    main()
