"""正式结果修正的匹配与数值验收；不修改仿真和历史文件。"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import comb, isclose, prod, sqrt
from random import Random
from statistics import fmean, stdev
from typing import Iterable, Mapping

from .comprehensive_eval import INDICATOR_CODES


WEIGHTS = (.2, .3, .3, .2)
TOLERANCE = 1e-11


def _float(value: object) -> float:
    return float(value)


def _close(left: object, right: object) -> bool:
    if left in (None, "") and right in (None, ""):
        return True
    try:
        return isclose(_float(left), _float(right), rel_tol=TOLERANCE,
                       abs_tol=TOLERANCE)
    except (TypeError, ValueError):
        return str(left) == str(right)


def _require(left: object, right: object, label: str) -> None:
    if not _close(left, right):
        raise AssertionError(f"{label}: {left!r} != {right!r}")


def indices_and_scores(row: Mapping[str, object]) -> tuple[tuple[float, ...], float, float]:
    """直接从 13 个指标重算四维与两个综合算子。"""
    values = [_float(row[code]) for code in INDICATOR_CODES]
    if any(not -TOLERANCE <= value <= 1+TOLERANCE for value in values):
        raise AssertionError("indicator outside [0,1]")
    parts = (fmean(values[:4]), fmean(values[4:7]),
             fmean(values[7:10]), fmean(values[10:13]))
    wp = prod(value**weight for value, weight in zip(parts, WEIGHTS))
    ws = sum(value*weight for value, weight in zip(parts, WEIGHTS))
    return parts, wp, ws


def stage3_key(row: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in
                 ("experiment", "condition", "variant", "nodes", "scenario", "policy"))


def stage4_key(row: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in
                 ("cohort", "network_n", "topology_seed", "condition", "variant",
                  "policy", "edge_quota", "reserve_cut", "intensity"))


def scope_name(row: Mapping[str, object]) -> str:
    if row["cohort"] == "difficulty_grid":
        return (f'Stage4_stress_{row["topology_seed"]}_{row["edge_quota"]}_'
                f'{row["reserve_cut"]}_{row["intensity"]}')
    return (f'Stage4_{row["network_n"]}_{row["topology_seed"]}_'
            f'{row["condition"]}_{row["variant"]}')


def _unique(rows: Iterable[Mapping[str, object]], key, label: str):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise AssertionError(f"duplicate {label}: {identity}")
        result[identity] = row
    return result


def validate_replayed_rows(
    stage: int, old_rows: Iterable[Mapping[str, object]],
    new_rows: Iterable[Mapping[str, object]],
    scope_rows: Iterable[Mapping[str, object]], *, expected_changes: int | None = None,
) -> list[dict]:
    """全键一一匹配、核对非 X41 结果与审查前后见证，再产生差异。"""
    old_rows, new_rows, scope_rows = tuple(old_rows), tuple(new_rows), tuple(scope_rows)
    key = stage3_key if stage == 3 else stage4_key
    old = _unique(old_rows, key, "historical row")
    new = _unique(new_rows, key, "replayed row")
    scope = _unique(scope_rows, lambda r: (str(r["scenario"]), str(r["policy"])),
                    "scope row")
    if set(old) != set(new):
        raise AssertionError("replayed experiment identifiers do not match history")
    matched_scope = set()
    changes = []
    shared_fields = (("suite", "experiment", "condition", "variant", "nodes",
                      "intensity", "deadline_s", "scenario", "policy", "r_no",
                      "delta_r", "episodes", "timely", "late", "unrecovered",
                      "never_interrupted", "raw_mean_recovery_s",
                      "raw_mean_shift_km", "raw_terminal_margin",
                      "activation_count", "cancelled_plans") if stage == 3 else
                     ("cohort", "network_n", "topology_seed", "condition",
                      "variant", "policy", "edge_quota", "reserve_cut",
                      "intensity", "affected_tasks", "q_after_damage",
                      "failed_nodes", "failed_links", "attack_fingerprint",
                      "delta_r", "r_rec", "r_no"))
    for identity, before in old.items():
        after = new[identity]
        for field in shared_fields:
            _require(before[field], after[field], f"{identity} {field}")
        for code in INDICATOR_CODES:
            if code != "X41":
                _require(before[code], after[code], f"{identity} {code}")
        for i in (1, 2, 3):
            _require(before[f"I{i}"], after[f"I{i}"], f"{identity} I{i}")
        parts, wp, ws = indices_and_scores(after)
        for i, value in enumerate(parts, 1):
            _require(value, after[f"I{i}"], f"{identity} recomputed I{i}")
        _require(wp, after["wp"], f"{identity} recomputed WP")
        _require(ws, after["ws"], f"{identity} recomputed WS")
        scenario = str(before["scenario"]) if stage == 3 else scope_name(before)
        scope_id = (scenario, str(before["policy"]))
        entry = scope.get(scope_id)
        if entry is None:
            _require(before["X41"], after["X41"], f"{identity} unexpected X41 change")
            _require(before["I4"], after["I4"], f"{identity} unexpected I4 change")
            _require(before["wp"], after["wp"], f"{identity} unexpected WP change")
            _require(before["ws"], after["ws"], f"{identity} unexpected WS change")
            continue
        if scope_id in matched_scope:
            raise AssertionError(f"scope row matched twice: {scope_id}")
        matched_scope.add(scope_id)
        for field, expected in (("stage", stage), ("experiment", before["experiment"]
                                  if stage == 3 else before["cohort"]),
                                 ("condition", before["condition"]),
                                 ("variant", before["variant"]),
                                 ("nodes", before["nodes"] if stage == 3
                                  else before["network_n"])):
            _require(entry[field], expected, f"{identity} scope {field}")
        for name, left, right in (("X41", "old_x41", "new_x41"),
                                  ("WP", "old_wp", "new_wp"),
                                  ("WS", "old_ws", "new_ws")):
            historical = "X41" if name == "X41" else name.lower()
            _require(before[historical], entry[left], f"{identity} old {name}")
            _require(after[historical], entry[right], f"{identity} new {name}")
        if _close(before["X41"], after["X41"]):
            raise AssertionError(f"scope claims unchanged X41: {identity}")
        changes.append(dict(stage=stage, identity="|".join(identity),
                            scenario=scenario, policy=before["policy"],
                            old_x41=_float(before["X41"]), new_x41=_float(after["X41"]),
                            old_i4=_float(before["I4"]), new_i4=_float(after["I4"]),
                            old_wp=_float(before["wp"]), new_wp=_float(after["wp"]),
                            old_ws=_float(before["ws"]), new_ws=_float(after["ws"])))
    if matched_scope != set(scope):
        raise AssertionError(f"unmatched scope rows: {set(scope)-matched_scope}")
    if expected_changes is not None and len(changes) != expected_changes:
        raise AssertionError(f"stage {stage} X41 changes {len(changes)} != {expected_changes}")
    return changes


def validate_stage3_conditions(rows: Iterable[Mapping[str, object]],
                               summaries: Iterable[Mapping[str, object]]) -> None:
    grouped = defaultdict(list)
    group_key = lambda r: tuple(str(r[f]) for f in
                                ("experiment", "condition", "variant", "nodes", "policy"))
    for row in rows:
        grouped[group_key(row)].append(row)
    saved = _unique(summaries, group_key, "stage3 condition")
    if set(grouped) != set(saved):
        raise AssertionError("stage3 condition groups differ")
    for identity, group in grouped.items():
        summary = saved[identity]
        _require(len(group), summary["replicates"], f"{identity} sample count")
        for field in (*INDICATOR_CODES, "I1", "I2", "I3", "I4", "wp", "ws"):
            _require(fmean(_float(r[field]) for r in group), summary[field],
                     f"{identity} mean {field}")
        wp_values = [_float(r["wp"]) for r in group]
        sd = stdev(wp_values) if len(group)>1 else 0.0
        ci = 1.96*sd/sqrt(len(group))
        for field, value in (("wp_sd", sd), ("wp_ci95", ci),
                             ("wp_ci_low", fmean(wp_values)-ci),
                             ("wp_ci_high", fmean(wp_values)+ci),
                             ("per_replicate_wp", fmean(wp_values))):
            _require(value, summary[field], f"{identity} {field}")
        _, helper, _ = indices_and_scores(summary)
        _require(helper, summary["wp_from_mean_indicators"],
                 f"{identity} helper WP")
        _require(fmean(_float(r["delta_r"]) for r in group),
                 summary["mean_delta_r"], f"{identity} delta R")


def bootstrap_interval(values: Iterable[float], seed: int,
                       draws: int = 2000) -> tuple[float, float]:
    values = tuple(values)
    if len(values) == 1:
        return values[0], values[0]
    rng = Random(seed)
    means = sorted(fmean(values[rng.randrange(len(values))] for _ in values)
                   for _ in range(draws))
    return means[int(.025*draws)], means[min(draws-1,int(.975*draws))]


def validate_stage4_conditions(rows: Iterable[Mapping[str, object]],
                               summaries: Iterable[Mapping[str, object]],
                               *, seed: int = 42) -> None:
    key = lambda r: tuple(str(r[f]) for f in
                          ("cohort", "network_n", "condition", "variant", "policy",
                           "edge_quota", "reserve_cut", "intensity"))
    grouped = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    saved = _unique(summaries, key, "stage4 condition")
    if set(grouped) != set(saved):
        raise AssertionError("stage4 condition groups differ")
    for index, (identity, group) in enumerate(sorted(grouped.items())):
        summary = saved[identity]
        _require(len(group), summary["samples"], f"{identity} sample count")
        for field in (*INDICATOR_CODES, "I1", "I2", "I3", "I4"):
            _require(fmean(_float(r[field]) for r in group), summary[field],
                     f"{identity} mean {field}")
        for field, saved_field in (("wp", "wp_mean"), ("ws", "ws_mean"),
                                    ("X21", "timely_mean"),
                                    ("delta_r", "delta_r_mean"),
                                    ("r_rec", "r_rec_mean")):
            _require(fmean(_float(r[field]) for r in group), summary[saved_field],
                     f"{identity} {saved_field}")
        scores = [_float(r["wp"]) for r in group]
        low, high = bootstrap_interval(scores, seed+130_000+index)
        for field, value in (("wp_sd", stdev(scores) if len(scores)>1 else 0.0),
                             ("wp_ci_low", low), ("wp_ci_high", high)):
            _require(value, summary[field], f"{identity} {field}")


def rank_change(old_a: float, old_b: float, new_a: float,
                new_b: float, tolerance: float = 1e-12) -> bool:
    def sign(value: float) -> int:
        return (value > tolerance) - (value < -tolerance)
    return sign(old_a-old_b)*sign(new_a-new_b) == -1


def validate_stage4_paired(rows: Iterable[Mapping[str, object]],
                           comparisons: Iterable[Mapping[str, object]],
                           *, seed: int = 42) -> None:
    """按共同拓扑种子独立复算既有 42 行配对 bootstrap 和符号检验。"""
    rows, comparisons = tuple(rows), tuple(comparisons)
    indexed = _unique((r for r in rows if r["cohort"] != "difficulty_grid"),
                      lambda r: (str(r["cohort"]), str(r["network_n"]),
                                 str(r["condition"]), str(r["topology_seed"]),
                                 str(r["variant"]), str(r["policy"])), "paired sample")
    mapping = {
        "构型 V12−G_base": ("V12", "SpatialNearestReconfiguration", "G_base", "SpatialNearestReconfiguration"),
        "策略 SN−FF": ("G_base", "SpatialNearestReconfiguration", "G_base", "FirstFitReconfiguration"),
        "协同 V12+SN−G_base+FF": ("V12", "SpatialNearestReconfiguration", "G_base", "FirstFitReconfiguration"),
        "联合−增联 V12−V2": ("V12", "SpatialNearestReconfiguration", "V2", "SpatialNearestReconfiguration"),
    }
    for index, row in enumerate(comparisons):
        va,pa,vb,pb = mapping[str(row["comparison"])]
        prefix = (str(row["cohort"]), str(row["network_n"]), str(row["condition"]))
        seeds = sorted({key[3] for key in indexed if key[:3] == prefix})
        field = str(row["metric"])
        differences = [_float(indexed[(*prefix,s,va,pa)][field])
                       - _float(indexed[(*prefix,s,vb,pb)][field])
                       for s in seeds if (*prefix,s,va,pa) in indexed
                       and (*prefix,s,vb,pb) in indexed]
        if not differences:
            raise AssertionError(f"unpaired comparison: {index}")
        low, high = bootstrap_interval(differences, seed+140_000+index)
        wins = sum(d > 1e-12 for d in differences)
        losses = sum(d < -1e-12 for d in differences)
        ties = len(differences)-wins-losses
        for name, expected in (("samples", len(differences)),
                               ("mean_difference", fmean(differences)),
                               ("ci_low", low), ("ci_high", high),
                               ("wins", wins), ("losses", losses), ("ties", ties)):
            _require(expected, row[name], f"paired row {index} {name}")
        n = wins+losses
        expected_p = (min(1.0, 2*sum(comb(n,i) for i in
                       range(min(wins,losses)+1))/2**n) if n else None)
        if expected_p is None:
            if row["sign_test_p"] not in (None, ""):
                raise AssertionError(f"unexpected sign p: {index}")
        else:
            _require(expected_p, row["sign_test_p"], f"paired row {index} sign p")


def scan_rankings(stage: int, old_conditions: Iterable[Mapping[str, object]],
                  new_conditions: Iterable[Mapping[str, object]],
                  old_runs: Iterable[Mapping[str, object]],
                  new_runs: Iterable[Mapping[str, object]]) -> list[dict]:
    """扫描同条件策略对与同策略构型对；CI 由同种子差值计算。"""
    old_conditions, new_conditions = tuple(old_conditions), tuple(new_conditions)
    old_runs, new_runs = tuple(old_runs), tuple(new_runs)
    if stage == 3:
        condition_key = lambda r: tuple(str(r[f]) for f in
                                       ("experiment", "condition", "variant", "nodes", "policy"))
        base_fields = ("experiment", "condition", "nodes", "intensity", "deadline_s")
        unit = lambda r: str(r["scenario"]).rsplit("_", 1)[-1]
    else:
        condition_key = lambda r: tuple(str(r[f]) for f in
                                       ("cohort", "network_n", "condition", "variant", "policy",
                                        "edge_quota", "reserve_cut", "intensity"))
        base_fields = ("cohort", "network_n", "condition", "edge_quota",
                       "reserve_cut", "intensity")
        unit = lambda r: str(r["topology_seed"])
    old_map = _unique(old_conditions, condition_key, "old ranking condition")
    new_map = _unique(new_conditions, condition_key, "new ranking condition")
    if set(old_map) != set(new_map):
        raise AssertionError("ranking condition identifiers differ")
    old_by_condition = defaultdict(list)
    new_by_condition = defaultdict(list)
    for row in old_runs:
        old_by_condition[condition_key(row)].append(row)
    for row in new_runs:
        new_by_condition[condition_key(row)].append(row)
    grouped = defaultdict(list)
    for identity, new in new_map.items():
        base = tuple(str(new[f]) for f in base_fields)
        grouped[("strategy", *base, str(new["variant"]))].append(identity)
        grouped[("architecture", *base, str(new["policy"]))].append(identity)
    output = []
    for group_key in sorted(grouped):
        identities = sorted(grouped[group_key])
        for a_id,b_id in combinations(identities,2):
            before_a,before_b = old_map[a_id],old_map[b_id]
            after_a,after_b = new_map[a_id],new_map[b_id]
            a_name = str(after_a["policy"] if group_key[0] == "strategy" else after_a["variant"])
            b_name = str(after_b["policy"] if group_key[0] == "strategy" else after_b["variant"])
            old_a, old_b = (_float(before_a["per_replicate_wp"]),
                            _float(before_b["per_replicate_wp"])) if stage == 3 else (
                            _float(before_a["wp_mean"]),_float(before_b["wp_mean"]))
            new_a, new_b = (_float(after_a["wp"]),_float(after_b["wp"])) if stage == 3 else (
                            _float(after_a["wp_mean"]),_float(after_b["wp_mean"]))
            published_a,published_b = (_float(before_a["wp"]),_float(before_b["wp"])) if stage == 3 else (old_a,old_b)
            samples_a = _unique(new_by_condition[a_id],unit,"ranking sample A")
            samples_b = _unique(new_by_condition[b_id],unit,"ranking sample B")
            if set(samples_a) != set(samples_b):
                raise AssertionError(f"comparison samples are not paired: {a_id}, {b_id}")
            differences = [_float(samples_a[s]["wp"])-_float(samples_b[s]["wp"])
                           for s in sorted(samples_a)]
            _require(fmean(differences),new_a-new_b,"paired ranking difference")
            sd = stdev(differences) if len(differences)>1 else None
            half = 1.96*sd/sqrt(len(differences)) if sd is not None else None
            output.append(dict(stage=stage, axis=group_key[0],
                               scenario="|".join(group_key[1:]),
                               object_a=a_name, object_b=b_name,
                               old_published_wp_a=published_a,
                               old_published_wp_b=published_b,
                               old_sample_mean_wp_a=old_a,
                               old_sample_mean_wp_b=old_b,
                               corrected_mean_wp_a=new_a,
                               corrected_mean_wp_b=new_b,
                               old_published_difference=published_a-published_b,
                               old_sample_difference=old_a-old_b,
                               corrected_difference=new_a-new_b,
                               published_to_corrected_reversal=rank_change(
                                   published_a,published_b,new_a,new_b),
                               x41_only_reversal=rank_change(old_a,old_b,new_a,new_b),
                               samples=len(differences),
                               corrected_paired_ci_low=(fmean(differences)-half
                                                        if half is not None else None),
                               corrected_paired_ci_high=(fmean(differences)+half
                                                         if half is not None else None),
                               uncertainty_method="paired normal 1.96*sd/sqrt(n)" if half is not None else "n=1: undefined",
                               stable_advantage=(half is not None and
                                                 abs(fmean(differences)) > half)))
    return output

