"""正式结果修正：非线性口径、完整匹配与排序变化。"""

import csv
from dataclasses import replace
from pathlib import Path
from math import prod
from statistics import fmean

import pytest

from ssw.comprehensive_eval import evaluate_batch_comprehensive
from ssw.formal_correction import (indices_and_scores, rank_change,
                                   scan_rankings, scope_name,
                                   validate_replayed_rows)
from ssw.models import Disturbance
from ssw.policies import NoReconfiguration
from ssw.scenarios import small_scenario
from ssw.thesis_experiments import _phase_rows, _sample_weight_sensitivity


ROOT = Path(__file__).resolve().parents[1]


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _corrected_copy(old, scope):
    new = dict(old, X41=float(scope["new_x41"]))
    parts, wp, ws = indices_and_scores(new)
    for i, value in enumerate(parts, 1):
        new[f"I{i}"] = value
    new.update(wp=wp, ws=ws)
    return new


def test_third_stage_main_wp_is_mean_of_sample_scores():
    case = small_scenario()
    quiet = replace(case, disturbance=Disturbance(),
                    failed_resource_id=None, name="quiet")
    damaged = replace(case, name="damaged")
    batch = evaluate_batch_comprehensive((quiet, damaged),
                                         (NoReconfiguration(),))
    summaries, samples, trajectories = [], [], []
    _phase_rows(batch, "audit", "demo", "mixed", "same", 8, None, 5,
                summaries, samples, trajectories)
    summary = summaries[0]
    assert summary["wp"] == pytest.approx(fmean(r["wp"] for r in samples))
    assert summary["ws"] == pytest.approx(fmean(r["ws"] for r in samples))
    assert summary["wp_ci_low"] == pytest.approx(summary["wp"]-summary["wp_ci95"])
    assert summary["wp_ci_high"] == pytest.approx(summary["wp"]+summary["wp_ci95"])
    assert summary["wp"] != pytest.approx(summary["wp_from_mean_indicators"])


def test_formal_weight_profiles_score_each_replicate_before_averaging():
    alternatives = {"A": ((1.0,.1,1.0,1.0),(.1,1.0,1.0,1.0)),
                    "B": ((.5,.5,1.0,1.0),(.5,.5,1.0,1.0))}
    result = _sample_weight_sensitivity(alternatives,seed=42)
    weights=(.2,.3,.3,.2)
    expected=fmean(prod(value**weight for value,weight in zip(vector,weights))
                   for vector in alternatives["A"])
    from_means=prod(fmean(v[i] for v in alternatives["A"])**weight
                    for i,weight in enumerate(weights))
    assert result.profiles["基准权重"]["A"][0] == pytest.approx(expected)
    assert expected != pytest.approx(from_means)


def test_stage3_scope_matches_exactly_once_and_rejects_missing_or_duplicate():
    scope = next(r for r in _csv(ROOT/"outputs/technical_audit/x41_scope_formal.csv")
                 if r["stage"] == "3")
    old = next(r for r in _csv(ROOT/"outputs/thesis_drc_evaluation/03_per_replicate_indicators.csv")
               if (r["scenario"],r["policy"]) ==
               (scope["scenario"],scope["policy"]))
    new = _corrected_copy(old, scope)
    result = validate_replayed_rows(3, [old], [new], [scope], expected_changes=1)
    assert len(result) == 1 and result[0]["new_x41"] == pytest.approx(float(scope["new_x41"]))
    with pytest.raises(AssertionError, match="duplicate"):
        validate_replayed_rows(3,[old],[new],[scope,scope])
    with pytest.raises(AssertionError, match="unexpected X41 change"):
        validate_replayed_rows(3,[old],[new],[])
    with pytest.raises(AssertionError, match="X32"):
        validate_replayed_rows(3,[old],[dict(new,X32=float(new["X32"])+.01)],
                               [scope])


def test_stage4_scope_rejects_wrong_experiment_identity():
    scope = next(r for r in _csv(ROOT/"outputs/technical_audit/x41_scope_formal.csv")
                 if r["stage"] == "4")
    files = ("02_independent_topology_runs_100n.csv",
             "03_independent_topology_runs_500n.csv", "04_difficulty_grid_runs.csv")
    old = next(r for filename in files
               for r in _csv(ROOT/"outputs/thesis_stage4_expansion"/filename)
               if (scope_name(r),r["policy"]) ==
               (scope["scenario"],scope["policy"]))
    new = _corrected_copy(old, scope)
    assert len(validate_replayed_rows(4,[old],[new],[scope],expected_changes=1)) == 1
    with pytest.raises(AssertionError, match="scope condition"):
        validate_replayed_rows(4,[old],[new],[dict(scope,condition="wrong")])


def test_complete_pair_scan_detects_strict_reversal_and_uncertain_advantage():
    base = dict(cohort="scale_500",network_n=500,condition="S1_area_r40",
                variant="V12",edge_quota=5,reserve_cut=0.0,intensity=40)
    old_conditions = [dict(base,policy="FirstFitReconfiguration",wp_mean=.50),
                      dict(base,policy="PrioritySwapReconfiguration",wp_mean=.49)]
    new_conditions = [dict(base,policy="FirstFitReconfiguration",wp_mean=.48),
                      dict(base,policy="PrioritySwapReconfiguration",wp_mean=.49)]
    old_runs = [dict(base,policy=name,topology_seed=seed,wp=value)
                for seed in (1,2) for name,value in
                (("FirstFitReconfiguration",.50),
                 ("PrioritySwapReconfiguration",.49))]
    new_runs = [dict(base,policy=name,topology_seed=seed,wp=value)
                for seed in (1,2) for name,value in
                (("FirstFitReconfiguration",.48),
                 ("PrioritySwapReconfiguration",.49))]
    result = scan_rankings(4,old_conditions,new_conditions,old_runs,new_runs)
    assert len(result)==1
    assert result[0]["x41_only_reversal"] is True
    assert result[0]["corrected_difference"] == pytest.approx(-.01)
    assert rank_change(.5,.49,.48,.49)
    assert not rank_change(.5,.5,.48,.49)

