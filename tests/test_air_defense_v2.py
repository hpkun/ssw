"""固定 32 节点 SDIT 环境与 V1.1 评价流程回归。"""

import csv
import json
from collections import Counter

import pytest

from ssw.air_defense import (TaskPath, enumerate_task_paths, load_environment,
                             network_effectiveness, path_delay_s, path_edges,
                             validate_configuration)
from ssw.air_indicators import (AHP_MATRICES, DIMENSIONS, RawEvaluation, ahp_weights,
                                combine_weights, comprehensive, entropy_weights,
                                evaluate_trace, normalize)
from ssw.air_runner import run_batch
from ssw.air_runner import SCENARIOS, sample_faults
from ssw.air_simulation import Fault, apply_faults, execute_plan, proposed_state
from ssw.air_strategies import NAMES, plan
from ssw.air_verification import verify_batch


def test_fixed_environment_and_four_relations_are_exact():
    env = load_environment()
    assert Counter(node.kind for node in env.nodes) == Counter(S=7, D=5, I=8, T=12)
    assert len(env.tasks) == 12
    assert {edge.relation for edge in env.edges} == {"TS", "SD", "DI", "IT"}
    assert validate_configuration(env, env.initial_state).valid
    assert all(path_delay_s(env, env.initial_state.assignment_map()[task.task_id])
               <= task.deadline_s for task in env.tasks)
    assert [len(enumerate_task_paths(env, task.task_id)) for task in env.tasks] == [
        11, 29, 27, 27, 27, 27, 37, 31, 36, 27, 41, 46]


@pytest.mark.parametrize("task_id", [f"T{i:02d}" for i in range(1, 13)])
def test_each_initial_assignment_is_enumerated_and_deadline_feasible(task_id):
    env = load_environment()
    initial = env.initial_state.assignment_map()[task_id]
    assert initial in enumerate_task_paths(env, task_id)
    assert path_delay_s(env, initial) <= env.task_map()[task_id].deadline_s


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_each_fault_class_is_repeatable_and_reduces_effectiveness(scenario):
    env = load_environment()
    first = sample_faults(env, scenario, 1001)
    assert first == sample_faults(env, scenario, 1001)
    damaged = apply_faults(env, env.initial_state, first)
    assert network_effectiveness(env, damaged) < network_effectiveness(env, env.initial_state)


@pytest.mark.parametrize("strategy", NAMES)
def test_strategy_plan_is_deterministic_and_jointly_legal(strategy):
    env = load_environment()
    faults = (Fault("D04", 1),)
    damaged = apply_faults(env, env.initial_state, faults)
    first = plan(env, damaged, strategy, seed=42, budget=20)
    second = plan(env, damaged, strategy, seed=42, budget=20)
    assert first == second
    assert validate_configuration(env, proposed_state(env, damaged, first)).valid


def test_joint_capacity_is_checked_and_faults_are_strict():
    env = load_environment()
    state = env.initial_state
    assignments = state.assignment_map()
    for tid in ("T01", "T02", "T03", "T04"):
        old = assignments[tid]
        assignments[tid] = TaskPath(tid, old.sensor, "D04", old.interceptor)
    from dataclasses import replace
    assert any("capacity" in reason for reason in validate_configuration(
        env, replace(state, assignments=tuple(sorted(assignments.items())))).reasons)
    with pytest.raises(ValueError, match="duplicate fault"):
        apply_faults(env, state, (Fault("D04", 1), Fault("D04", 1)))
    with pytest.raises(ValueError, match="not currently active"):
        apply_faults(env, state, (Fault("SD:S01:D05", 1),))


def test_all_strategies_use_same_legal_configuration_rule():
    env = load_environment()
    faults = (Fault("D04", 1),)
    damaged = apply_faults(env, env.initial_state, faults)
    for name in NAMES:
        chosen = plan(env, damaged, name, seed=42, budget=20)
        first = execute_plan(env, faults, chosen)
        second = execute_plan(env, faults, plan(env, damaged, name, seed=42, budget=20))
        assert first.final == second.final
        assert first.plan_valid


def test_indicator_boundaries_and_ahp_consistency():
    env = load_environment()
    no = execute_plan(env, (Fault("D04", 1),), {})
    raw = evaluate_trace(env, no, attempted=False, plan_seconds=None)
    assert len(raw.metrics) == sum(map(len, DIMENSIONS.values())) == 17
    assert raw.metrics["Tresp"] is None and raw.metrics["TCR"] == 0
    normalized = normalize(raw.metrics, baseline=True)
    objective = entropy_weights((dict(strategy="M0", **normalized),))
    combined = combine_weights(objective)
    result = comprehensive(raw, normalized, combined, baseline=True)
    assert result["Q"] is None and result["Q_star"] == 0
    for matrix in AHP_MATRICES.values():
        weights, cr = ahp_weights(matrix)
        assert sum(weights) == pytest.approx(1)
        assert cr < .1


def test_recovery_effect_is_delayed_until_task_switch():
    env = load_environment()
    faults = (Fault("D04", 1),)
    damaged = apply_faults(env, env.initial_state, faults)
    candidate = next(path for path in enumerate_task_paths(env, "T02", damaged)
                     if path.decision != "D04" and validate_configuration(
                         env, proposed_state(env, damaged, {"T02": path})).valid)
    trace = execute_plan(env, faults, {"T02": candidate}, horizon_s=30)
    initial_damage = trace.snapshots[0].P
    switch = next(index for index, op in enumerate(trace.operations)
                  if op.kind == "TASK_SWITCH" and op.task_id == "T02")
    assert all(snapshot.P == pytest.approx(initial_damage)
               for snapshot in trace.snapshots[1:switch + 1])
    assert trace.snapshots[switch + 1].P > initial_damage
    assert all(op.kind != "DI_LINK_ENABLE" for op in trace.operations)


def test_active_healthy_unbind_has_cost_and_broken_resource_does_not():
    env = load_environment()
    faults = (Fault("D04", 1),)
    damaged = apply_faults(env, env.initial_state, faults)
    candidate = next(path for path in enumerate_task_paths(env, "T02", damaged)
                     if path.sensor != "S04" and path.decision != "D04" and
                     validate_configuration(env, proposed_state(
                         env, damaged, {"T02": path})).valid)
    trace = execute_plan(env, faults, {"T02": candidate}, horizon_s=30)
    unbinds = {op.object_id: op.cost for op in trace.operations
               if op.kind == "TASK_UNBIND"}
    assert unbinds["S04"] == env.operation_costs[1]
    assert unbinds["D04"] == 0.0


def test_short_horizon_retains_window_limited_status():
    env = load_environment()
    faults = (Fault("D04", 1),)
    damaged = apply_faults(env, env.initial_state, faults)
    candidate = next(path for path in enumerate_task_paths(env, "T02", damaged)
                     if validate_configuration(env, proposed_state(
                         env, damaged, {"T02": path})).valid)
    trace = execute_plan(env, faults, {"T02": candidate}, horizon_s=2)
    result = evaluate_trace(env, trace, attempted=True, plan_seconds=.01)
    assert not trace.completed
    assert result.status == "WINDOW_LIMITED"
    assert result.metrics["Texec"] is None


def test_batch_is_independently_replayed_and_tampering_is_rejected(tmp_path):
    output = tmp_path / "batch"
    counts = run_batch(output, seeds=(1001,), budget=10)
    assert counts["evaluation_result"] == 25
    checked = verify_batch(output)
    assert checked == {"samples": 25, "events": counts["event_log"],
                       "replayed": 25, "target_rows": 300}
    path = output / "indicator_raw.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    rows[1]["NER"] = "0.123456"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify_batch(output)


def test_v11_hand_example_normalization_and_ahp_score():
    raw = dict(RSC=1.0, NAR=11/6, LCR=1.0, ALN=1.5,
               Tresp=2.0, Tplan=.8, Texec=5.0,
               Vrec=.6205/7, Svalid=1.0, TCR=1.0,
               ATR=(1 + .512/.576)/2, NER=.6205/.6525, FTR=.5,
               CAI=2.0, CBI=3.0, CLI=1.0, RLB=.6852)
    normalized = normalize(raw)
    assert normalized["NAR"] == pytest.approx(11/17)
    assert normalized["Tresp"] == pytest.approx(5/7)
    assert normalized["Vrec"] == pytest.approx((.6205/7)/(.6205/7+.05))
    weights = {dimension: ahp_weights(AHP_MATRICES[dimension])[0]
               for dimension in DIMENSIONS}
    example = RawEvaluation("VALID", raw, .6525, 0, .6205,
                            ("T1", "T2"), ("T1", "T2"), ("T1",), True)
    score = comprehensive(example, normalized, weights)
    assert score["Q_star"] == pytest.approx(.7794, abs=.002)


def test_structural_failure_is_zero_only_in_normalized_scores():
    env = load_environment()
    trace = execute_plan(env, (Fault("D04", 1),), {}, horizon_s=1)
    raw = evaluate_trace(env, trace, attempted=True, plan_seconds=.01)
    assert raw.metrics["Tresp"] is None and raw.metrics["Texec"] is None
    scores = normalize(raw.metrics, structural_missing=frozenset({"Tresp", "Texec"}))
    assert scores["Tresp"] == scores["Texec"] == 0
    assert scores["Tplan"] > 0
    with pytest.raises(ValueError, match="Tresp"):
        normalize(raw.metrics)


def test_entropy_uses_complete_common_rows_excludes_m0_and_reports_missing():
    names = tuple(name for group in DIMENSIONS.values() for name in group)
    first = dict.fromkeys(names, .5)
    second = dict.fromkeys(names, .5)
    first["Tresp"], second["Tresp"] = 0.0, 1.0
    rows = (dict(sample_id="a", strategy="RA", **first),
            dict(sample_id="b", strategy="Greedy", **second))
    expected = entropy_weights(rows)
    assert entropy_weights((*rows, {"sample_id": "m", "strategy": "M0"})) == expected
    assert expected["efficiency"][0] == pytest.approx(1.0)
    assert entropy_weights((rows[0], rows[0]))["efficiency"] == ahp_weights(
        AHP_MATRICES["efficiency"])[0]
    all_zero = dict.fromkeys(names, 0.0)
    assert entropy_weights((all_zero, all_zero))["efficiency"] == ahp_weights(
        AHP_MATRICES["efficiency"])[0]
    broken = dict(rows[1])
    del broken["Vrec"]
    with pytest.raises(ValueError, match="b.*Vrec"):
        entropy_weights((rows[0], broken))


def test_comprehensive_rejects_missing_normalized_indicator_without_reweighting():
    env = load_environment()
    trace = execute_plan(env, (Fault("D04", 1),), {})
    raw = evaluate_trace(env, trace, attempted=True, plan_seconds=.01)
    scores = normalize(raw.metrics, structural_missing=frozenset({"Tresp", "Texec"}))
    del scores["Tresp"]
    with pytest.raises(ValueError, match="incomplete normalized"):
        comprehensive(raw, scores, {d: ahp_weights(AHP_MATRICES[d])[0]
                                    for d in DIMENSIONS})


def test_compound_fault_is_independent_and_target_fault_is_forbidden():
    env = load_environment()
    fault_node, fault_edge = sample_faults(env, "COMPOUND", 1001)
    edge = env.edge_map()[fault_edge.object_id]
    assert fault_node.object_id not in (edge.source, edge.target)
    assert edge.edge_id in env.initial_state.active_edges
    assert any(edge.edge_id in path_edges(path, env.task_map()[tid])
               for tid, path in env.initial_state.assignments)
    assert apply_faults(env, env.initial_state, (fault_node, fault_edge))
    with pytest.raises(ValueError, match="target node"):
        apply_faults(env, env.initial_state, (Fault("T01", 1),))
    with pytest.raises(ValueError, match="independent"):
        apply_faults(env, env.initial_state,
                     (Fault(edge.target, 1), Fault(edge.edge_id, 1)))


@pytest.mark.parametrize("table,field,replacement", [
    ("event_log", "cost", "999"),
    ("event_log", "time_s", "999"),
    ("task_state", "final_path_json", ""),
])
def test_verification_report_detects_event_and_path_tampering(tmp_path, table, field, replacement):
    output = tmp_path / "batch"
    run_batch(output, seeds=(1001,), budget=10)
    assert verify_batch(output)["samples"] == 25
    assert json.loads((output / "verification_report.json").read_text())["passed"]
    filename = output / f"{table}.csv"
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    row = next(row for row in rows if row["sample_id"] == "1001:S_FAILURE:RA"
               and (table != "event_log" or row["kind"] == "SD_LINK_ENABLE"))
    row[field] = replacement
    with filename.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify_batch(output)
    report = json.loads((output / "verification_report.json").read_text())
    assert not report["passed"] and report["errors"]
    assert report["errors"][0]["sample_id"] == "1001:S_FAILURE:RA"
