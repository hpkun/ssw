import csv
import json

import pytest

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.experiments.capability_evaluation.algorithms import search
from ssw.experiments.capability_evaluation.problem import CapabilityEvaluationProblem
from ssw.experiments.common.candidate_catalog import build_catalog
from ssw.experiments.common.case_study import (GROUPS, CaseStudyNetwork, case_parameters,
                                        generate_case)
from ssw.experiments.capability_evaluation.recovery_evaluator import execute_recovery
from ssw.experiments.capability_evaluation.plotting import _figure_scale_capacity, _sample_step
from ssw.experiments.capability_evaluation.runner import (_fields, _run_one, _scenario_record, _snapshot,
                                    _write_csv, OUTPUT_FIELDS, run_experiments)
from ssw.experiments.capability_evaluation.scenarios import CaseScenario, make_scenario, used_objects
from ssw.experiments.capability_evaluation.verification import verify_exports
from ssw.models import GeneratedNetwork
from ssw.validation import validate_configuration

from test_chapter2_dynamic_costs import _repair_case


def test_case_136_has_prescribed_counts_and_repeatable_initial_state():
    first = generate_case(1001)
    second = generate_case(1001)
    assert first.bundle == second.bundle
    assert first.bundle.parameters.counts == (54, 26, 36, 20)
    assert len(first.bundle.network.nodes) == 136
    group_map = dict(first.groups)
    specs = {spec.name: spec for spec in GROUPS}
    assert len(group_map) == 136
    for node in first.bundle.network.nodes:
        spec = specs[group_map[node.node_id]]
        assert spec.x_bounds[0] <= node.position[0] <= spec.x_bounds[1]
        assert spec.y_bounds[0] <= node.position[1] <= spec.y_bounds[1]
        if node.node_type != "T":
            assert spec.capability[0] <= node.capability <= spec.capability[1]
            assert node.capacity == spec.capacity
    assert validate_configuration(first.bundle.network, first.bundle.initial_state,
                                  require_complete=True).all_targets_operational


def test_case_scale_parameters_preserve_role_proportions_and_spatial_scaling():
    assert case_parameters(68).counts == (27, 13, 18, 10)
    assert case_parameters(204).counts == (81, 39, 54, 30)
    assert case_parameters(68).relation("SD").max_distance < 70
    assert case_parameters(204).relation("SD").max_distance > 70


def test_case_generation_stops_on_unproven_budget_exhaustion(monkeypatch):
    import ssw.experiments.common.case_study as case_study

    monkeypatch.setattr(case_study, "_initial_assignment_case",
                        lambda *_: case_study.InitialAssignmentResult(
                            "SEARCH_BUDGET_EXHAUSTED", None,
                            "CL1 assignment search budget 1 exhausted", 1))
    with pytest.raises(RuntimeError, match="seed=1001, attempt=0:.*budget"):
        case_study.generate_case(1001)


def test_fault_sampling_uses_only_initially_employed_objects():
    case = generate_case(1001)
    network, state = case.bundle.network, case.bundle.initial_state
    groups, edges = used_objects(network, state)
    used_resources = set().union(*map(set, groups.values()))
    for name in ("A10", "A20", "A30", "B", "C05", "C10", "C15", "D"):
        scenario = make_scenario(network, state, name, seed=42)
        assert all(fault.time == 1 for fault in scenario.faults)
        assert len({fault.object_id for fault in scenario.faults}) == len(scenario.faults)
        assert all(fault.object_id in (used_resources if fault.fault_type == "NODE_FAILURE"
                                        else edges) for fault in scenario.faults)
        assert scenario.p0 > scenario.pd


def test_four_algorithms_share_legality_budget_and_common_executor():
    network, state, old, new, link, params = _repair_case()
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            evaluate_network(network, state).network_effectiveness,
                            evaluate_network(network, damaged).network_effectiveness, 7)
    catalog = build_catalog(network, seed=7)
    problem = CapabilityEvaluationProblem(network, damaged, scenario.affected, catalog)
    for algorithm in ("RA", "Greedy", "GA", "ACO"):
        found = search(problem, algorithm, seed=7, budget=30)
        replay = search(problem, algorithm, seed=7, budget=30)
        assert found.plan == replay.plan
        assert found.convergence == replay.convergence
        assert found.evaluations <= 30
        assert problem.check(found.plan)
        run = execute_recovery(bundle, scenario, found.plan, horizon=30)
        assert run.status == "VALID"
        assert run.any_recovery
        assert run.evaluation is not None
        assert not run.nonmonotone_event_ids
        assert run.evaluation.metrics.Cr >= 0
        operation_states = [snapshot.state for snapshot in run.trace.snapshots
                            if snapshot.cause == "OPERATION"]
        assert operation_states
        values = [evaluate_network(network, point).network_effectiveness
                  for point in operation_states]
        first_recovery = next(index for index, value in enumerate(values)
                              if value > scenario.pd)
        assert all(value == scenario.pd for value in values[:first_recovery])
        assert run.trace.operations[first_recovery].operation_type == "TASK_BIND"
    no = execute_recovery(bundle, scenario, {}, horizon=30)
    assert no.status == "NO_RECOVERY"
    assert not no.any_recovery
    summary, events, timeline, convergence = [], [], [], []
    _run_one(bundle, scenario, catalog, phase="test", algorithm="M0",
             repeat=0, budget=30, horizon=30, summary=summary, events=events,
             timeline=timeline, convergence=convergence,
             snapshots={"runs": {}})
    assert summary[0]["Tr"] is None
    assert summary[0]["Teq"] is None
    assert summary[0]["status"] == "NO_RECOVERY"


def test_sampled_catalog_reports_full_counts_and_reproducible_search():
    network, state, old, new, link, params = _repair_case()
    full = build_catalog(network, seed=11)
    sampled = build_catalog(network, seed=11, per_type_limit=1)
    assert sampled.counts == full.counts
    assert all(len(sampled.loops[tid]) <= len(full.loops[tid])
               for tid in sampled.loops)
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    problem = CapabilityEvaluationProblem(network, damaged, ("T",), full)
    first = search(problem, "RA", seed=11, budget=20)
    second = search(problem, "RA", seed=11, budget=20)
    assert first.plan == second.plan
    assert first.convergence == second.convergence
    assert first.evaluations == second.evaluations == 20


def test_disturbance_export_has_all_eight_conditions_and_replay_metadata(tmp_path):
    counts = run_experiments(tmp_path, seeds=(1001,), phases=("2",), budget=5)
    assert counts["scenario_summary"] == 8
    with (tmp_path / "scenario_summary.csv").open(encoding="utf-8-sig") as stream:
        scenarios = list(csv.DictReader(stream))
    with (tmp_path / "algorithm_summary.csv").open(encoding="utf-8-sig") as stream:
        assert "status" in next(csv.reader(stream))
    assert {row["scenario"] for row in scenarios} == {
        "A10", "A20", "A30", "B", "C05", "C10", "C15", "D"}
    assert all(float(row["P0"]) > float(row["Pd"]) for row in scenarios)
    snapshots = json.loads((tmp_path / "network_snapshots.json").read_text(
        encoding="utf-8"))
    metadata = json.loads((tmp_path / "parameters.json").read_text(encoding="utf-8"))
    assert metadata["dataset_status"] == "EXPLORATORY"
    assert snapshots["networks"]["1001"]["attempt"] == 6
    assert len(snapshots["networks"]["1001"]["X0"]) == 20


def test_independent_export_verifier_recomputes_integral_and_rejects_bad_cost(tmp_path):
    network, state, old, _, _, params = _repair_case()
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            evaluate_network(network, state).network_effectiveness,
                            evaluate_network(network, damaged).network_effectiveness, 7)
    catalog = build_catalog(network, seed=7)
    summary, events, timeline, convergence = [], [], [], []
    snapshots = {"networks": {"test:7": _snapshot(CaseStudyNetwork(bundle, ()))},
                 "runs": {}}
    for algorithm in ("M0", "Greedy"):
        _run_one(bundle, scenario, catalog, phase="test", algorithm=algorithm,
                 repeat=0, budget=30, horizon=30, summary=summary,
                 events=events, timeline=timeline, convergence=convergence,
                 snapshots=snapshots)
    tables = {"algorithm_summary": summary, "event_log": events,
              "recovery_timeline": timeline,
              "scenario_summary": [_scenario_record("test", 7, scenario)],
              "candidate_loop_stats": []}
    for name, records in tables.items():
        _write_csv(tmp_path / f"{name}.csv", records,
                   _fields(records, OUTPUT_FIELDS.get(name, ())))
    (tmp_path / "parameters.json").write_text(json.dumps({
        "network_seeds": [7], "budget": 30, "horizon": 30,
        "candidate_pool_is_sampled": False}), encoding="utf-8")
    (tmp_path / "network_snapshots.json").write_text(
        json.dumps(snapshots), encoding="utf-8")
    checked = verify_exports(tmp_path)
    assert checked["runs"] == checked["replayed_runs"] == 2
    snapshot_path = tmp_path / "network_snapshots.json"
    corrupted = json.loads(json.dumps(snapshots))
    corrupted["runs"][summary[0]["run_id"]]["event_snapshots"][0][
        "state_sha256"] = "0" * 64
    snapshot_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(AssertionError):
        verify_exports(tmp_path)
    snapshot_path.write_text(json.dumps(snapshots), encoding="utf-8")
    with (tmp_path / "event_log.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields, altered = reader.fieldnames, list(reader)
    altered[0]["cost"] = "123456"
    with (tmp_path / "event_log.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(altered)
    with pytest.raises(AssertionError):
        verify_exports(tmp_path)


def test_capacity_figure_marks_absent_eligible_pairs(tmp_path):
    rows = [dict(phase=f"capacity_{label}", algorithm="RA", seed="7",
                 status="OUT_OF_BASELINE", Er="", Cr="4", Q="")
            for label in ("base", "higher")]
    manifest = []
    _figure_scale_capacity(rows, tmp_path, manifest)
    assert [entry["figure"] for entry in manifest] == ["fig14_capacity_sensitivity"]
    svg = (tmp_path / "fig14_capacity_sensitivity.svg").read_text(encoding="utf-8")
    assert svg.count("No eligible paired samples") == 2


def test_recovery_plot_uses_last_simultaneous_fault_snapshot():
    points = [(1.0, .90), (1.0, .72), (1.0, .50), (3.0, .68)]
    assert _sample_step(points, [0.0, 1.0, 2.0]) == [.50, .50, .68]
