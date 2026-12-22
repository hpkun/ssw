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
from ssw.experiments.common.environment import TargetGroupProfile, loop_path_delay
from ssw.experiments.capability_evaluation.recovery_evaluator import execute_recovery
from ssw.experiments.capability_evaluation.plotting import (_figure_condition_comparisons,
                                                             _figure_scale_capacity,
                                                             _sample_step, plot_all)
from ssw.experiments.capability_evaluation.runner import (_fields, _run_one, _scenario_record, _snapshot,
                                    _write_csv, OUTPUT_FIELDS, run_experiments)
from ssw.experiments.capability_evaluation.scenarios import CaseScenario, make_scenario, used_objects
from ssw.experiments.capability_evaluation.verification import verify_exports
from ssw.experiments.capability_evaluation.storage import (read_snapshot_archive,
                                                             write_snapshot_archive)
from ssw.models import CombatLoop, GeneratedNetwork
from ssw.validation import validate_configuration

from test_chapter2_dynamic_costs import _repair_case


def test_target_delay_requires_operational_final_loop():
    network, state, old, _, _, params = _repair_case()
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    before = evaluate_network(network, state)
    after = evaluate_network(network, damaged)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            before.network_effectiveness,
                            after.network_effectiveness, 7)
    case = CaseStudyNetwork(bundle, (), target_profiles={
        "T": TargetGroupProfile("high_value_target", 1.0, 1.0, 500.0)})
    targets, snapshots = [], {"networks": {}, "runs": {}}
    for algorithm in ("M0", "Greedy"):
        _run_one(bundle, scenario, build_catalog(network, seed=7),
                 phase="test", algorithm=algorithm, repeat=0, budget=30,
                 horizon=30, summary=[], events=[], timeline=[], convergence=[],
                 snapshots=snapshots, target_effectiveness=targets, case=case)
    invalid, restored = targets
    assert invalid["path_operational"] is False
    assert invalid["path_delay"] is None
    assert invalid["deadline_met"] is None
    assert snapshots["runs"][invalid["run_id"]]["final_X"]["T"] == old.loop_id
    assert restored["path_operational"] is True
    chosen = CombatLoop(**snapshots["runs"][restored["run_id"]]["plan"]["T"])
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    assert restored["path_delay"] == pytest.approx(loop_path_delay(chosen, edges))
    assert restored["deadline_met"] is True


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


def test_case_generation_retries_unproven_budget_exhaustion(monkeypatch):
    import ssw.experiments.common.case_study as case_study
    from dataclasses import replace

    calls = []
    original = case_study._initial_assignment_case
    def first_unknown(network, params, rng):
        calls.append(1)
        if len(calls) == 1:
            return case_study.InitialAssignmentResult(
                "SEARCH_BUDGET_EXHAUSTED", None, "search budget exhausted", 1)
        return original(network, params, rng)
    monkeypatch.setattr(case_study, "_initial_assignment_case", first_unknown)
    case = case_study.generate_case(1001)
    assert case.bundle.seed == 1001
    assert case.bundle.attempt >= 1
    assert case.generation_failures[0][0] == 0
    assert case.generation_failures[0][1].startswith("SEARCH_BUDGET_EXHAUSTED")

    calls.clear()
    monkeypatch.setattr(case_study, "_initial_assignment_case",
                        lambda *_: (calls.append(1) or
                                    case_study.InitialAssignmentResult(
                                        "SEARCH_BUDGET_EXHAUSTED", None,
                                        "search budget exhausted", 1)))
    params = replace(case_study.case_parameters(68), max_attempts=3)
    with pytest.raises(RuntimeError, match="GENERATION_FAILED.*3 attempts"):
        case_study.generate_case(1001, 68, params)
    assert len(calls) == 3


def test_catalog_preserves_every_candidate_when_count_does_not_exceed_limit():
    network, *_ = _repair_case()
    full = build_catalog(network, seed=7)
    maximum = max(full.counts.values())
    for limit in (maximum, maximum + 1):
        sampled = build_catalog(network, seed=7, per_type_limit=limit)
        assert not sampled.sampled
        assert sampled.counts == full.counts
        assert sampled.loops == full.loops
    if maximum > 1:
        sampled = build_catalog(network, seed=7, per_type_limit=1)
        assert sampled.sampled
        assert all(sum(loop.loop_type == kind for loop in sampled.loops[tid]) <= 1
                   for tid, kind in sampled.counts)


def test_seed_checkpoints_resume_without_repeating_completed_seeds(tmp_path, monkeypatch):
    import ssw.experiments.capability_evaluation.runner as runner

    output = tmp_path / "interrupted"
    original = runner.generate_case
    generated = []
    fail_once = {1003}

    def controlled(seed, **kwargs):
        generated.append(seed)
        if seed in fail_once:
            fail_once.remove(seed)
            raise RuntimeError("simulated interruption")
        return original(seed, **kwargs)

    monkeypatch.setattr(runner, "generate_case", controlled)
    args = dict(seeds=(1001, 1002, 1003), phases=("2",), budget=5)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.run_experiments(output, **args)
    manifest = json.loads((output / "checkpoints" / "manifest.json").read_text())
    assert set(manifest["completed"]) == {"1001", "1002"}
    generated.clear()
    runner.run_experiments(output, resume=True, **args)
    assert generated == [1003]
    reference = tmp_path / "reference"
    monkeypatch.setattr(runner, "generate_case", original)
    runner.run_experiments(reference, **args)
    for name in ("network_summary.csv", "scenario_summary.csv"):
        assert (output / name).read_bytes() == (reference / name).read_bytes()


def test_damaged_seed_checkpoint_is_rejected(tmp_path):
    output = tmp_path / "corrupt"
    args = dict(seeds=(1001,), phases=("2",), budget=5)
    run_experiments(output, **args)
    manifest = json.loads((output / "checkpoints" / "manifest.json").read_text())
    part = output / "checkpoints" / manifest["completed"]["1001"][0]["file"]
    part.write_bytes(part.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="damaged checkpoint"):
        run_experiments(output, resume=True, **args)


def test_new_run_refuses_existing_output(tmp_path):
    (tmp_path / "historical.csv").write_text("preserve", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        run_experiments(tmp_path, seeds=(1001,), phases=("2",), budget=5)
    assert (tmp_path / "historical.csv").read_text(encoding="utf-8") == "preserve"


def test_formal_flag_requires_admission_evidence(tmp_path):
    with pytest.raises(ValueError, match="missing formal admission evidence"):
        run_experiments(tmp_path, seeds=range(1001, 1031),
                        phases=("1", "2", "3", "4", "5"), budget=5000,
                        per_type_limit=1024, horizon=160,
                        formal_approved=True)


def test_formal_admission_rejects_stale_source_hash(tmp_path):
    import hashlib
    from ssw.experiments.capability_evaluation.storage import source_hashes
    hashes = source_hashes()
    root = tmp_path / "evidence"
    pre = root / "revision_v4_generator_preflight"
    sens = root / "revision_v4_candidate_sensitivity"
    pilot = root / "revision_v4_h160_a30_pilot"
    for directory in (pre, sens, pilot):
        directory.mkdir(parents=True)
    pre.joinpath("preflight.json").write_text(json.dumps(dict(
        status="PASS", seeds=list(range(1001, 1031)),
        results=[dict(seed=seed, status="SUCCESS") for seed in range(1001, 1031)],
        initial_search_budget=100_000, max_attempts=200,
        source_sha256={})), encoding="utf-8")
    csv_bytes = b"dummy\n"
    sens.joinpath("candidate_sensitivity.csv").write_bytes(csv_bytes)
    sens.joinpath("candidate_sensitivity.json").write_text(json.dumps(dict(
        status="PASS", seeds=list(range(1001, 1006)),
        limits=[128, 256, 512, 1024], scenarios=["B", "D"], rows=160,
        budget=5000, source_sha256=hashes,
        csv_sha256=hashlib.sha256(csv_bytes).hexdigest())), encoding="utf-8")
    pilot.joinpath("pilot.json").write_text(json.dumps(dict(
        status="PASS", seeds=list(range(1001, 1006)), scenarios=["A30"],
        budget=5000, candidate_per_type_limit=1024, trial_horizon=160.0,
        n_runs=50, runs=[dict(full_plan_completed=True,
                             trial_plan_completed=True, complete_time=1.0)] * 50,
        n_trial_truncated=0, n_full_truncated=0, source_sha256=hashes)),
        encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or stale"):
        run_experiments(tmp_path / "formal", seeds=range(1001, 1031),
                        phases=("1", "2", "3", "4", "5"), budget=5000,
                        per_type_limit=1024, horizon=160, formal_approved=True,
                        admission_dir=root)


def test_large_network_snapshot_archive_is_sharded_and_verified(tmp_path):
    payload = {"networks": {"1": {"padding": "x" * (4 * 1024 * 1024)}},
               "runs": {}}
    write_snapshot_archive(tmp_path, payload)
    assert not (tmp_path / "network_snapshots.json").exists()
    parts = json.loads((tmp_path / "network_snapshots.parts.json").read_text())
    assert len(parts) >= 2
    assert all(part["size"] <= 10 * 1024 * 1024 for part in parts)
    assert read_snapshot_archive(tmp_path) == payload
    first = tmp_path / parts[0]["file"]
    first.write_bytes(first.read_bytes() + b"damage")
    with pytest.raises(ValueError, match="damaged network snapshot part"):
        read_snapshot_archive(tmp_path)


def test_plot_snapshot_selector_requires_primary_numeric_seed(tmp_path):
    (tmp_path / "network_snapshots.json").write_text(json.dumps({
        "networks": {"capacity_higher:1001": {}}, "runs": {}}), encoding="utf-8")
    (tmp_path / "parameters.json").write_text(json.dumps({"horizon": 30}),
                                               encoding="utf-8")
    with pytest.raises(ValueError, match="no primary network seed"):
        plot_all(tmp_path)


def test_recovery_evaluator_does_not_hide_unrelated_value_error(monkeypatch):
    import ssw.experiments.capability_evaluation.recovery_evaluator as recovery
    network, state, old, _, _, params = _repair_case()
    from ssw.models import GeneratedNetwork
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            evaluate_network(network, state).network_effectiveness,
                            evaluate_network(network, damaged).network_effectiveness, 7)
    def unrelated(*_args, **_kwargs):
        raise ValueError("independent configuration error")
    monkeypatch.setattr(recovery, "evaluate_reconstruction", unrelated)
    with pytest.raises(ValueError, match="independent configuration error"):
        recovery.execute_recovery(bundle, scenario, {}, horizon=30)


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
    assert snapshots["networks"]["1001"]["environment_profile"]["profile_version"] == "v2"
    assert len(snapshots["networks"]["1001"]["target_profiles"]) == 20
    with (tmp_path / "network_summary.csv").open(encoding="utf-8-sig") as stream:
        network_row = next(csv.DictReader(stream))
    assert len(json.loads(network_row["group_statistics"])) == 12
    with (tmp_path / "scenario_summary.csv").open(encoding="utf-8-sig") as stream:
        assert all(row["scenario_version"] == "v1" for row in csv.DictReader(stream))


def test_independent_export_verifier_recomputes_integral_and_rejects_bad_cost(tmp_path):
    network, state, old, _, _, params = _repair_case()
    bundle = GeneratedNetwork(network, state, 7, 0, params)
    fault = FaultEvent("F", "NODE_FAILURE", old.resources[0], 1)
    damaged = apply_fault(network, state, fault)
    scenario = CaseScenario("B", (fault,), damaged, ("T",),
                            evaluate_network(network, state).network_effectiveness,
                            evaluate_network(network, damaged).network_effectiveness, 7)
    catalog = build_catalog(network, seed=7)
    summary, events, timeline, convergence, targets = [], [], [], [], []
    snapshots = {"networks": {"test:7": _snapshot(CaseStudyNetwork(bundle, ()))},
                 "runs": {}}
    for algorithm in ("M0", "Greedy"):
        _run_one(bundle, scenario, catalog, phase="test", algorithm=algorithm,
                 repeat=0, budget=30, horizon=30, summary=summary,
                 events=events, timeline=timeline, convergence=convergence,
                 snapshots=snapshots, target_effectiveness=targets)
    tables = {"algorithm_summary": summary, "event_log": events,
              "recovery_timeline": timeline,
              "scenario_summary": [_scenario_record("test", 7, scenario)],
              "candidate_loop_stats": [], "target_effectiveness": targets}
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
    assert len(targets) == 2
    assert targets[0]["E0"] > targets[0]["Ed"]
    original_er = summary[1]["Er"]
    summary[1]["Er"] = original_er + .01
    _write_csv(tmp_path / "algorithm_summary.csv", summary,
               _fields(summary, OUTPUT_FIELDS["algorithm_summary"]))
    with pytest.raises(AssertionError):
        verify_exports(tmp_path)
    summary[1]["Er"] = original_er
    _write_csv(tmp_path / "algorithm_summary.csv", summary,
               _fields(summary, OUTPUT_FIELDS["algorithm_summary"]))
    targets[0]["Eplan"] += .01
    _write_csv(tmp_path / "target_effectiveness.csv", targets,
               _fields(targets, OUTPUT_FIELDS["target_effectiveness"]))
    with pytest.raises(AssertionError):
        verify_exports(tmp_path)
    targets[0]["Eplan"] -= .01
    _write_csv(tmp_path / "target_effectiveness.csv", targets,
               _fields(targets, OUTPUT_FIELDS["target_effectiveness"]))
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


def test_capacity_comparison_uses_seed_pairs_and_displays_sample_size(tmp_path):
    rows = []
    for seed in (7, 8):
        for phase, shift in (("capacity_base", 0), ("capacity_higher", .1)):
            rows.append(dict(phase=phase, algorithm="RA", seed=str(seed),
                             Q=str(.4 + shift), Er=str(.5 + shift),
                             Cr=str(2 + shift)))
    manifest = []
    _figure_condition_comparisons(rows, tmp_path, manifest)
    assert [item["figure"] for item in manifest] == [
        "fig16_capacity_paired_differences"]
    assert "n=2" in (tmp_path / "fig16_capacity_paired_differences.svg").read_text(
        encoding="utf-8")


def test_recovery_plot_uses_last_simultaneous_fault_snapshot():
    points = [(1.0, .90), (1.0, .72), (1.0, .50), (3.0, .68)]
    assert _sample_step(points, [0.0, 1.0, 2.0]) == [.50, .50, .68]
