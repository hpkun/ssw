import csv
import hashlib
import json
from pathlib import Path

import pytest

from ssw.experiments.reconstruction_algorithm import runner as patch_runner
from ssw.experiments.reconstruction_algorithm.runner import run_patching_experiments
from ssw.experiments.reconstruction_algorithm.verification import verify_patching


def test_implementation_hash_covers_all_ssw_python_sources(monkeypatch):
    root = Path(patch_runner.__file__).resolve().parents[2]
    paths = sorted(root.rglob("*.py"), key=lambda item: item.relative_to(root).as_posix())
    assert root / "models.py" in paths
    assert root / "evaluation.py" in paths
    assert root / "experiments" / "reconstruction_algorithm" / "verification.py" in paths
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    original_hash = patch_runner._implementation_hash()
    assert original_hash == digest.hexdigest()
    original_read_bytes = Path.read_bytes
    core_path = root / "models.py"

    def changed_core_bytes(path):
        data = original_read_bytes(path)
        return data + b"# changed core source" if path == core_path else data

    monkeypatch.setattr(Path, "read_bytes", changed_core_bytes)
    assert patch_runner._implementation_hash() != original_hash


def test_implementation_change_rejects_reuse(tmp_path, monkeypatch):
    settings = dict(experiment="compare", nodes=68, network_seed=1001,
                    scenario_seed=901, runs=1, population=6, generations=1,
                    candidate_limit=16)
    run_patching_experiments(tmp_path, **settings)
    monkeypatch.setattr(patch_runner, "_implementation_hash", lambda: "changed")
    with pytest.raises(ValueError, match="different experiment context"):
        run_patching_experiments(tmp_path, **settings)


def test_verifier_rejects_solution_over_target_deadline(tmp_path):
    run_patching_experiments(tmp_path, experiment="compare", nodes=68,
                             network_seed=1001, scenario_seed=901,
                             runs=1, population=6, generations=1,
                             candidate_limit=16)
    saved = json.loads((tmp_path / "pareto_fronts.json").read_text(encoding="utf-8"))
    assert any(loop is not None for record in saved.values()
               for solution in record["solutions"]
               for loop in solution["plan"].values())
    parameters_path = tmp_path / "parameters.json"
    parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
    parameters["patch_objective_parameters"]["link_fixed_delay"] = 1000.0
    parameters_path.write_text(json.dumps(parameters), encoding="utf-8")
    with pytest.raises(AssertionError, match="target deadline exceeded"):
        verify_patching(tmp_path)


def test_runner_reuses_signed_runs_and_exports_recheckable_metrics(tmp_path):
    settings = dict(nodes=68, network_seed=1001, scenario_seed=901,
                    runs=1, population=6, generations=1, candidate_limit=16)
    first = run_patching_experiments(tmp_path, experiment="compare", **settings)
    assert first["runs"] == 3
    full = run_patching_experiments(tmp_path, experiment="all", **settings)
    assert full["runs"] == 8
    repeat = run_patching_experiments(tmp_path, experiment="all", **settings)
    assert repeat["runs"] == 8
    saved = json.loads((tmp_path / "pareto_fronts.json").read_text(encoding="utf-8"))
    assert len(saved) == len({value["run_id"] for value in saved.values()}) == 8
    assert verify_patching(tmp_path)["runs"] == 8
    parameters = json.loads((tmp_path / "parameters.json").read_text(encoding="utf-8"))
    case = json.loads((tmp_path / "case.json").read_text(encoding="utf-8"))
    assert parameters["environment_profile"] == case["environment_profile"]
    assert parameters["environment_profile"]["profile_version"] == "v2"
    assert len(case["target_profiles"]) == 10
    with (tmp_path / "candidate_stats.csv").open(encoding="utf-8-sig") as stream:
        candidate_rows = list(csv.DictReader(stream))
    assert candidate_rows
    assert all(row["target_class"] and row["deadline"]
               and int(row["deadline_retained"]) + int(row["deadline_exceeded"])
               >= 0 for row in candidate_rows)
    with (tmp_path / "run_summary.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["algorithm"] for row in rows} == {
        "G", "P", "TM", "A2", "A3", "TM_R1", "TM_R3", "TM_R4"}
    assert len({row["algorithm_seed"] for row in rows}) == 1
    trace = json.loads((tmp_path / "execution_traces" / "lowest_cost.json")
                       .read_text(encoding="utf-8"))
    assert "chapter3_metrics" not in trace
    assert "event_cost" in trace and "operation_time" in trace


@pytest.mark.parametrize("runs", (1, 2))
def test_atd_amortizes_one_preparation_across_repeats(tmp_path, monkeypatch, runs):
    actual_search = patch_runner.search_patching
    allocated = []

    def observe_search(*args, **kwargs):
        allocated.append(kwargs["preparation_cpu_seconds"])
        return actual_search(*args, **kwargs)

    monkeypatch.setattr(patch_runner, "search_patching", observe_search)
    run_patching_experiments(tmp_path, experiment="compare", nodes=68,
                             network_seed=1001, scenario_seed=901, runs=runs,
                             population=6, generations=1, candidate_limit=16)
    saved = json.loads((tmp_path / "pareto_fronts.json").read_text(encoding="utf-8"))
    with (tmp_path / "run_summary.csv").open(encoding="utf-8-sig") as stream:
        summaries = {row["run_id"]: row for row in csv.DictReader(stream)}
    assert len(allocated) == len(saved) == 3 * runs
    for index, label in enumerate(("G", "P", "TM")):
        records = sorted((row for row in saved.values()
                          if row["algorithm"] == label),
                         key=lambda row: row["repeat"])
        assert len(records) == runs
        for repeat, record in enumerate(records):
            share = allocated[index * runs + repeat]
            assert share == pytest.approx(record["preparation_cpu_seconds"] / runs)
            assert record["cpu_seconds"] >= share
            summary = summaries[record["run_id"]]
            assert float(summary["ATD"]) == pytest.approx(record["cpu_seconds"])
