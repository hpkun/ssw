import csv
import json

from ssw.experiments.reconstruction_algorithm.runner import run_patching_experiments
from ssw.experiments.reconstruction_algorithm.verification import verify_patching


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
    with (tmp_path / "run_summary.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["algorithm"] for row in rows} == {
        "G", "P", "TM", "A2", "A3", "TM_R1", "TM_R3", "TM_R4"}
    assert len({row["algorithm_seed"] for row in rows}) == 1
    trace = json.loads((tmp_path / "execution_traces" / "lowest_cost.json")
                       .read_text(encoding="utf-8"))
    assert "chapter3_metrics" not in trace
    assert "event_cost" in trace and "operation_time" in trace
