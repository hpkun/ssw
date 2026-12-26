import json
from copy import deepcopy
from pathlib import Path
import shutil

import pytest

from ssw.cli import main
from ssw.core.constraints import validate_solution
from ssw.core.models import Solution
from ssw.core.objectives import evaluate_objectives
from ssw.experiments.phase1 import ensure_benchmark, run_phase1
from ssw.io.config_io import ROOT, load_config
from ssw.io.instance_io import load_instance
from ssw.io.result_io import sha256


def test_cli_check_and_menu_entry(capsys):
    assert main(["check"]) == 0
    assert json.loads(capsys.readouterr().out)["instance_count"] == 10
    menu = (Path(__file__).resolve().parents[1] / "run.ps1").read_text(encoding="utf-8")
    assert "conda run --no-capture-output -n ssw" in menu
    assert "第一阶段：生成/验证基准实例" in menu


def test_phase1_smoke_result_structure(tmp_path):
    config = deepcopy(load_config())
    run = run_phase1(config, tmp_path)
    assert run.parent == tmp_path
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((run / "validation/validation_report.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETED"
    assert len(manifest["instances"]) == report["passed_count"] == 10
    assert report["failed_count"] == 0
    assert len(list((run / "instances").glob("*.json"))) == 10
    assert len(list((run / "validation/feasibility_witnesses").glob("*.json"))) == 10
    assert len(list((run / "tables").glob("*.csv"))) == 4
    assert len(list((run / "figures").glob("*.png"))) == 4
    for entry in manifest["instances"]:
        instance = load_instance(run / "instances" / f"{entry['instance_id']}.json")
        assert sha256(run / "instances" / f"{entry['instance_id']}.json") == entry["sha256"]
        saved = json.loads((run / "validation/feasibility_witnesses" /
                            f"{entry['instance_id']}.json").read_text(encoding="utf-8"))
        raw = saved["solution"]
        solution = Solution(tuple(raw["sensor_choice"]), tuple(raw["command_choice"]),
                            tuple(tuple(group) for group in raw["attack_sets"]))
        assert validate_solution(instance, solution).passed
        assert evaluate_objectives(instance, solution).f1 == saved["objectives"]["f1"]


def test_frozen_benchmark_rejects_mutated_input(tmp_path):
    copied = tmp_path / "benchmark_v1"
    shutil.copytree(ROOT / "data/benchmark_v1", copied)
    first = copied / "instance_001.json"
    first.write_bytes(first.read_bytes() + b" ")
    with pytest.raises(ValueError, match="benchmark_v1 mismatch"):
        ensure_benchmark(load_config(), copied)
