import csv
import json

from ssw.experiments.runner import run_batch
from ssw.plotting import plot_batch
from ssw.verification import verify_batch


def test_single_seed_pipeline_exports_and_verifies(tmp_path):
    output=tmp_path/"run"
    counts=run_batch(output,seeds=(1001,),budget=10,horizon_s=30)
    assert counts["sample_info"]==25
    assert counts["task_state"]==300
    assert verify_batch(output)["samples"]==25
    assert json.loads((output/"verification_report.json").read_text())["passed"]
    assert len(plot_batch(output))==6
    assert len(list((output/"figures").glob("*.png")))==6
    info=list(csv.DictReader((output/"tables"/"sample_info.csv").open(
        encoding="utf-8-sig")))
    assert all(len(json.loads(row["plan_json"]))==12 for row in info
               if row["strategy"]!="M0")
    config=json.loads((output/"evaluation_config_snapshot.json").read_text())
    assert config["evaluation_schema_version"]=="1.2.1"
    assert (output/"tables"/"metric_summary.csv").exists()
    assert (output/"tables"/"paired_comparison.csv").exists()
    summary=list(csv.DictReader((output/"tables"/"metric_summary.csv").open(
        encoding="utf-8-sig")))
    texec=next(row for row in summary if row["scope"]=="overall" and
               row["strategy"]=="RA" and row["metric"]=="Texec")
    assert int(texec["n"])<=5
    paired=list(csv.DictReader((output/"tables"/"paired_comparison.csv").open(
        encoding="utf-8-sig")))
    assert any(row["scope"]=="overall" and row["metric"]=="Q_star" and
               row["n"]=="1" for row in paired)
    weights=json.loads((output/"weight_record.json").read_text())
    assert weights["sample_count"]==20
    assert all(item["sample_count"]==20 for item in weights["entropy"].values())


def test_fixed_seed_faults_and_strategy_plan_repeat(env):
    from ssw.experiments.scenarios import SCENARIOS,sample_faults
    from ssw.disturbances import apply_faults
    from ssw.reconstruction.strategies import NAMES,plan
    for scenario in SCENARIOS:
        faults=sample_faults(env,scenario,42)
        assert faults==sample_faults(env,scenario,42)
        damaged=apply_faults(env,env.initial_state,faults)
        for name in NAMES[1:]:
            assert plan(env,damaged,name,seed=42,budget=10)==plan(
                env,damaged,name,seed=42,budget=10)
