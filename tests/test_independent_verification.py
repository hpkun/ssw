import csv
import json

import pytest

from ssw.experiments.runner import run_batch
from ssw.verification import verify_batch


@pytest.mark.parametrize("table,field,replacement",[
    ("event_log","cost","999"),
    ("event_log","start_time_s","999"),
    ("task_state","final_path_json","{}"),
    ("indicator_raw","NER","0.123456"),
])
def test_replay_detects_tampering(tmp_path,table,field,replacement):
    output=tmp_path/"batch"
    run_batch(output,seeds=(1001,),budget=10)
    verify_batch(output)
    filename=output/"tables"/f"{table}.csv"
    with filename.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        names,rows=reader.fieldnames,list(reader)
    item=next(row for row in rows if row["sample_id"]=="1001:S_FAILURE:RA")
    item[field]=replacement
    with filename.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,names)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify_batch(output)
    report=json.loads((output/"verification_report.json").read_text())
    assert report["passed"] is False
    assert report["errors"][0]["sample_id"]=="1001:S_FAILURE:RA"


def test_replay_detects_missing_final_release_event(tmp_path):
    output=tmp_path/"batch"
    run_batch(output,seeds=(1001,),budget=10)
    verify_batch(output)
    filename=output/"tables"/"event_log.csv"
    with filename.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        names,rows=reader.fieldnames,list(reader)
    victim=next(row for row in rows if row["operation_type"]=="SD_LINK_DISABLE")
    rows.remove(victim)
    with filename.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,names)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify_batch(output)
    report=json.loads((output/"verification_report.json").read_text())
    assert report["passed"] is False


@pytest.mark.parametrize("table,field,replacement", [
    ("time_log", "t_es", "999"),
    ("edge_state", "active", "True"),
])
def test_replay_rejects_incomplete_sample_tampering(tmp_path,table,field,replacement):
    output=tmp_path/"censored"
    run_batch(output,seeds=(1001,),budget=10,horizon_s=.1)
    verify_batch(output)
    filename=output/"tables"/f"{table}.csv"
    with filename.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        names,rows=reader.fieldnames,list(reader)
    if table=="edge_state":
        victim=next(row for row in rows if row["sample_id"]=="1001:D_FAILURE:RA"
                    and row["relation"]=="SD" and row["active"]=="False")
    else:
        victim=next(row for row in rows if row["sample_id"]=="1001:D_FAILURE:RA")
    victim[field]=replacement
    with filename.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,names)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify_batch(output)


def test_replay_rejects_illegal_censored_global_plan(tmp_path):
    output=tmp_path/"censored"
    run_batch(output,seeds=(1001,),budget=10,horizon_s=.1)
    filename=output/"tables"/"sample_info.csv"
    with filename.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        names,rows=reader.fieldnames,list(reader)
    victim=next(row for row in rows if row["sample_id"]=="1001:D_FAILURE:RA")
    plan=json.loads(victim["plan_json"])
    for tid in plan:
        if plan[tid] is not None:
            plan[tid]["decision"]="D99"
            break
    victim["plan_json"]=json.dumps(plan)
    with filename.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,names)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError,match="illegal GlobalPlan"):
        verify_batch(output)
