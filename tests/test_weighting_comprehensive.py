import pytest
from dataclasses import replace

from ssw.environment import load_evaluation_config
from ssw.evaluation.comprehensive import comprehensive
from ssw.evaluation.indicators import evaluate_trace
from ssw.evaluation.normalization import normalize
from ssw.evaluation.weighting import ahp_local, ahp_weights, combine_weights, entropy_detail
from ssw.models import Fault
from ssw.simulation import execute_plan


def test_ahp_three_by_three_efficiency_is_consistent():
    config=load_evaluation_config()
    local=ahp_local(config)
    assert len(local["efficiency"])==3
    for matrix in config["ahp_matrices"].values():
        weights,cr=ahp_weights(tuple(tuple(row) for row in matrix))
        assert sum(weights)==pytest.approx(1)
        assert cr<.1
    top,cr=ahp_weights(tuple(tuple(row) for row in config["ahp_matrices"]["top"]))
    assert cr<.1
    assert top==pytest.approx(tuple(config["top_weights"].values()))


def test_entropy_common_rows_m0_excluded_and_missing_reported():
    config=load_evaluation_config()
    names=[name for group in config["dimensions"].values() for name in group]
    first=dict.fromkeys(names,.5)
    second=dict.fromkeys(names,.5)
    first["Tplan"],second["Tplan"]=0,1
    rows=[dict(sample_id="a",strategy="RA",**first),
          dict(sample_id="b",strategy="Greedy",**second),
          dict(sample_id="base",strategy="M0")]
    details=entropy_detail(rows,config=config)
    assert all(item["sample_count"]==2 for item in details.values())
    assert details["efficiency"]["weights"][0]==pytest.approx(1)
    del rows[1]["Vrec"]
    with pytest.raises(ValueError,match="b.*Vrec"):
        entropy_detail(rows,config=config)


def test_m0_q_blank_and_global_negative_gain_fails_gate(env):
    raw=evaluate_trace(env,execute_plan(env,(Fault("D04",1),),None))
    normalized=normalize(raw.metrics,baseline=True)
    weights=ahp_local()
    result=comprehensive(raw,normalized,weights,baseline=True)
    assert result["Q"] is None and result["Q_star"]==0
    assert sum(combine_weights(weights)["efficiency"])==pytest.approx(1)
    config=load_evaluation_config()
    scores={name:.5 for group in config["dimensions"].values() for name in group}
    negative=replace(raw, final_valid=True, Pr=raw.Pd-.01)
    checked=comprehensive(negative,scores,weights,config=config)
    assert checked["Q"]==pytest.approx(.5)
    assert checked["Q_star"]==0 and not checked["gate"]


def test_unexpected_missing_normalized_value_is_rejected(env):
    trace=execute_plan(env,(Fault("D04",1),),None)
    raw=evaluate_trace(env,trace)
    with pytest.raises(ValueError,match="Tplan"):
        normalize(raw.metrics)
