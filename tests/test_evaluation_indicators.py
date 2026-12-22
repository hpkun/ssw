import pytest

from ssw.environment import load_evaluation_config
from ssw.evaluation.indicators import evaluate_trace, potential
from ssw.models import Fault
from ssw.reconstruction.strategies import plan
from ssw.disturbances import apply_faults
from ssw.simulation import execute_plan


def test_16_indicators_and_global_potential_scope(env):
    config=load_evaluation_config()
    damaged=apply_faults(env,env.initial_state,(Fault("D04",1),))
    values=potential(env,damaged)
    assert set(values)==set(config["dimensions"]["potential"])
    raw=evaluate_trace(env,execute_plan(env,(Fault("D04",1),),None))
    assert len(raw.metrics)==16
    assert raw.metrics["RSC"]==pytest.approx(values["RSC"])
    assert raw.metrics["Tplan"] is None and raw.metrics["Texec"] is None


def test_cost_denominator_fixed_at_12_and_vrec_uses_valley_to_stability(env):
    faults=(Fault("D04",1),)
    damaged=apply_faults(env,env.initial_state,faults)
    selected=plan(env,damaged,"Greedy",seed=42,budget=100)
    trace=execute_plan(env,faults,selected,planning_s=.5,horizon_s=100)
    raw=evaluate_trace(env,trace)
    for metric,kinds in (("CAI",{"RESOURCE_ACTIVATE"}),
                         ("CBI",{"TASK_BIND","TASK_UNBIND"}),
                         ("CLI",{"SD_LINK_ENABLE","SD_LINK_DISABLE"})):
        assert raw.metrics[metric]==pytest.approx(sum(
            op.cost for op in trace.operations if op.operation_type in kinds)/12)
    if raw.t_r is not None:
        assert raw.metrics["Vrec"]==pytest.approx((raw.Pr-raw.Pmin)/(
            raw.t_r-raw.t_min))
