import pytest

from ssw.models import ChainAssignment, Disturbance, DisturbanceWave
from ssw.policies import (CoordinatedBBMPolicy, CoordinatedMBBPolicy,
                          FrozenBaseline, LocalMinChangePolicy, LocalNearestPolicy,
                          ReconfigurationPolicy)
from ssw.scenarios import bottleneck_relocation_scenario
from ssw.simulation import (ReconfigDelayConfig, simulate,
                            verify_trajectory_capacity_legality)
from ssw.validation import validate_assignments


def _run(policy, waves=None, delays=None):
    case = bottleneck_relocation_scenario()
    waves = waves or (DisturbanceWave(0.0, case.disturbance),)
    delays = delays or ReconfigDelayConfig(mode="uniform", decision_delay=.4,
                                           setup_delay=1.0)
    return simulate(case.network, case.initial_assignments, waves, policy,
                    horizon=5.0, delays=delays)


def test_local_freezes_normal_chain_and_cannot_use_occupied_bottleneck():
    for policy in (FrozenBaseline(), LocalNearestPolicy(), LocalMinChangePolicy()):
        result = _run(policy)
        assert result.q_at(0) == .5
        assert result.q_at(4.9) == .5
        assert not result.activated_rebinds
        assert result.trajectories["J"] == (result.trajectories["J"][0],)
        assert result.trajectories["J"][0].active == 1


def test_coordinated_bbm_relocates_equal_weight_normal_chain_with_interruption():
    result = _run(CoordinatedBBMPolicy())
    assert result.q_at(.39) == .5
    assert result.q_at(.4) == 0
    assert result.q_at(1.399) == 0
    assert result.q_at(1.4) == 1
    assert tuple((e.target_id, e.time) for e in result.activated_rebinds) == (
        ("J", 1.4), ("K", 1.4))
    assert result.trajectories["J"][1].active == 0
    assert verify_trajectory_capacity_legality(result)


def test_coordinated_mbb_keeps_normal_chain_uninterrupted_and_waits_for_release():
    result = _run(CoordinatedMBBPolicy())
    assert result.trajectories["J"] == (result.trajectories["J"][0],)
    assert result.trajectories["J"][0].active == 1
    assert result.q_at(1.399) == .5
    assert result.q_at(1.4) == .5
    assert result.q_at(2.399) == .5
    assert result.q_at(2.4) == 1
    assert tuple((e.target_id, e.time, e.handover_mode)
                 for e in result.activated_rebinds) == (
                     ("J", 1.4, "MBB"), ("K", 2.4, "BBM"))
    assert verify_trajectory_capacity_legality(result)


def test_max_rebind_budget_limits_total_slots():
    case = bottleneck_relocation_scenario()
    network = case.network.apply_disturbance(case.disturbance)
    current = (case.initial_assignments[1],)
    plan = CoordinatedBBMPolicy(max_rebinds=1).plan(
        network, current, case.initial_assignments)
    assert len(plan) == 1 and plan[0] == current[0]
    assert validate_assignments(network, plan).is_legal
    enough = CoordinatedBBMPolicy(max_rebinds=2).plan(
        network, current, case.initial_assignments)
    assert len(enough) == 2
    assert sum(a.changed_slots(next(old for old in case.initial_assignments
                                    if old.target_id == a.target_id)) for a in enough) == 2


def test_second_wave_preempts_inflight_plan_and_replans_from_actual_state():
    case = bottleneck_relocation_scenario()
    waves = (DisturbanceWave(0.0, case.disturbance),
             DisturbanceWave(.8, Disturbance(failed_resources=("D_2",))))
    result = _run(CoordinatedMBBPolicy(), waves)
    assert result.preempted_events >= 2
    assert result.q_at(.8) == .5
    assert not any(e.target_id == "J" and e.time == 1.4
                   for e in result.activated_rebinds)
    assert verify_trajectory_capacity_legality(result)


def test_repeat_run_has_identical_non_wallclock_results():
    first = _run(CoordinatedMBBPolicy())
    second = _run(CoordinatedMBBPolicy())
    assert first.trajectories == second.trajectories
    assert first.activated_rebinds == second.activated_rebinds
    assert first.resilience() == second.resilience()
    for intervals in first.trajectories.values():
        assert intervals[0].start == 0 and intervals[-1].end == first.horizon
        assert all(a.end == b.start and a.active != b.active
                   for a, b in zip(intervals, intervals[1:]))
    with pytest.raises(TypeError):
        first.trajectories["J"] = ()


def test_physical_setup_is_chain_specific():
    result = _run(CoordinatedBBMPolicy(), delays=ReconfigDelayConfig())
    assert len(result.activated_rebinds) == 2
    assert result.activated_rebinds[0].time != result.activated_rebinds[1].time


def test_500_node_single_wave_capacity_smoke():
    from ssw.air_combat import generate_air_combat_architectures, generate_disturbance

    bundle = generate_air_combat_architectures(500)[0]
    wave = (DisturbanceWave(1.0, generate_disturbance(
        bundle.network, "random_node", intensity=.02)),)
    result = simulate(bundle.network, bundle.initial_assignments, wave,
                      LocalMinChangePolicy(), horizon=6.0)
    assert len(result.trajectories) == 400
    assert result.q_at(6.0) >= result.q_at(1.0)
    assert verify_trajectory_capacity_legality(result)


def test_mbb_falls_back_to_bbm_when_swap_has_no_buffer():
    from ssw.models import FunctionalResource, KillWebNetwork, PlatformNode, Target

    network = KillWebNetwork(
        (PlatformNode("n"),),
        tuple(FunctionalResource(f"{kind}{j}", "n", kind)
              for kind in ("S", "D", "I") for j in (1, 2)),
        (), (Target("a"), Target("b")))
    initial = (ChainAssignment("a", "S1", "D1", "I1"),
               ChainAssignment("b", "S2", "D2", "I2"))

    class SwapPolicy(ReconfigurationPolicy):
        def __init__(self):
            super().__init__("swap", "MBB")

        def plan(self, network, current, original=None, topology=None):
            return (ChainAssignment("a", "S1", "D2", "I1"),
                    ChainAssignment("b", "S2", "D1", "I2"))

    result = simulate(network, initial, (DisturbanceWave(0, Disturbance()),),
                      SwapPolicy(), horizon=3,
                      delays=ReconfigDelayConfig(mode="uniform", decision_delay=.4,
                                                 setup_delay=1.0))
    assert result.q_at(.5) == 0
    assert result.q_at(1.4) == 1
    assert all(event.handover_mode == "BBM" for event in result.activated_rebinds)
    assert verify_trajectory_capacity_legality(result)


def test_horizon_endpoint_uses_post_event_state_without_integral_bias():
    case = bottleneck_relocation_scenario()
    result = simulate(case.network, case.initial_assignments,
                      (DisturbanceWave(0, case.disturbance),),
                      CoordinatedBBMPolicy(), horizon=1,
                      delays=ReconfigDelayConfig(mode="uniform",
                                                 decision_delay=0, setup_delay=1))
    assert result.q_at(1) == 1
    assert result.resilience() == 0
