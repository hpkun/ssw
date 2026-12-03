"""第四阶段实验组 3 的坐标、因果时延、扰动统计与输出验证。"""

import csv
import importlib.util
import json
import math
from random import Random

import pytest

from ssw.experiments import (generate_attack_disturbance,
                             run_attack_gradient_experiment,
                             run_delay_sensitivity_experiment)
from ssw.indicators import evaluate_indicators
from ssw.metrics import actual_reconfiguration_result
from ssw.models import Assignment, Disturbance, Link, Network, Node, Resource, Task, node_distance
from ssw.policies import FirstFitReconfiguration, NoReconfiguration
from ssw.reporting import run_and_save_exp3
from ssw.scaling import generate_heterogeneous_network
from ssw.scenarios import MultiWaveScenario, Scenario, small_scenario
from ssw.simulation import (EventKind, TransitionDelayModel,
                            run_multi_wave_simulation, run_simulation)
from ssw.models import DisturbanceWave
from ssw.validation import validate_configuration


def test_node_coordinates_and_generator_are_reproducible():
    assert Node("N").position is None
    assert Node("N", position=[3, 4.5]).position == (3.0, 4.5)
    assert node_distance(Node("A", position=(0, 0)),
                         Node("B", position=(3, 4))) == 5
    assert node_distance(Node("A"), Node("B", position=(3, 4))) == 0
    for position in ((True, 1), (math.nan, 1), (math.inf, 1), (1,),
                     (1, 2, 3), "1,2", (1, "2")):
        with pytest.raises(ValueError):
            Node("N", position=position)
    network, initial = generate_heterogeneous_network(100, seed=42)
    assert all(node.position is not None for node in network.nodes)
    assert (network, initial) == generate_heterogeneous_network(100, seed=42)
    assert validate_configuration(network, initial).valid
    assert len({node.position for node in network.nodes}) == 100


def _delay_fixture():
    nodes = (Node("N1", position=(0, 0)), Node("N2", position=(0, 0)),
             Node("N3", position=(0, 0)), Node("N4", position=(10, 0)),
             Node("N5", position=(10, 0)), Node("N6", position=(10, 0)),
             Node("N7", position=(20, 0)), Node("N8", position=(20, 0)),
             Node("N9", position=(20, 0)))
    resources = (Resource("S1", "N1", "S"), Resource("D1", "N2", "D"),
                 Resource("D2", "N2", "D"), Resource("A1", "N3", "A"),
                 Resource("S2", "N4", "S"), Resource("D3", "N5", "D"),
                 Resource("A2", "N6", "A"), Resource("S3", "N7", "S"),
                 Resource("D4", "N8", "D"), Resource("A3", "N9", "A"))
    links = (Link("N1", "N2"), Link("N2", "N3"),
             Link("N4", "N5"), Link("N5", "N6"),
             Link("N7", "N8"), Link("N8", "N9"))
    network = Network(nodes, resources, links, (Task("T1"), Task("T2")))
    initial = (Assignment("T1", "S1", "D1", "A1"),
               Assignment("T2", "S2", "D3", "A2"))
    local = (Assignment("T1", "S1", "D2", "A1"), initial[1])
    remote = (Assignment("T1", "S3", "D4", "A3"), initial[1])
    return network, initial, local, remote


class LocalPlan:
    def __init__(self, target):
        self.target = target

    def plan(self, network, current):
        return self.target


class RemotePlan(LocalPlan):
    pass


def test_transition_delay_math_activation_and_late_metric():
    network, initial, local, remote = _delay_fixture()
    disturbance = Disturbance(failed_resources=("D1",))
    assert validate_configuration(network, initial).valid
    assert validate_configuration(network.apply_disturbance(disturbance), local).valid
    assert validate_configuration(network.apply_disturbance(disturbance), remote).valid
    model = TransitionDelayModel(1.0, 0.2, 0.1)
    assert model.compute(network, initial, local) == pytest.approx(1.2)
    assert model.compute(network, initial, remote) == pytest.approx(3.6)
    constant = TransitionDelayModel(1.0, 0.0, 0.0)
    assert constant.compute(network, initial, remote) == 1.0
    original = run_simulation(network, initial, disturbance, LocalPlan(local),
                              transition_delay=1.0, max_reconfig_time=3.0)
    same = run_simulation(network, initial, disturbance, LocalPlan(local),
                          transition_delay_model=constant, max_reconfig_time=3.0)
    assert original.samples == same.samples
    local_result = run_simulation(network, initial, disturbance, LocalPlan(local),
                                  transition_delay_model=model, max_reconfig_time=3.0)
    remote_result = run_simulation(network, initial, disturbance, RemotePlan(remote),
                                   transition_delay_model=model, max_reconfig_time=3.0)
    assert [s.time for s in local_result.samples if s.kind == EventKind.ACTIVATION] == pytest.approx([2.2])
    assert [s.time for s in remote_result.samples if s.kind == EventKind.ACTIVATION] == pytest.approx([4.6])
    assert actual_reconfiguration_result(local_result)
    assert not actual_reconfiguration_result(remote_result)
    scenario = Scenario(network, initial, disturbance=disturbance,
                        max_reconfig_time=3.0, transition_delay_model=model)
    report = evaluate_indicators((scenario,), RemotePlan(remote), feasibility_budget=20)
    assert report.p_act == 0
    assert report.overtime_recovery_rate == 1
    assert report.mean_reconfig_time is None


def test_transition_model_rejects_bad_coefficients_and_multiwave_uses_it():
    for value in (-1, True, math.nan, math.inf):
        with pytest.raises(ValueError):
            TransitionDelayModel(per_changed_slot=value)
    base = small_scenario()
    wave = (DisturbanceWave(0.0, base.disturbance),)
    multi = run_multi_wave_simulation(
        base.network, base.initial_assignments, wave, FirstFitReconfiguration(),
        transition_delay_model=TransitionDelayModel(base_delay=3.0), horizon=10)
    assert next(s.time for s in multi.samples if s.kind == EventKind.ACTIVATION) == 4.0
    scenario = MultiWaveScenario(base.network, base.initial_assignments, wave,
                                 transition_delay_model=TransitionDelayModel(base_delay=3.0))
    assert scenario.transition_delay_model.base_delay == 3.0


@pytest.mark.parametrize("mode", ("random", "hub", "function_D", "function_S", "area_jamming"))
def test_attack_modes_are_effective_and_reproducible(mode):
    network, initial = generate_heterogeneous_network(20, seed=42)
    first = generate_attack_disturbance(network, initial, mode, .1, Random(7))
    second = generate_attack_disturbance(network, initial, mode, .1, Random(7))
    assert first == second
    assert any(not valid for valid in validate_configuration(
        network.apply_disturbance(first), initial).task_valid.values())
    if mode == "area_jamming":
        assert first.failed_links and not first.failed_nodes and not first.failed_resources
        assert set(first.failed_links) <= {(link.source, link.target) for link in network.links}
        # 反推圆心和第 k 近节点半径：所有被压制链路应来自空间圆域，
        # 有效性兜底最多额外补选一条在用链路。
        resources = {resource.resource_id: resource for resource in network.resources}
        nodes = {node.node_id: node for node in network.nodes}
        active_nodes = {resources[rid].node_id for assignment in initial
                        for rid in assignment.resource_ids}
        possible = []
        for center_id in active_nodes:
            center = nodes[center_id]
            distances = sorted((node_distance(center, node), node.node_id)
                               for node in network.nodes)
            radius = distances[max(1, round(len(network.nodes) * .1)) - 1][0]
            covered = {node_id for distance, node_id in distances if distance <= radius}
            expected = {(link.source, link.target) for link in network.links
                        if link.source in covered or link.target in covered}
            possible.append(expected <= set(first.failed_links)
                            and len(set(first.failed_links) - expected) <= 1)
        assert any(possible)
    elif mode in ("random", "hub"):
        assert first.failed_nodes and not first.failed_links and not first.failed_resources
    else:
        assert first.failed_resources and not first.failed_links and not first.failed_nodes
    with pytest.raises(ValueError):
        generate_attack_disturbance(network, initial, mode, 0, Random(7))


def test_attack_gradient_statistics_and_single_baseline_per_scenario(monkeypatch):
    from ssw import experiments
    original = experiments.run_simulation
    baseline_calls = 0

    def counted(network, initial, disturbance, policy, **kwargs):
        nonlocal baseline_calls
        if type(policy) is NoReconfiguration:
            baseline_calls += 1
        return original(network, initial, disturbance, policy, **kwargs)

    monkeypatch.setattr(experiments, "run_simulation", counted)
    result = run_attack_gradient_experiment(
        num_nodes=20, modes=("random", "area_jamming"),
        intensities=(.1, .2), replicates=3)
    assert baseline_calls == 2 * 2 * 3
    assert len(result.cells) == 2 * 2 * 3
    assert all(0 <= cell.r_rec_mean <= 1 and cell.r_rec_std >= 0
               and 0 <= cell.affected_recovery_mean <= 1 for cell in result.cells)
    no = [cell for cell in result.cells if cell.policy_name == "NoReconfiguration"]
    assert all(cell.reconfig_time_mean is None and cell.binding_churn_mean is None
               and cell.delta_r_mean == 0 for cell in no)
    single = run_attack_gradient_experiment(
        num_nodes=20, modes=("random",), intensities=(.1,), replicates=1,
        policies=(NoReconfiguration(),))
    assert single.cells[0].r_rec_std == 0
    assert single.cells[0].reconfig_time_mean is None
    assert single.cells[0].reconfig_time_std is None


def test_delay_sensitivity_uses_shared_disturbances_and_statistics(monkeypatch):
    from ssw import experiments
    original = experiments.run_simulation
    baseline_calls = 0

    def counted(network, initial, disturbance, policy, **kwargs):
        nonlocal baseline_calls
        if type(policy) is NoReconfiguration:
            baseline_calls += 1
        return original(network, initial, disturbance, policy, **kwargs)

    monkeypatch.setattr(experiments, "run_simulation", counted)
    result = run_delay_sensitivity_experiment(num_nodes=20, replicates=3)
    assert baseline_calls == 3
    assert len(result.points) == 5 * 3
    assert result.points[0].per_distance_unit == 0
    assert all(point.r_rec_std >= 0 and point.overtime_rate_std >= 0
               for point in result.points)
    no = [point for point in result.points if point.policy_name == "NoReconfiguration"]
    assert all(point.reconfig_time_mean is None and point.binding_churn_mean is None
               for point in no)
    assert len({point.r_rec_mean for point in no}) == 1


def test_exp3_export_plots_and_graceful_fallback(tmp_path, monkeypatch):
    kwargs = dict(num_nodes=20, replicates=2, modes=("random", "hub",
                        "function_D", "area_jamming"), intensities=(.1,),
                  slot_penalties=(0.0, .2), output_root=tmp_path)
    saved = run_and_save_exp3(**kwargs)
    assert len(saved.files) == 6
    assert all(path.is_file() and path.stat().st_size for path in saved.files.values())
    assert len(saved.figures) == 6
    assert all(path.is_file() and path.stat().st_size for path in saved.figures)
    meta = json.loads(saved.files["run_meta.json"].read_text(encoding="utf-8"))
    assert meta["mode"] == "stage4_exp3"
    assert "参数化假设模型" in meta["delay_assumption"]
    with saved.files["attack_gradient.csv"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * 3 and rows[0]["reconfig_time_mean"] == ""
    no_plot = run_and_save_exp3(**{**kwargs, "output_root": tmp_path / "no_plot", "plot": False})
    assert not no_plot.figures and no_plot.warnings
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    missing = run_and_save_exp3(**{**kwargs, "output_root": tmp_path / "missing"})
    assert not missing.figures and "matplotlib" in missing.warnings[0]


def test_invalid_exp3_input_leaves_no_output(tmp_path):
    output_root = tmp_path / "invalid"
    with pytest.raises(ValueError):
        run_and_save_exp3(num_nodes=9, output_root=output_root)
    assert not output_root.exists()
