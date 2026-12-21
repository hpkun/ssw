"""Independent checks of exported patching experiments and objective values."""

from __future__ import annotations

import csv
import json
from math import isclose
from pathlib import Path

from ssw.disturbances import FaultEvent, apply_fault
from ssw.effectiveness import evaluate_network
from ssw.models import (INFO_RELATIONS, CombatLoop, DirectedEdge,
                        NetworkDefinition, NetworkState, ResourceNode, TargetNode)

from ..common.candidate_catalog import CandidateCatalog
from .problem import PatchingProblem, path_delay
from .patching import PatchConfig, _solution
from .metrics import common_scale, empirical_front, quality
from .runner import _restore_loop, _signature


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _close(actual: float, expected: float, label: str) -> None:
    if not isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8):
        raise AssertionError(f"{label}: {actual} != {expected}")


def verify_patching(output: Path) -> dict[str, int]:
    output = Path(output)
    parameters = json.loads((output / "parameters.json").read_text(encoding="utf-8"))
    case = json.loads((output / "case.json").read_text(encoding="utf-8"))
    scenario = json.loads((output / "scenario.json").read_text(encoding="utf-8"))
    saved = json.loads((output / "pareto_fronts.json").read_text(encoding="utf-8"))
    rows = _read_csv(output / "run_summary.csv")
    if len(rows) != len(saved) or len({row["run_id"] for row in rows}) != len(rows):
        raise AssertionError("duplicate or missing run IDs")
    nodes = tuple(ResourceNode(**{**value, "position": tuple(value["position"])})
                  if value["node_type"] != "T" else
                  TargetNode(**{**value, "position": tuple(value["position"])})
                  for value in case["nodes"])
    edges = tuple(DirectedEdge(**value) for value in case["allowed_edges"])
    network = NetworkDefinition(nodes, edges, frozenset(case["E0"]))
    assignments = tuple((tid, _restore_loop(loop)) for tid, loop in case["X0"].items())
    prepared = frozenset(rid for _, loop in assignments if loop for rid in loop.resources)
    configured = frozenset(edge.edge_id for edge in edges
                           if edge.edge_id in network.initial_edge_ids
                           and edge.relation in INFO_RELATIONS)
    initial = NetworkState(0, frozenset(node.node_id for node in nodes), prepared,
                           configured, frozenset(edge.edge_id for edge in edges),
                           assignments)
    damaged = initial
    for raw in scenario["faults"]:
        damaged = apply_fault(network, damaged, FaultEvent(**raw))
    _close(evaluate_network(network, initial).network_effectiveness,
           scenario["P0"], "P0")
    _close(evaluate_network(network, damaged).network_effectiveness,
           scenario["Pd"], "Pd")
    affected = tuple(scenario["affected"])
    by_id = {row["run_id"]: row for row in rows}
    fronts = [[tuple(item["objectives"]) for item in row["solutions"]]
              for row in saved.values()]
    reference = empirical_front(fronts)
    scale = common_scale(fronts)
    reference_saved = json.loads((output / "reference_front.json").read_text(
        encoding="utf-8"))
    if tuple(map(tuple, reference_saved["empirical_front"])) != reference:
        raise AssertionError("empirical front mismatch")
    if tuple(reference_saved["ideal"]) != scale.ideal:
        raise AssertionError("normalization ideal mismatch")
    edge_map = {edge.edge_id: edge for edge in edges}
    delay_parameters = parameters["patch_objective_parameters"]
    config = PatchConfig(
        max_distance=parameters["context"]["max_distance"],
        link_fixed_cost=delay_parameters["link_fixed_cost"],
        link_distance_cost=delay_parameters["link_distance_cost"],
        link_fixed_delay=delay_parameters["link_fixed_delay"],
        link_distance_delay=delay_parameters["link_distance_delay"])
    target_profiles = case["target_profiles"]
    if case["environment_profile"] != parameters["environment_profile"]:
        raise AssertionError("environment profiles differ between case and parameters")
    if target_profiles != parameters["target_profiles"]:
        raise AssertionError("target profiles differ between case and parameters")
    groups = {item["group_name"]: item for item in
              case["environment_profile"]["target_groups"]}
    for tid, profile in target_profiles.items():
        group = groups.get(profile["group_name"])
        if group is None or profile["max_task_delay"] != group["max_task_delay"]:
            raise AssertionError(f"target deadline differs from environment: {tid}")
    for run_id, record in saved.items():
        if run_id != f'{record["algorithm"]}:{_signature(record["signature"])}':
            raise AssertionError("run signature mismatch")
        if record["signature"]["failed_nodes"] != scenario["failed_nodes"]:
            raise AssertionError("scenario differs between algorithms")
        if record["algorithm_seed"] != record["signature"]["algorithm_seed"]:
            raise AssertionError("algorithm seed mismatch")
        expected_evals = parameters["context"]["population"] * (
            parameters["context"]["generations"] + 1)
        if record["evaluations"] != expected_evals:
            raise AssertionError("evaluation budget mismatch")
        loops = {}
        for item in record["solutions"]:
            for tid, value in item["plan"].items():
                loop = _restore_loop(value)
                if loop is not None:
                    loops[loop.loop_id] = loop
        catalog = CandidateCatalog({tid: tuple(loop for loop in loops.values()
                                                if loop.target_id == tid)
                                    for tid in affected}, {}, False, None)
        problem = PatchingProblem(network, damaged, affected, catalog,
                                parameters["task_priorities"])
        for item in record["solutions"]:
            plan = {tid: _restore_loop(loop) for tid, loop in item["plan"].items()}
            if not problem.check(plan):
                raise AssertionError(f"illegal plan in {run_id}")
            for tid, loop in plan.items():
                if loop is None:
                    continue
                if tid not in target_profiles:
                    raise AssertionError(f"missing target deadline for {tid}")
                deadline = target_profiles[tid]["max_task_delay"]
                if deadline is not None and path_delay(loop, config, edge_map) > deadline:
                    raise AssertionError(f"target deadline exceeded in {run_id}: {tid}")
            computed = _solution(problem, plan, config, edge_map, problem.resources)
            if computed.plan != plan:
                raise AssertionError("plan silently repaired during verification")
            for label, actual, expected in (
                    ("TR", item["TR"], computed.task_recovery),
                    ("RC", item["RC"], computed.resource_cost),
                    ("TD", item["TD"], computed.task_delay),
                    ("P", item["P"], computed.network_effectiveness)):
                _close(actual, expected, label)
        hv, distance = quality((tuple(item["objectives"]) for item in record["solutions"]),
                               reference, scale)
        _close(float(by_id[run_id]["HV"]), hv, "HV")
        _close(float(by_id[run_id]["IGD"]), distance, "IGD")
    return {"runs": len(saved), "solutions": sum(len(row["solutions"])
                                                 for row in saved.values())}
