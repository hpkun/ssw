"""Fixed-seed A/B outputs recorded before the directory migration."""

import hashlib
import json
from dataclasses import asdict
from ssw.experiments.capability_evaluation.algorithms import search
from ssw.experiments.capability_evaluation.problem import CapabilityEvaluationProblem
from ssw.experiments.capability_evaluation.recovery_evaluator import execute_recovery
from ssw.experiments.capability_evaluation.scenarios import make_scenario
from ssw.experiments.common.candidate_catalog import build_catalog
from ssw.experiments.common.case_study import generate_case
from ssw.experiments.reconstruction_algorithm.patching import (
    PatchConfig, build_patch_catalog, build_patch_zone, search_patching)
from ssw.experiments.reconstruction_algorithm.scenarios import make_di_scenario


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"),
                             default=lambda item: sorted(item)
                             if isinstance(item, (set, frozenset)) else str(item)
                             ).encode()).hexdigest()


EXPECTED = {
    "a_catalog": "51cb7800b7fb00fab558c959b377d761034d1c7b414b7c4c36ebba8346487f8f",
    "a_execution": "d9ed87ff555ac80f8e97e276ce7b3c9c98b1fb0c93179e6a075759593d8e0fc4",
    "a_scenario": "c1084232e012803503acd0dd2ca583f2b288f409e25b834cec3cdfa2e8893a69",
    "a_search": "1fd6fa30689521cfe867b1f90131b7bd27ea0ed059aa32c53143e50a730f8491",
    "b_catalog": "b4d0822f6adcff1f5c694c136fb944c1826dd2507422633c29a0c403db235b8d",
    "b_scenario": "a3c2deadcd26e99df1684837cf716d1fa92ce818bebe3bf5f2ab58a273bd72c1",
    "b_search": "a8dd701232ac6d2795e3b6ec4fe851368d23abc60d2a8d686e1c2186f971068f",
    "b_zone": "82003316e279114f9f24c6051f995b9aa00ec523783135a592d87fd64e05e37c",
    "case": "3c7595bf516af8cbdffc878d2f06bd0e2c172541a9b814a0f8eb872dbc55f356",
}


def test_fixed_seed_equivalence():
    case = generate_case(1001, 68)
    bundle = case.bundle
    network, initial = bundle.network, bundle.initial_state
    a_scenario = make_scenario(network, initial, "B", seed=901)
    a_catalog = build_catalog(network, seed=901, per_type_limit=8,
                              targets=a_scenario.affected)
    a_problem = CapabilityEvaluationProblem(network, a_scenario.damaged_state,
                              a_scenario.affected, a_catalog)
    a_result = search(a_problem, "RA", seed=17, budget=20)
    a_execution = execute_recovery(bundle, a_scenario, a_result.plan, horizon=30)
    b_scenario = make_di_scenario(network, initial, seed=901)
    b_case = b_scenario
    config = PatchConfig(radius=1, population_size=8, generations=1)
    b_zone = build_patch_zone(network, initial, b_case.damaged_state,
                              b_case.affected, config)
    b_catalog = build_patch_catalog(network, b_case.damaged_state,
                                    b_case.affected, b_zone)
    b_result = search_patching(network, initial, b_case.damaged_state,
                               b_case.affected, seed=17, config=config,
                               zone=b_zone, catalog=b_catalog)
    summary = {
        "case": digest({"network": asdict(network), "initial": asdict(initial),
                        "groups": case.groups, "attempt": bundle.attempt}),
        "a_scenario": digest({"faults": [asdict(f) for f in a_scenario.faults],
                              "affected": a_scenario.affected, "p0": a_scenario.p0,
                              "pd": a_scenario.pd}),
        "a_catalog": digest({"counts": sorted((list(k), v) for k, v in a_catalog.counts.items()),
                             "loops": {k: [loop.loop_id for loop in v]
                                       for k, v in a_catalog.loops.items()},
                             "sampled": a_catalog.sampled}),
        "a_search": digest({"plan": {k: v.loop_id if v else None
                                      for k, v in a_result.plan.items()},
                            "best_p": a_result.best_p,
                            "evaluations": a_result.evaluations,
                            "convergence": a_result.convergence}),
        "a_execution": digest({"events": [asdict(e) for e in a_execution.trace.operations],
                               "status": a_execution.status,
                               "metrics": (asdict(a_execution.evaluation.metrics)
                                           if a_execution.evaluation else None)}),
        "b_scenario": digest({"faults": [asdict(f) for f in b_case.faults],
                              "affected": b_case.affected, "p0": b_case.p0,
                              "pd": b_case.pd,
                              "failed_nodes": b_scenario.failed_nodes,
                              "failed_edges": b_scenario.failed_edges}),
        "b_zone": digest({"centers": sorted(b_zone.centers),
                          "local_resources": sorted(b_zone.local_resources),
                          "replacement_nodes": sorted(b_zone.replacement_nodes),
                          "anchors": {k: sorted(v) for k, v in b_zone.anchors.items()},
                          "transformation": b_zone.transformation,
                          "patch_edges": {k: sorted(v) for k, v in b_zone.patch_edges.items()}}),
        "b_catalog": digest({"counts": sorted((list(k), v) for k, v in b_catalog.counts.items()),
                             "loops": {k: [loop.loop_id for loop in v]
                                       for k, v in b_catalog.loops.items()}}),
        "b_search": digest({"front": [{"plan": {k: v.loop_id if v else None
                                                 for k, v in s.plan.items()},
                                       "objectives": s.objectives,
                                       "p": s.network_effectiveness}
                                      for s in b_result.solutions],
                            "evaluations": b_result.evaluations,
                            "front_sizes": b_result.generation_front_sizes}),
    }
    assert summary == EXPECTED
