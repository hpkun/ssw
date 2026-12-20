"""阶段4/5：搜索状态、候选范围和贪心真实边际值回归。"""

from collections import Counter
from dataclasses import dataclass
from random import Random

from ssw.experiments.capability_evaluation.algorithms import search
from ssw.experiments.capability_evaluation.problem import CapabilityEvaluationProblem
from ssw.experiments.common.candidate_catalog import build_catalog
from ssw.experiments.common.case_study import _initial_assignment_case, generate_case
from ssw.experiments.capability_evaluation.runner import METRIC_FIELDS, _aggregate, run_experiments
import pytest

from repair_order_fixture import capacity_conflict_case


def test_initial_assignment_status_and_budget_are_explicit():
    case = generate_case(1001, 68)
    result = _initial_assignment_case(case.bundle.network, case.bundle.parameters,
                                      Random(7))
    assert result.status == "SUCCESS"
    assert result.assignments is not None
    assert result.examined <= case.bundle.parameters.initial_search_budget


def test_capacity_repair_uses_affected_order_despite_old_weight():
    network, state, catalog, new1, new2 = capacity_conflict_case()
    proposed = {"T1": new1, "T2": new2}
    first = CapabilityEvaluationProblem(network, state, ("T1", "T2"), catalog)
    assert first.weights["T2"] > first.weights["T1"]
    assert first.repair(proposed) == {"T1": new1, "T2": None}
    second = CapabilityEvaluationProblem(network, state, ("T2", "T1"), catalog)
    assert second.repair(proposed) == {"T2": new2, "T1": None}


def test_catalog_only_enumerates_requested_targets_and_repeats_exactly():
    case = generate_case(1001, 68)
    network = case.bundle.network
    target = next(node.node_id for node in network.nodes if node.node_type == "T")
    one = build_catalog(network, seed=42, per_type_limit=8, targets=(target,))
    two = build_catalog(network, seed=42, per_type_limit=8, targets=(target,))
    assert one == two
    assert set(one.loops) == {target}
    assert set(tid for tid, _ in one.counts) == {target}
    assert len(one.loops[target]) <= 8 * 7


@dataclass(frozen=True)
class _Option:
    loop_id: str


class _MarginalProblem:
    affected = ("A", "B")
    options = {"A": (_Option("A"),), "B": (_Option("B"),)}
    values = {"A": .9, "B": .1}  # 故意与真实目标值相反。
    used_base = Counter()
    base_value = 0.0

    def feasible(self, loop, used):
        return True

    def take(self, loop, used):
        pass

    def repair(self, plan):
        return dict(plan)

    def value(self, plan):
        return sum((.2 if loop.loop_id == "A" else .8)
                   for loop in plan.values() if loop is not None)

    def check(self, plan):
        return True


def test_greedy_uses_assessed_marginal_not_static_option_score():
    found = search(_MarginalProblem(), "Greedy", seed=4, budget=2)
    assert found.plan["B"] == _Option("B")
    assert found.best_p == .8
    assert found.evaluations == 2
    assert found.repaired_drops == 0


def test_partial_protocol_cannot_claim_formal_status(tmp_path):
    with pytest.raises(ValueError, match="complete strict protocol"):
        run_experiments(tmp_path, seeds=(1001,), phases=("2",),
                        formal_approved=True)


def test_window_limited_samples_are_counted_and_keep_window_score():
    row = {field: None for field in METRIC_FIELDS}
    row.update(phase="main", scenario="B", algorithm="RA", seed=1,
               status="WINDOW_LIMITED", Q=.25, Tcpu=1.0, evaluations=2,
               recovery_completed=False)
    summary = _aggregate([row])[0]
    assert summary["status_WINDOW_LIMITED"] == 1
    assert summary["n_runs"] == summary["Q_n"] == 1
    assert summary["Q_mean"] == .25


def test_ra_draws_uniformly_from_current_feasible_options():
    class TwoOptions:
        affected = ("T",)
        options = {"T": (_Option("A"), _Option("B"))}
        used_base = Counter()
        base_value = 0.0

        def __init__(self):
            self.seen = Counter()

        def feasible(self, loop, used):
            return True

        def take(self, loop, used):
            pass

        def repair(self, plan):
            return dict(plan)

        def value(self, plan):
            loop = plan["T"]
            if loop is not None:
                self.seen[loop.loop_id] += 1
            return 1.0 if loop is not None else 0.0

        def check(self, plan):
            return True

    problem = TwoOptions()
    result = search(problem, "RA", seed=7, budget=2000)
    assert result.evaluations == 2000
    assert sum(problem.seen.values()) == 2000
    assert abs(problem.seen["A"] - problem.seen["B"]) < 150


def test_greedy_large_first_target_does_not_starve_second_target_budget():
    class ManyOptions(_MarginalProblem):
        options = {"A": tuple(_Option(f"A{i:03d}") for i in range(200)),
                   "B": (_Option("B"),)}
        values = {**{f"A{i:03d}": 1.0 - i / 1000 for i in range(200)},
                  "B": .5}

        def value(self, plan):
            return sum(.1 if loop.loop_id.startswith("A") else .8
                       for loop in plan.values() if loop is not None)

    result = search(ManyOptions(), "Greedy", seed=1, budget=2)
    assert result.plan["B"] == _Option("B")
    assert result.evaluations == 2
