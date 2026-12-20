from random import Random

from ssw.experiments.reconstruction_algorithm.patching import PatchSolution
from ssw.experiments.reconstruction_algorithm.nsga3 import (environmental_select, fronts,
                                             normalize_objectives,
                                             reference_directions)


def test_normalization_is_finite_for_constant_and_singular_objectives():
    for values in ([(1, 2, 3)] * 4,
                   [(0, 0, 0), (1, 1, 1), (2, 2, 2)],
                   [(0, 3, 1), (2, 1, 1), (1, 2, 1)]):
        normalized = normalize_objectives(values)
        assert len(normalized) == len(values)
        assert all(0 <= value < float("inf") for row in normalized for value in row)


def test_reference_directions_and_environmental_selection_keep_exact_size():
    directions = reference_directions(40)
    assert len(directions) == len(set(directions)) == 40
    assert all(sum(point) == 1 for point in directions)
    items = [PatchSolution({}, index, 10 - index, index % 3, 0)
             for index in range(12)]
    assert fronts(items)
    chosen = environmental_select(items, 6, directions, Random(3))
    assert len(chosen) == 6
