import pytest

from ssw.experiments.reconstruction_algorithm.metrics import (common_scale, empirical_front,
                                              hypervolume, igd, quality, summary,
                                              trr)


def test_exact_three_dimensional_hv_and_igd():
    assert hypervolume(((.2, .3, .4),), (1, 1, 1)) == pytest.approx(.336)
    assert hypervolume(((.2, .5, .5), (.5, .2, .5)), (1, 1, 1)) == pytest.approx(.275)
    assert igd(((0, 0, 0),), ((0, 0, 0), (1, 0, 0))) == pytest.approx(.5)


def test_common_scale_and_empirical_reference_are_shared():
    fronts = (((-2, 3, 7), (-1, 2, 7)), ((-1, 4, 7),))
    scale = common_scale(fronts)
    assert scale.ideal == (-2, 2, 7)
    assert scale.span == (1, 2, 1)
    reference = empirical_front(fronts)
    assert (-1, 4, 7) not in reference
    assert quality(fronts[0], reference, scale)[1] == pytest.approx(0)
    assert trr(2, (1, 1, 1)) == pytest.approx(2 / 3)
    assert summary([1, 2, 3])["mean"] == 2
