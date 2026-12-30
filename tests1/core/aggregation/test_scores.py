import numpy as np
import pytest
from shapely.geometry import box

from canopyrs1.core.aggregation.scores import (
    ARITHMETIC_MEAN,
    GEOMETRIC_MEAN,
    HARMONIC_MEAN,
    WEIGHTING_METHODS,
    combine_scores,
)
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.objects import Objects


def _objects(detector, segmenter):
    """Return an object per score, all with the same box."""
    return Objects.build(
        geometry=[box(0, 0, 1, 1)] * len(detector),
        geom_kind=GeomKind.BOX,
        columns={Col.DETECTOR_SCORE: detector, Col.SEGMENTER_SCORE: segmenter},
    )


EQUAL_WEIGHTS = {Col.DETECTOR_SCORE: 0.5, Col.SEGMENTER_SCORE: 0.5}

# The means of 0.9 and 0.4: (0.9 + 0.4) / 2, the square root of 0.36, and 2 x 0.36 / 1.3.
MEANS = [(ARITHMETIC_MEAN, 0.65), (GEOMETRIC_MEAN, 0.6), (HARMONIC_MEAN, 0.72 / 1.3)]


@pytest.mark.parametrize("method, expected", MEANS)
def test_the_mean_of_two_scores(method, expected):
    scores = combine_scores(_objects([0.9, 0.5], [0.4, 0.5]), EQUAL_WEIGHTS, method)
    assert list(scores) == pytest.approx([expected, 0.5])


def test_only_the_proportions_of_the_weights_matter():
    objects = _objects([0.9], [0.3])
    weights = {Col.DETECTOR_SCORE: 2, Col.SEGMENTER_SCORE: 1}
    assert combine_scores(objects, weights, ARITHMETIC_MEAN)[0] == pytest.approx(0.7)


@pytest.mark.parametrize("method", WEIGHTING_METHODS)
def test_a_score_with_a_weight_of_0_is_ignored(method):
    weights = {Col.DETECTOR_SCORE: 1, Col.SEGMENTER_SCORE: 0, Col.CLASSIFIER_SCORE: 0}
    scores = combine_scores(_objects([0.9, 0.2], [0.0, 1.0]), weights, method)
    assert list(scores) == pytest.approx([0.9, 0.2])


def test_a_score_only_some_objects_have_counts_as_0_for_the_others():
    objects = _objects([0.8, 0.8], [np.nan, 0.5])
    assert combine_scores(objects, EQUAL_WEIGHTS, ARITHMETIC_MEAN)[0] == pytest.approx(0.4)
    assert combine_scores(objects, EQUAL_WEIGHTS, GEOMETRIC_MEAN)[0] == 0
    assert combine_scores(objects, EQUAL_WEIGHTS, HARMONIC_MEAN)[0] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("method", WEIGHTING_METHODS)
def test_no_objects_have_no_scores(method):
    assert len(combine_scores(_objects([], []), EQUAL_WEIGHTS, method)) == 0


BAD_WEIGHTS = [{}, {Col.DETECTOR_SCORE: 0}, {Col.DETECTOR_SCORE: 2, Col.SEGMENTER_SCORE: -1}]


@pytest.mark.parametrize("weights", BAD_WEIGHTS)
def test_bad_weights_are_refused(weights):
    with pytest.raises(ValueError, match="Weights can't be negative, and one must be above 0"):
        combine_scores(_objects([0.9], [0.4]), weights)


def test_a_weighted_score_that_no_object_has_is_refused():
    # Without the column, and with an empty one.
    with pytest.raises(ValueError, match="None of the objects has a score.*classifier_score"):
        combine_scores(_objects([0.9], [0.4]), {Col.CLASSIFIER_SCORE: 1})
    with pytest.raises(ValueError, match="None of the objects has a score.*segmenter_score"):
        combine_scores(_objects([0.9, 0.8], [np.nan, np.nan]), EQUAL_WEIGHTS)


def test_real_scores_of_0_are_accepted():
    assert list(combine_scores(_objects([0.0, 0.0], [0.0, 0.0]), EQUAL_WEIGHTS)) == [0, 0]


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="Unknown method 'median'"):
        combine_scores(_objects([0.9], [0.4]), EQUAL_WEIGHTS, "median")
