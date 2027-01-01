from typing import get_args

import pytest
from pydantic import ValidationError

from canopyrs1.config_definitions.aggregator import AggregatorConfig, ScoreName
from canopyrs1.core.aggregation.aggregate import NMS_ALGORITHMS
from canopyrs1.core.aggregation.scores import WEIGHTING_METHODS
from canopyrs1.core.constants import Col


def test_the_settings_of_a_preset():
    config = AggregatorConfig(
        nms_algorithm="ioa-disambiguate",
        score_threshold=0.05,
        nms_threshold=0.3,
        edge_band_buffer_percentage=0.03,
        scores_weights={"detector_score": 0.5, "segmenter_score": 0.5},
        scores_weighting_method="weighted_geometric_mean",
    )
    assert config.scores_weights == {Col.DETECTOR_SCORE: 0.5, Col.SEGMENTER_SCORE: 0.5}


def test_the_weights_given_replace_the_default_ones():
    config = AggregatorConfig(scores_weights={"detector_score": 1.0})
    assert config.scores_weights == {Col.DETECTOR_SCORE: 1.0}


def test_the_choices_are_those_of_the_aggregation():
    fields = AggregatorConfig.model_fields
    assert get_args(fields["nms_algorithm"].annotation) == NMS_ALGORITHMS
    assert get_args(fields["scores_weighting_method"].annotation) == WEIGHTING_METHODS
    score_columns = (Col.DETECTOR_SCORE, Col.SEGMENTER_SCORE, Col.CLASSIFIER_SCORE)
    assert get_args(ScoreName) == score_columns


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"scores_weights": {"detector_scores": 1.0}}, "detector_scores"),
        ({"scores_weights": {"detector_score": -1.0, "segmenter_score": 2.0}}, "negative"),
        ({"scores_weights": {"detector_score": 0.0}}, "one must be above 0"),
        ({"scores_weights": {}}, "one must be above 0"),
        ({"scores_weighting_method": "mean"}, "scores_weighting_method"),
        ({"nms_algorithm": "soft"}, "nms_algorithm"),
        ({"nms_threshold": 70}, "nms_threshold"),
        ({"score_threshold": -0.1}, "score_threshold"),
        ({"edge_band_buffer_percentage": 0.5}, "edge_band_buffer_percentage"),
        ({"best_geom_keep_area_ratio": 2}, "best_geom_keep_area_ratio"),
        ({"detector_score_weight": 1.0}, "unknown settings: detector_score_weight"),
    ],
)
def test_wrong_settings(settings, message):
    with pytest.raises(ValidationError, match=message):
        AggregatorConfig(**settings)
