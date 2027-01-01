"""The config of the ``aggregator`` step, which keeps one object per tree."""

from typing import Literal

from pydantic import Field, field_validator

from canopyrs1.config_definitions.base import BaseConfig

# The scores that models give to the objects. They are names of columns (see Col).
ScoreName = Literal["detector_score", "segmenter_score", "classifier_score"]


class AggregatorConfig(BaseConfig):
    """The ``aggregator`` step: how to keep the best object where several overlap (see
    ``aggregate``)."""

    scores_weights: dict[ScoreName, float] = {"detector_score": 0.5, "segmenter_score": 0.5}
    """The weight of each model's score in the score the objects are ranked by. Only their
    proportions matter, and a score that isn't listed doesn't count."""

    scores_weighting_method: Literal[
        "weighted_arithmetic_mean", "weighted_geometric_mean", "weighted_harmonic_mean"
    ] = "weighted_geometric_mean"
    """The kind of mean. With the geometric and harmonic ones, one bad score is enough to give a bad
    mean."""

    score_threshold: float = Field(0.2, ge=0, le=1)
    """Leave out the objects with a mean score below it."""

    edge_band_buffer_percentage: float = Field(0.05, ge=0, lt=0.5)
    """Leave out the objects near the edges of their tile, where trees are often cut: 0.05 is a band
    of 5% of the tile's size along each edge."""

    nms_algorithm: Literal["iou", "ioa-disambiguate"] = "iou"
    """What to do with an object that overlaps a better one. "iou" removes it if they overlap too
    much. "ioa-disambiguate" does too, and otherwise cuts it so that none overlap."""

    nms_threshold: float = Field(0.5, ge=0, le=1)
    """How much overlap is too much: the IoU with "iou", and the share of the object that is covered
    with "ioa-disambiguate"."""

    best_geom_keep_area_ratio: float = Field(0.5, ge=0, le=1)
    """Only for "ioa-disambiguate": when a cut splits an object, its largest part is kept if it is
    more than this share of what is left. Otherwise the object is removed."""

    @field_validator("scores_weights")
    @classmethod
    def _check_weights(cls, weights: dict[str, float]) -> dict[str, float]:
        has_negative = any(weight < 0 for weight in weights.values())
        has_positive = any(weight > 0 for weight in weights.values())
        if has_negative or not has_positive:
            raise ValueError("weights can't be negative, and one must be above 0")
        return weights
