"""The score the aggregation ranks objects by: the mean of their models' scores."""

import pandas as pd

from canopyrs1.core.tables.objects import Objects

ARITHMETIC_MEAN = "weighted_arithmetic_mean"
GEOMETRIC_MEAN = "weighted_geometric_mean"
HARMONIC_MEAN = "weighted_harmonic_mean"
WEIGHTING_METHODS = (ARITHMETIC_MEAN, GEOMETRIC_MEAN, HARMONIC_MEAN)


def combine_scores(
    objects: Objects,
    weights: dict[str, float],
    method: str = GEOMETRIC_MEAN,
) -> pd.Series:
    """Return one score per object: the weighted mean of its models' scores. A score that some
    objects don't have counts as 0 for them.

    - ``weights``: the weight of each score column, by Col name: ``{Col.DETECTOR_SCORE: 2,
      Col.SEGMENTER_SCORE: 1}``. Only their proportions matter. A column with a weight of 0 is
      ignored.
    - ``method``: the kind of mean, one of WEIGHTING_METHODS. With the geometric and harmonic
      means, one bad score is enough to give a bad mean.

    Raises a ValueError if a weight is negative, if no weight is above 0, if no object has a score
    in a weighted column, or if ``method`` is unknown."""
    # check the method and the weights
    if method not in WEIGHTING_METHODS:
        raise ValueError(f"Unknown method {method!r}, expected one of {WEIGHTING_METHODS}")
    weights = pd.Series(weights, dtype=float)
    if (weights < 0).any() or weights.sum() == 0:
        raise ValueError(f"Weights can't be negative, and one must be above 0: got {dict(weights)}")
    weights = weights[weights > 0]
    missing_columns = [column for column in weights.index if not objects.has_column(column)]
    if missing_columns:
        raise ValueError(f"None of the objects has a score in the columns {missing_columns}")

    # make the weights sum to 1, and compute the mean
    weights = weights / weights.sum()
    scores = objects.df[list(weights.index)].astype(float).fillna(0)
    if method == ARITHMETIC_MEAN:
        return (scores * weights).sum(axis=1)
    if method == GEOMETRIC_MEAN:
        return (scores**weights).prod(axis=1)
    scores = scores + 1e-12  # the harmonic mean divides by the scores, which can be 0
    return 1 / (weights / scores).sum(axis=1)
