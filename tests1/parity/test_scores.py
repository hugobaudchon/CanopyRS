"""combine_scores gives the scores of geodataset's Aggregator, on random objects."""

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box

from geodataset.aggregator import Aggregator

from canopyrs1.core.aggregation.scores import WEIGHTING_METHODS, combine_scores
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.objects import Objects

WEIGHTS = {Col.DETECTOR_SCORE: 0.25, Col.SEGMENTER_SCORE: 0.75}


def _objects(n=300):
    """Return ``n`` objects with random scores, the first 20 without a segmenter score."""
    rng = np.random.default_rng(0)
    detector_score = rng.uniform(0, 1, n)
    segmenter_score = rng.uniform(0, 1, n)
    segmenter_score[:20] = np.nan
    return Objects.build(
        geometry=[box(0, 0, 1, 1)] * n,
        geom_kind=GeomKind.BOX,
        columns={Col.DETECTOR_SCORE: detector_score, Col.SEGMENTER_SCORE: segmenter_score},
    )


@pytest.mark.parametrize("method", WEIGHTING_METHODS)
def test_same_scores_as_geodataset(method):
    objects = _objects()
    old = SimpleNamespace(
        polygons_gdf=objects.df.copy(),
        scores_names=list(WEIGHTS),
        scores_weights=list(WEIGHTS.values()),
        scores_weighting_method=method,
        min_centroid_distance_weight=None,
    )
    Aggregator._prepare_scores(old)
    new = combine_scores(objects, WEIGHTS, method)
    np.testing.assert_allclose(new, old.polygons_gdf["aggregator_score"], atol=1e-12)
