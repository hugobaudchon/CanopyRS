"""The NMS functions keep the objects geodataset's Aggregator keeps, with the same shapes, on random
polygons."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from geodataset.aggregator import Aggregator

from canopyrs1.core.aggregation.nms import nms_iou, nms_ioa_disambiguate
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.objects import Objects


def _random_objects(n=500):
    """Return ``n`` circles in a small area, each overlapping many others, with different scores
    (geodataset has no rule for equal ones)."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 60, (2, n))
    return Objects.build(
        geometry=shapely.buffer(shapely.points(x, y), rng.uniform(4, 12, n)),
        geom_kind=GeomKind.MASK,
        crs="EPSG:32618",
        columns={Col.AGGREGATOR_SCORE: rng.permutation(n) / n},
    )


@pytest.mark.parametrize("threshold", [0.1, 0.3, 0.5, 0.8])
def test_same_objects_as_geodataset_with_iou(threshold):
    objects = _random_objects()
    old = SimpleNamespace(
        polygons_gdf=objects.df.copy(),
        nms_threshold=threshold,
        _calculate_iou_for_geometry=Aggregator._calculate_iou_for_geometry,
    )
    Aggregator._apply_iou_nms_algorithm(old)
    new = nms_iou(objects, threshold)
    assert 0 < len(new) < len(objects)
    assert list(new.df[Col.OBJECT_ID]) == list(old.polygons_gdf[Col.OBJECT_ID])


@pytest.mark.parametrize("threshold, min_part_ratio", [(0.3, 0.5), (0.5, 0.9), (0.8, 0.5)])
def test_same_objects_as_geodataset_with_ioa(threshold, min_part_ratio):
    objects = _random_objects()
    old = SimpleNamespace(
        polygons_gdf=objects.df.copy(),
        nms_threshold=threshold,
        best_geom_keep_area_ratio=min_part_ratio,
        _check_remove_bad_geometries=Aggregator._check_remove_bad_geometries,
    )
    Aggregator._apply_ioa_disambiguate_nms_algorithm(old)
    new = nms_ioa_disambiguate(objects, threshold, min_part_ratio)
    assert 0 < len(new) < len(objects)
    assert list(new.df[Col.OBJECT_ID]) == list(old.polygons_gdf[Col.OBJECT_ID])
    differences = shapely.symmetric_difference(
        new.df.geometry.to_numpy(), old.polygons_gdf.geometry.to_numpy()
    )
    assert shapely.area(differences).max() < 1e-6
