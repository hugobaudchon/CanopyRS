"""aggregate gives the objects of geodataset's Aggregator, with the same shapes and scores, on
random polygons found on overlapping tiles, some of them invalid."""

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from geodataset.aggregator import Aggregator

from canopyrs1.core.aggregation.aggregate import NMS_ALGORITHMS, aggregate
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects
from tests1.conftest import make_georef

WEIGHTS = {Col.DETECTOR_SCORE: 0.25, Col.SEGMENTER_SCORE: 0.75}


def _tiles():
    """Return 4 tiles of 64 x 64 m, each overlapping half of the one before."""
    return Tiles.build(georef=[make_georef(x0=32 * i, y0=64) for i in range(4)])


def _objects(tiles, n=500):
    """Return ``n`` random circles on ``tiles``, the first 30 replaced by outlines that cross
    themselves."""
    rng = np.random.default_rng(0)
    tile_id = rng.integers(0, len(tiles), n)
    x = 32 * tile_id + rng.uniform(4, 60, n)
    y = rng.uniform(4, 60, n)
    radius = rng.uniform(2, 6, n)
    geometry = shapely.buffer(shapely.points(x, y), radius)
    for i in range(30):
        left, right = x[i] - radius[i], x[i] + radius[i]
        bottom, top = y[i] - radius[i], y[i] + radius[i]
        geometry[i] = Polygon([(left, bottom), (right, top), (right, bottom), (left, top)])
    return Objects.build(
        geometry=geometry,
        geom_kind=GeomKind.MASK,
        crs=tiles.df.crs,
        tile_id=tile_id,
        columns={
            Col.DETECTOR_SCORE: rng.uniform(0, 1, n),
            Col.SEGMENTER_SCORE: rng.uniform(0, 1, n),
        },
    )


@pytest.mark.parametrize("nms_threshold", [0.3, 0.7])
@pytest.mark.parametrize("nms_algorithm", NMS_ALGORITHMS)
def test_same_objects_as_geodataset(nms_algorithm, nms_threshold, tmp_path):
    tiles = _tiles()
    objects = _objects(tiles)
    old = Aggregator(
        output_path=tmp_path / "geodataset.gpkg",
        polygons_gdf=objects.df.copy(),
        scores_names=list(WEIGHTS),
        other_attributes_names=[],
        scores_weights=list(WEIGHTS.values()),
        tiles_extent_gdf=tiles.df[[Col.TILE_ID, Col.GEOMETRY]],
        tile_ids_to_path={tile_id: f"{tile_id}.tif" for tile_id in tiles.df[Col.TILE_ID]},
        score_threshold=0.2,
        nms_algorithm=nms_algorithm,
        nms_threshold=nms_threshold,
        edge_band_buffer_percentage=0.05,
    ).polygons_gdf
    new = aggregate(
        objects,
        tiles,
        score_weights=WEIGHTS,
        score_threshold=0.2,
        nms_algorithm=nms_algorithm,
        nms_threshold=nms_threshold,
        edge_margin=0.05,
    ).df

    assert 0 < len(new) < len(objects)
    assert list(new[Col.OBJECT_ID]) == list(old[Col.OBJECT_ID])
    np.testing.assert_allclose(new[Col.AGGREGATOR_SCORE], old["aggregator_score"], atol=1e-12)
    differences = shapely.symmetric_difference(new.geometry.to_numpy(), old.geometry.to_numpy())
    assert shapely.area(differences).max() < 1e-6
