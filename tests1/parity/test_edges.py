"""drop_edge_objects keeps the objects geodataset's Aggregator keeps, on random objects and square
tiles. On other tiles geodataset uses the tile's width for its height too."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from geodataset.aggregator import Aggregator

from canopyrs1.core.aggregation.edges import drop_edge_objects
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects
from tests1.conftest import make_georef


def _tiles():
    """Return 4 tiles of 64 x 64 m, each overlapping half of the one before."""
    return Tiles.build(georef=[make_georef(x0=32 * i, y0=64) for i in range(4)])


def _objects(tiles, n=500):
    """Return ``n`` random boxes of 10 x 10 m, each inside its tile."""
    rng = np.random.default_rng(0)
    tile_id = rng.integers(0, len(tiles), n)
    x = 32 * tile_id + rng.uniform(0, 54, n)
    y = rng.uniform(0, 54, n)
    return Objects.build(
        geometry=shapely.box(x, y, x + 10, y + 10),
        geom_kind=GeomKind.BOX,
        crs=tiles.df.crs,
        tile_id=tile_id,
    )


@pytest.mark.parametrize("margin", [0.03, 0.05, 0.2])
def test_same_objects_as_geodataset(margin):
    tiles = _tiles()
    objects = _objects(tiles)
    old = SimpleNamespace(
        polygons_gdf=objects.df.copy(),
        tiles_extent_gdf=tiles.df[[Col.TILE_ID, Col.GEOMETRY]],
    )
    Aggregator._filter_edge_polygons(old, margin)
    new = drop_edge_objects(objects, tiles, margin)
    assert 0 < len(new) < len(objects)
    assert list(new.df[Col.OBJECT_ID]) == list(old.polygons_gdf[Col.OBJECT_ID])
