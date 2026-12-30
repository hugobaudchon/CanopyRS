"""aggregate gives the objects of geodataset's Aggregator, with the same shapes and scores, on
random polygons found on overlapping tiles: some of them invalid, or read from a COCO file."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from geodataset.aggregator import Aggregator

from canopyrs1.core.aggregation.aggregate import NMS_ALGORITHMS, aggregate
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.io.coco import read_coco, write_coco
from canopyrs1.core.io.gpkg import write_gpkg
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.core.tiling.write_tiles import write_tiles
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


def _write_tiles_and_coco(raster, folder, n=1500):
    """Cut ``raster`` into overlapping tiles written in ``folder``, with a COCO file of ``n`` random
    circles found on them, and return the COCO file's path."""
    tiles = grid_tiles(Sources.from_paths(raster), tile_size=128, tile_overlap=0.5)
    tiles = write_tiles(tiles, folder)
    rng = np.random.default_rng(0)
    tile_id = rng.integers(0, len(tiles), n)
    corners = tiles.df.geometry.bounds.iloc[tile_id]
    x = corners["minx"].to_numpy() + rng.uniform(10, 118, n)
    y = corners["miny"].to_numpy() + rng.uniform(10, 118, n)
    objects = Objects.build(
        geometry=shapely.buffer(shapely.points(x, y), rng.uniform(4, 10, n)),
        geom_kind=GeomKind.MASK,
        crs=tiles.df.crs,
        tile_id=tile_id,
        columns={
            Col.DETECTOR_SCORE: rng.uniform(0, 1, n),
            Col.SEGMENTER_SCORE: rng.uniform(0, 1, n),
        },
    )
    return write_coco(objects, tiles, folder / "found.json", attribute_columns=list(WEIGHTS))


def test_same_geopackage_as_geodataset_from_a_coco_file(rgb_raster, tmp_path):
    folder = tmp_path / "tiles"
    coco_path = _write_tiles_and_coco(rgb_raster, folder)
    Aggregator.from_coco(
        polygon_type="segmentation",
        output_path=tmp_path / "old.gpkg",
        tiles_folder_path=folder,
        coco_json_path=coco_path,
        scores_names=list(WEIGHTS),
        other_attributes_names=[],
        scores_weights=list(WEIGHTS.values()),
        score_threshold=0.2,
        nms_threshold=0.5,
    )
    tiles, objects = read_coco(coco_path)
    left = aggregate(objects, tiles, score_weights=WEIGHTS)
    write_gpkg(left.df, tmp_path / "new.gpkg")

    # geodataset groups the objects by tile: put both files in the order of the scores
    old = gpd.read_file(tmp_path / "old.gpkg").sort_values(Col.AGGREGATOR_SCORE)
    new = gpd.read_file(tmp_path / "new.gpkg").sort_values(Col.AGGREGATOR_SCORE)
    assert 0 < len(new) < len(objects) and len(new) == len(old)
    assert new.crs == old.crs
    np.testing.assert_allclose(new[Col.AGGREGATOR_SCORE], old[Col.AGGREGATOR_SCORE], atol=1e-12)
    differences = shapely.symmetric_difference(new.geometry.to_numpy(), old.geometry.to_numpy())
    assert shapely.area(differences).max() < 1e-6

    # the objects left can also be written to a COCO file
    left_path = write_coco(
        left, tiles, folder / "left.json", attribute_columns=[Col.AGGREGATOR_SCORE]
    )
    _, read_back = read_coco(left_path)
    assert list(read_back.df[Col.AGGREGATOR_SCORE]) == list(left.df[Col.AGGREGATOR_SCORE])
