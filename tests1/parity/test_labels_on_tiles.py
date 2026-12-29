"""labels_on_tiles gives the labels geodataset's LabeledRasterTilerizer gives on the real crop cut
into AOIs in several ways: the same pieces, on the same tiles, in the same AOIs. geodataset checked
min_intersection_ratio for the tile, then for the AOI within the tile, so it also kept labels cut by
both with less than that ratio left: these are left out of the comparison."""

import os
import warnings
from contextlib import redirect_stdout

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from geodataset.aoi import AOIFromPackageConfig
from geodataset.tilerize import LabeledRasterTilerizer

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import crs_to_pixel, get_footprint
from canopyrs1.core.tables.imagery import Sources
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.core.tiling.labels import labels_on_tiles
from tests1.parity.test_aoi_assignment import LAYOUTS, _aoi_files


def _labels(georef):
    """Return 200 labels at random places over the raster, half of them round, half boxes."""
    minx, miny, maxx, maxy = get_footprint(georef).bounds
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(minx, maxx, 200), rng.uniform(miny, maxy, 200)
    sizes = rng.uniform(0.005, 0.05, 200) * (maxx - minx)
    shapes = [Point(x, y).buffer(r) for x, y, r in zip(xs[:100], ys[:100], sizes[:100])]
    shapes += [box(x - r, y - r, x + r, y + r) for x, y, r in zip(xs, ys, sizes)][100:]
    return gpd.GeoDataFrame({"geometry": shapes}, crs=georef["crs"])


def _sorted_pieces(geometries):
    """Return the bounds and area of each of ``geometries``, in pixels, sorted."""
    rows = np.array([[*g.bounds, g.area] for g in geometries])
    return rows[np.lexsort(np.round(rows, 2).T)]


@pytest.mark.parametrize("ratio", [0.4, 0.9])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_same_labels_as_geodataset(layout, ratio, real_raster, tmp_path):
    sources = Sources.from_paths(real_raster)
    raster = sources.df[Col.GEOREF][0]
    labels = _labels(raster)
    labels["number"] = range(len(labels))
    paths = _aoi_files(layout, raster, tmp_path)

    # geodataset
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        tilerizer = LabeledRasterTilerizer(
            raster_path=real_raster,
            labels_path=None,
            labels_gdf=labels.copy(),
            output_path=tmp_path / "geodataset",
            tile_size=256,
            tile_overlap=0.25,
            aois_config=AOIFromPackageConfig(dict(paths)),
            ignore_black_white_alpha_tiles_threshold=1.0,
            min_intersection_ratio=ratio,
            temp_dir=tmp_path,
        )
        tilerizer._generate_aois_tiles()
        old_tiles, old_labels = tilerizer._get_tiles_and_labels_per_aoi()
    pixel_area = abs(raster["transform"][0] * raster["transform"][4])
    label_areas = labels.area.to_numpy() / pixel_area
    old = {}
    for aoi, aoi_tiles in old_tiles.items():
        for tile, on_tile in zip(aoi_tiles, old_labels[aoi]):
            enough = on_tile.area > ratio * label_areas[on_tile["number"].astype(int)]
            if enough.any():
                old[(aoi, tile.col, tile.row)] = on_tile.geometry[enough].to_list()

    # canopyrs1
    tiles = grid_tiles(sources, tile_size=256, tile_overlap=0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the overlapping layout
        tiles = assign_to_aois(tiles, load_aois(paths, tiles.df.crs))
    objects = labels_on_tiles(Objects.from_file(labels), tiles, min_intersection_ratio=ratio)
    in_pixels = objects.get_geometry_in_tile_coords(tiles, pixels=True)
    tile_rows = tiles.df.set_index(Col.TILE_ID)
    new = {}
    for tile_id, geometry in zip(objects.df[Col.TILE_ID], in_pixels):
        a, b, c, d, e, f = tile_rows[Col.GEOREF].loc[tile_id]["transform"]
        corner = crs_to_pixel(Point(c, f), raster)
        key = (tile_rows[Col.AOI].loc[tile_id], round(corner.x), round(corner.y))
        new.setdefault(key, []).append(geometry)

    assert set(new) == set(old)
    for key, pieces in new.items():
        assert len(pieces) == len(old[key]), key
        np.testing.assert_allclose(_sorted_pieces(pieces), _sorted_pieces(old[key]), atol=1e-3)
