"""object_crops gives the crops geodataset's RasterPolygonTilerizer gives for labels over a raster:
the same squares, in the same order, with the same georeferencing, and the same labels left out
for being too far outside the raster."""

import os
from contextlib import redirect_stdout

import geopandas as gpd
import pytest
import rasterio
from shapely.geometry import Point, box

from geodataset.tilerize import RasterPolygonTilerizer

from canopyrs1.core.constants import Col
from canopyrs1.core.tables.imagery import Sources
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.crops import object_crops

CROPS = [
    dict(tile_size=256),
    dict(tile_size=128, ground_resolution=0.1),
    dict(tile_size=200, scale_factor=0.5),
    dict(tile_size=None, variable_size=True, pixel_buffer=7),
    dict(tile_size=96, variable_size=True, pixel_buffer=7, min_tile_size=40),
    dict(tile_size=None, variable_size=True, pixel_buffer=3, ground_resolution=0.1),
]


def _labels(raster_path):
    """Return three round labels inside the raster, and a box a quarter inside its left edge, in
    the raster's CRS."""
    with rasterio.open(raster_path) as src:
        left, bottom, right, top = src.bounds
        crs = src.crs
    width, height = right - left, top - bottom
    rounds = [(0.31, 0.42, 0.03), (0.57, 0.63, 0.05), (0.83, 0.21, 0.02)]
    shapes = [Point(left + x * width, bottom + y * height).buffer(r * width) for x, y, r in rounds]
    shapes.append(
        box(left - 0.03 * width, bottom + 0.5 * height, left + 0.01 * width, bottom + 0.55 * height)
    )
    return gpd.GeoDataFrame({"geometry": shapes}, crs=crs)


def _geodataset_crops(raster_path, labels, tmp_path, crop):
    """Return the georeferencing of geodataset's crops for ``crop``, one dict per label kept. It
    leaves out the labels less than half inside the raster."""
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        tilerizer = RasterPolygonTilerizer(
            raster_path=raster_path,
            labels_path=None,
            labels_gdf=labels.copy(),
            output_path=tmp_path / "geodataset",
            tile_size=crop["tile_size"],
            use_variable_tile_size=crop.get("variable_size", False),
            variable_tile_size_pixel_buffer=crop.get("pixel_buffer"),
            min_tile_size=crop.get("min_tile_size"),
            ground_resolution=crop.get("ground_resolution"),
            scale_factor=crop.get("scale_factor"),
            min_intersection_ratio=0.5,
            temp_dir=tmp_path,
        )
        return list(tilerizer.generate_tiles_gdf()["tile_metadata"])


@pytest.mark.parametrize("crop", CROPS)
def test_same_crops_as_geodataset_on_the_real_crop(crop, real_raster, tmp_path):
    labels = _labels(real_raster)
    old = _geodataset_crops(real_raster, labels, tmp_path, crop)
    objects = Objects.from_file(labels, parent_imagery=Sources.from_paths(real_raster))
    crops, cropped_objects = object_crops(objects, min_intersection_ratio=0.5, **crop)
    # The box a quarter inside the raster is left out by both.
    assert len(crops) == len(old) == 3
    assert list(cropped_objects.df[Col.PARENT_OBJECT_ID]) == [0, 1, 2]
    for metadata, georef in zip(old, crops.df[Col.GEOREF]):
        assert (georef["width"], georef["height"]) == (metadata["width"], metadata["height"])
        assert georef["transform"] == pytest.approx(list(metadata["transform"])[:6], abs=1e-6)
        assert georef["crs"] == metadata["crs"].to_string()
