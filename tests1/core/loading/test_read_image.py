import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col
from canopyrs1.core.loading.read_image import read_image
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tiling.grid import grid_tiles

# The rasters are 256 x 256 pixels of 1 m, covering x and y from 0 to 256. Cut in tiles of 128
# pixels, they give tiles 0 and 1 on the first row. The left half of rgba_raster is transparent.

SKIP_HALF_EMPTY = {"ignore_black_white_alpha_tiles_threshold": 0.5}


def _tiles(raster, bands=(1, 2, 3), skip_conditions=None):
    sources = Sources.from_paths(raster, bands=bands)
    return grid_tiles(sources, tile_size=128, skip_conditions=skip_conditions)


def _read(raster, tiles, row, **options):
    with rasterio.open(raster) as src:
        return read_image(src, tiles.df.iloc[row], tiles.df.crs, **options)


def _source_pixels(raster):
    with rasterio.open(raster) as src:
        return src.read()


def test_the_pixels_of_a_tile(rgb_raster):
    pixels = _read(rgb_raster, _tiles(rgb_raster), row=1)
    np.testing.assert_array_equal(pixels, _source_pixels(rgb_raster)[:, :128, 128:])


def test_only_the_tile_s_bands_are_returned_in_their_order(rgba_raster):
    source = _source_pixels(rgba_raster)[:, :128, 128:]
    tiles = _tiles(rgba_raster, bands=(3, 1))
    np.testing.assert_array_equal(_read(rgba_raster, tiles, row=1), source[[2, 0]])
    # The alpha band is read to skip empty tiles, but not returned.
    tiles = _tiles(rgba_raster, bands=(3, 1), skip_conditions=SKIP_HALF_EMPTY)
    np.testing.assert_array_equal(_read(rgba_raster, tiles, row=1), source[[2, 0]])


def test_all_the_bands_of_the_file(rgba_raster):
    source = _source_pixels(rgba_raster)[:, :128, 128:]
    pixels = _read(rgba_raster, _tiles(rgba_raster, bands=(3, 1)), row=1, all_bands=True)
    np.testing.assert_array_equal(pixels, source)


def test_pixels_outside_the_aoi_are_black(rgb_raster):
    tiles = _tiles(rgb_raster)
    aoi = gpd.GeoDataFrame(geometry=[box(0, 128, 100, 256)], crs="EPSG:32618")
    tiles = assign_to_aois(tiles, load_aois({"train": aoi}, tiles.df.crs))
    pixels = _read(rgb_raster, tiles, row=0)
    np.testing.assert_array_equal(pixels[:, :, :100], _source_pixels(rgb_raster)[:, :128, :100])
    assert (pixels[:, :, 100:] == 0).all()


@pytest.mark.parametrize("all_bands", [False, True])
def test_an_empty_tile_is_skipped_whatever_bands_are_returned(rgba_raster, all_bands):
    tiles = _tiles(rgba_raster, skip_conditions=SKIP_HALF_EMPTY)
    assert _read(rgba_raster, tiles, row=0, all_bands=all_bands) is None
    assert _read(rgba_raster, tiles, row=1, all_bands=all_bands) is not None


def test_a_transparent_tile_is_skipped_even_if_its_colours_are_not_black(rgba_raster):
    with rasterio.open(rgba_raster, "r+") as dst:
        dst.write(np.full((3, 256, 256), 120, dtype=np.uint8), [1, 2, 3])
    tiles = _tiles(rgba_raster, skip_conditions=SKIP_HALF_EMPTY)
    assert _read(rgba_raster, tiles, row=0) is None


def test_no_tile_is_skipped_without_conditions(rgba_raster):
    tiles = _tiles(rgba_raster)
    assert _read(rgba_raster, tiles, row=0) is not None
    # Nor are tiles that never had the column, such as those read from a folder.
    tiles = Tiles(tiles.df.drop(columns=Col.SKIP_CONDITIONS))
    assert _read(rgba_raster, tiles, row=0) is not None
