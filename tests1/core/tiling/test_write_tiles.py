import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from shapely.geometry import box

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.core.tiling.write_tiles import write_tiles

# rgb_raster: 256 x 256 pixels of 1 m, covering x and y from 0 to 256 in UTM 18N. Cut in tiles of
# 128 pixels, it gives tiles 0 and 1 on the first row, and 2 and 3 on the second.

SKIP_HALF_EMPTY = {"ignore_black_white_alpha_tiles_threshold": 0.5}


def _tiles(raster, **grid):
    return grid_tiles(Sources.from_paths(raster), **{"tile_size": 128, **grid})


def _write_raster(path, pixels, gsd=1.0, **options):
    """Write ``pixels`` over the same corner as rgb_raster, and return its path."""
    count, height, width = pixels.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=pixels.dtype,
        crs="EPSG:32618",
        transform=from_origin(0, 256, gsd, gsd),
        **options,
    ) as dst:
        dst.write(pixels)
    return path


def _read(path):
    with rasterio.open(path) as src:
        return src.read()


# =============================================================================
# The files
# =============================================================================


def test_each_file_holds_the_pixels_of_its_tile(rgb_raster, tmp_path):
    written = write_tiles(_tiles(rgb_raster), tmp_path / "new" / "tiles")
    source = _read(rgb_raster)
    assert len(written) == 4
    np.testing.assert_array_equal(_read(written.df[Col.PATH][1]), source[:, :128, 128:])
    np.testing.assert_array_equal(_read(written.df[Col.PATH][2]), source[:, 128:, :128])
    with rasterio.open(written.df[Col.PATH][1]) as src:
        assert src.crs == "EPSG:32618"
        assert list(src.transform)[:6] == [1, 0, 128, 0, -1, 256]
        assert src.colorinterp == (ColorInterp.red, ColorInterp.green, ColorInterp.blue)


def test_the_file_names(rgb_raster, tmp_path):
    written = write_tiles(_tiles(rgb_raster), tmp_path / "tiles")
    names = sorted(path.name for path in (tmp_path / "tiles").iterdir())
    assert names == [
        "rgb_tile_noaoi_sf1p0_0_0_128_128_0.tif",
        "rgb_tile_noaoi_sf1p0_0_128_128_128_2.tif",
        "rgb_tile_noaoi_sf1p0_128_0_128_128_1.tif",
        "rgb_tile_noaoi_sf1p0_128_128_128_128_3.tif",
    ]
    assert written.df[Col.PATH][1] == str(tmp_path / "tiles" / names[2])


def test_the_tiles_returned_keep_their_columns(rgb_raster, tmp_path):
    tiles = _tiles(rgb_raster)
    written = write_tiles(tiles, tmp_path / "tiles")
    assert type(written) is Tiles
    assert list(written.df[Col.TILE_ID]) == [0, 1, 2, 3]
    assert list(written.df[Col.SOURCE_PATH]) == [str(rgb_raster)] * 4
    assert list(written.df[Col.GEOREF]) == list(tiles.df[Col.GEOREF])
    assert tiles.df[Col.PATH].isna().all()  # the tiles given are left as they were
    # Read again from disk, they are the same images.
    from_disk = Tiles.from_paths(list(written.df[Col.PATH]))
    assert list(from_disk.df[Col.GEOREF]) == list(tiles.df[Col.GEOREF])


def test_a_ground_resolution(rgb_raster, tmp_path):
    tiles = _tiles(rgb_raster, tile_size=64, ground_resolution=2.0)
    written = write_tiles(tiles, tmp_path / "tiles", ground_resolution=2.0)
    assert written.df[Col.PATH][1].endswith("rgb_tile_noaoi_gr2p0_64_0_64_64_1.tif")
    assert _read(written.df[Col.PATH][1]).shape == (3, 64, 64)


def test_a_raster_moved_to_utm(unprojected_raster, tmp_path):
    tiles = _tiles(unprojected_raster, ground_resolution=1.0)
    written = write_tiles(tiles, tmp_path / "tiles", ground_resolution=1.0)
    assert written.df[Col.PATH][0].endswith("unprojected_tile_noaoi_gr1p0_0_0_128_128_0.tif")
    with rasterio.open(written.df[Col.PATH][0]) as src:
        assert src.crs == "EPSG:32618"


# =============================================================================
# Pixels outside the AOI, and tiles skipped
# =============================================================================


def test_pixels_outside_the_aoi_are_black(rgb_raster, tmp_path):
    tiles = _tiles(rgb_raster)
    aoi = gpd.GeoDataFrame(geometry=[box(0, 128, 100, 256)], crs="EPSG:32618")
    tiles = assign_to_aois(tiles, load_aois({"train": aoi}, tiles.df.crs))
    written = write_tiles(tiles, tmp_path / "tiles")
    assert len(written) == 1
    assert written.df[Col.PATH][0].endswith("rgb_tile_train_sf1p0_0_0_128_128_0.tif")
    pixels = _read(written.df[Col.PATH][0])
    np.testing.assert_array_equal(pixels[:, :, :100], _read(rgb_raster)[:, :128, :100])
    assert (pixels[:, :, 100:] == 0).all()


def test_empty_tiles_are_skipped(rgba_raster, tmp_path):
    # The left half is transparent: tiles 0 and 2.
    tiles = _tiles(rgba_raster, skip_conditions=SKIP_HALF_EMPTY)
    written = write_tiles(tiles, tmp_path / "tiles")
    assert list(written.df[Col.TILE_ID]) == [1, 3]
    # The tiles written are checked: they have no conditions left.
    assert written.df[Col.SKIP_CONDITIONS].isna().all()
    assert len(list((tmp_path / "tiles").iterdir())) == 2
    # The files keep the alpha band.
    with rasterio.open(written.df[Col.PATH][0]) as src:
        assert src.count == 4 and src.colorinterp[3] == ColorInterp.alpha


def test_no_tile_is_skipped_by_default(rgba_raster, tmp_path):
    assert len(write_tiles(_tiles(rgba_raster), tmp_path / "tiles")) == 4


def test_the_pixels_outside_the_aoi_count_as_empty(rgb_raster, tmp_path):
    tiles = _tiles(rgb_raster, skip_conditions=SKIP_HALF_EMPTY)
    aoi = gpd.GeoDataFrame(geometry=[box(0, 128, 50, 256)], crs="EPSG:32618")  # 39% of tile 0
    tiles = assign_to_aois(tiles, load_aois({"train": aoi}, tiles.df.crs))
    written = write_tiles(tiles, tmp_path / "tiles")
    assert len(written) == 0


# =============================================================================
# Other dtypes
# =============================================================================


def test_pixels_converted_to_uint8(tmp_path):
    pixels = np.full((3, 256, 256), 25600, dtype=np.uint16)
    raster = _write_raster(tmp_path / "deep.tif", pixels, nodata=65535)
    kept = write_tiles(_tiles(raster), tmp_path / "uint16")
    assert (_read(kept.df[Col.PATH][0]) == 25600).all()
    converted = write_tiles(_tiles(raster), tmp_path / "uint8", as_uint8=True)
    assert (_read(converted.df[Col.PATH][0]) == 100).all()  # divided by 256
    # The table says what the file holds.
    georef = converted.df[Col.GEOREF][0]
    assert georef["dtype"] == "uint8" and georef["nodata"] is None


# =============================================================================
# Several sources
# =============================================================================


def test_a_tile_on_two_sources_has_two_files(rgb_raster, tmp_path):
    empty = np.zeros((3, 128, 128), dtype=np.uint8)
    later = _write_raster(tmp_path / "later.tif", empty, gsd=2.0)
    sources = Sources.from_paths([rgb_raster, later], timestamp=[2024, 2025])
    tiles = grid_tiles(sources, tile_size=128)
    written = write_tiles(tiles, tmp_path / "all")
    assert list(written.df[Col.TILE_ID]) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert written.df[Col.PATH][2].endswith("rgb_tile_noaoi_sf1p0_128_0_128_128_1.tif")
    assert written.df[Col.PATH][3].endswith("later_tile_noaoi_sf1p0_64_0_64_64_1.tif")
    # Only the empty date is skipped: the tiles stay, on the other one.
    tiles = grid_tiles(sources, tile_size=128, skip_conditions=SKIP_HALF_EMPTY)
    kept = write_tiles(tiles, tmp_path / "kept")
    assert list(kept.df[Col.TILE_ID]) == [0, 1, 2, 3]
    assert list(kept.df[Col.TIMESTAMP]) == [2024] * 4


def test_sources_with_the_same_file_name(rgb_raster, tmp_path):
    (tmp_path / "later").mkdir()
    later = _write_raster(tmp_path / "later" / "rgb.tif", _read(rgb_raster))
    sources = Sources.from_paths([rgb_raster, later], timestamp=[2024, 2025])
    with pytest.raises(ValueError, match="written to the same file"):
        write_tiles(grid_tiles(sources, tile_size=128), tmp_path / "tiles")


# =============================================================================
# What can't be written
# =============================================================================


def test_no_tiles(tmp_path):
    assert len(write_tiles(Tiles.build(georef=[]), tmp_path / "tiles")) == 0


def test_tiles_without_a_source(rgb_raster, tmp_path):
    with pytest.raises(ValueError, match="some have no source_path"):
        write_tiles(Tiles.from_paths(rgb_raster), tmp_path / "tiles")


def test_another_resolution_than_the_tiles(rgb_raster, tmp_path):
    tiles = _tiles(rgb_raster, ground_resolution=2.0)
    with pytest.raises(ValueError, match="aren't of the resolution given"):
        write_tiles(tiles, tmp_path / "tiles")
