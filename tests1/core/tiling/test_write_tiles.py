import threading
import time
import weakref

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
from canopyrs1.core.loading import plan_reads as plan_reads_module
from canopyrs1.core.loading.plan_reads import Block, ImageToRead
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tiling import write_tiles as write_tiles_module
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.core.tiling.levels import TileLevel, grid_levels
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
    written = write_tiles(tiles, tmp_path / "tiles")
    assert written.df[Col.PATH][1].endswith("rgb_tile_noaoi_gr2p0_64_0_64_64_1.tif")
    assert _read(written.df[Col.PATH][1]).shape == (3, 64, 64)


def test_a_scale_factor(rgb_raster, tmp_path):
    written = write_tiles(_tiles(rgb_raster, tile_size=64, scale_factor=0.5), tmp_path / "tiles")
    assert written.df[Col.PATH][1].endswith("rgb_tile_noaoi_sf0p5_64_0_64_64_1.tif")


def test_a_ground_resolution_per_source(rgb_raster, tmp_path):
    later = _write_raster(tmp_path / "later.tif", _read(rgb_raster))
    sources = Sources.from_paths([rgb_raster, later], timestamp=[2024, 2025])
    tiles = grid_tiles(sources, tile_size=128, ground_resolution=[1.0, 2.0])
    written = write_tiles(tiles, tmp_path / "tiles")
    assert written.df[Col.PATH][2].endswith("rgb_tile_noaoi_gr1p0_128_0_128_128_1.tif")
    assert written.df[Col.PATH][3].endswith("later_tile_noaoi_gr2p0_64_0_64_64_1.tif")


def test_tiles_of_several_levels(rgb_raster, tmp_path):
    levels = [TileLevel(tile_size=128), TileLevel(tile_size=64, ground_resolution=2.0)]
    tiles = grid_levels(Sources.from_paths(rgb_raster), levels)
    written = write_tiles(tiles, tmp_path / "tiles")
    assert list(written.df[Col.TILE_ID]) == list(range(8))
    assert written.df[Col.PATH][1].endswith("rgb_tile_noaoi_sf1p0_128_0_128_128_1.tif")
    assert written.df[Col.PATH][5].endswith("rgb_tile_noaoi_gr2p0_64_0_64_64_5.tif")
    # Both show the same ground.
    fine, coarse = _read(written.df[Col.PATH][1]), _read(written.df[Col.PATH][5])
    assert fine.shape == (3, 128, 128) and coarse.shape == (3, 64, 64)
    assert abs(fine.mean() - coarse.mean()) < 1


def test_a_raster_moved_to_utm(unprojected_raster, tmp_path):
    tiles = _tiles(unprojected_raster, ground_resolution=1.0)
    written = write_tiles(tiles, tmp_path / "tiles")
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


def _write_four_bands(path, colours, fourth_band, is_alpha):
    """Write a raster with its left half in ``colours`` and ``fourth_band``, and its right half
    full of 120, and return its path."""
    pixels = np.full((4, 256, 256), 120, dtype=np.uint8)
    pixels[:3, :, :128] = colours
    pixels[3, :, :128] = fourth_band
    _write_raster(path, pixels)
    with rasterio.open(path, "r+") as dst:
        fourth = ColorInterp.alpha if is_alpha else ColorInterp.undefined
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, fourth]
    return path


@pytest.mark.parametrize(
    "colours, fourth_band, is_alpha",
    [
        (0, 90, False),  # black, whatever is in the infrared band
        (0, 255, True),  # black and opaque
        (90, 0, True),  # transparent
    ],
)
def test_only_the_tile_s_bands_and_alpha_decide_if_it_is_skipped(
    tmp_path, colours, fourth_band, is_alpha
):
    raster = _write_four_bands(tmp_path / "four.tif", colours, fourth_band, is_alpha)
    tiles = _tiles(raster, skip_conditions=SKIP_HALF_EMPTY)
    written = write_tiles(tiles, tmp_path / "tiles")
    assert list(written.df[Col.TILE_ID]) == [1, 3]


def test_a_tile_isn_t_skipped_for_a_band_it_doesn_t_use(tmp_path):
    # The fourth band is empty, but it isn't an alpha band.
    raster = _write_four_bands(tmp_path / "four.tif", colours=90, fourth_band=0, is_alpha=False)
    tiles = _tiles(raster, skip_conditions=SKIP_HALF_EMPTY)
    assert len(write_tiles(tiles, tmp_path / "tiles")) == 4


def test_every_band_is_written_in_the_order_of_the_source(rgba_raster, tmp_path):
    tiles = grid_tiles(Sources.from_paths(rgba_raster, bands=[3, 1]), tile_size=128)
    written = write_tiles(tiles, tmp_path / "tiles")
    np.testing.assert_array_equal(
        _read(written.df[Col.PATH][1]), _read(rgba_raster)[:, :128, 128:]
    )
    assert list(written.df[Col.BANDS]) == [[3, 1]] * 4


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
# Reading and writing at the same time
# =============================================================================


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 40)
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 40)


@pytest.mark.parametrize("n_workers", [1, 8])
def test_overlapping_tiles_read_in_blocks(rgb_raster, tmp_path, small_blocks, n_workers):
    # Tiles of 64 pixels, every 16 pixels: the last ones go past the edges, where it is black.
    tiles = _tiles(rgb_raster, tile_size=64, tile_overlap=0.75)
    written = write_tiles(tiles, tmp_path / "tiles", n_workers=n_workers)
    assert list(written.df[Col.TILE_ID]) == list(range(16 * 16))
    source = np.pad(_read(rgb_raster), ((0, 0), (0, 64), (0, 64)))
    for tile_id, path in zip(written.df[Col.TILE_ID], written.df[Col.PATH]):
        row, col = 16 * (tile_id // 16), 16 * (tile_id % 16)
        np.testing.assert_array_equal(_read(path), source[:, row : row + 64, col : col + 64])


def test_each_block_is_read_once(rgb_raster, tmp_path, small_blocks, monkeypatch):
    read_blocks = []
    read = Block.read

    def read_and_remember(block):
        read_blocks.append(block.window)
        return read(block)

    monkeypatch.setattr(Block, "read", read_and_remember)
    write_tiles(_tiles(rgb_raster, tile_size=64, tile_overlap=0.75), tmp_path / "tiles")
    # The tiles cover 304 rows, in blocks of 40.
    assert len(read_blocks) == len(set(read_blocks)) == 8


def test_tiles_already_written_are_read_from_their_source(rgb_raster, tmp_path):
    written = write_tiles(_tiles(rgb_raster), tmp_path / "first")
    for path in written.df[Col.PATH]:
        _write_raster(path, np.zeros((3, 128, 128), dtype=np.uint8))
    again = write_tiles(written, tmp_path / "second")
    np.testing.assert_array_equal(
        _read(again.df[Col.PATH][1]), _read(rgb_raster)[:, :128, 128:]
    )


def test_few_tiles_are_in_memory_when_writing_is_slow(rgb_raster, tmp_path, monkeypatch):
    arrays = []
    most_in_memory = []
    assemble = ImageToRead.assemble
    write_raster = write_tiles_module.write_raster

    def assemble_and_remember(*args):
        pixels = assemble(*args)
        arrays.append(weakref.ref(pixels))
        return pixels

    def write_slowly(*args, **options):
        time.sleep(0.005)
        most_in_memory.append(sum(array() is not None for array in arrays))
        return write_raster(*args, **options)

    monkeypatch.setattr(ImageToRead, "assemble", assemble_and_remember)
    monkeypatch.setattr(write_tiles_module, "write_raster", write_slowly)
    written = write_tiles(_tiles(rgb_raster, tile_size=16), tmp_path / "tiles", n_workers=2)
    assert len(written) == 256
    # The 16 images the loader has ahead, the 4 waiting to be written, and a few being used.
    assert max(most_in_memory) <= 24


def test_an_error_while_writing_stops_everything(rgb_raster, tmp_path, monkeypatch):
    def fail(*args, **options):
        raise OSError("the disk is full")

    monkeypatch.setattr(write_tiles_module, "write_raster", fail)
    with pytest.raises(OSError, match="the disk is full"):
        write_tiles(_tiles(rgb_raster, tile_size=16), tmp_path / "tiles")
    assert not any("ThreadPoolExecutor" in thread.name for thread in threading.enumerate())


# =============================================================================
# What can't be written
# =============================================================================


def test_no_tiles(tmp_path):
    assert len(write_tiles(Tiles.build(georef=[]), tmp_path / "tiles")) == 0


def test_tiles_without_a_source(rgb_raster, tmp_path):
    with pytest.raises(ValueError, match="some have no source_path"):
        write_tiles(Tiles.from_paths(rgb_raster), tmp_path / "tiles")


@pytest.mark.parametrize("wrong_resolution", [None, 1.0, 3.0])
def test_tiles_with_the_wrong_resolution(rgb_raster, tmp_path, wrong_resolution):
    tiles = _tiles(rgb_raster, ground_resolution=2.0)
    tiles = tiles.select(range(len(tiles)), columns={Col.GROUND_RESOLUTION: wrong_resolution})
    with pytest.raises(ValueError, match="A tile's pixels don't have the size"):
        write_tiles(tiles, tmp_path / "tiles")
