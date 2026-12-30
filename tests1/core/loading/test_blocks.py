import time

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import make_georef, read_georef, window_georef
from canopyrs1.core.loading import blocks
from canopyrs1.core.loading.blocks import assemble_image, plan_reads, read_block
from canopyrs1.core.raster.read import read_window
from canopyrs1.core.tables.imagery import Crops, Sources, Tiles
from canopyrs1.core.tiling.grid import grid_tiles

# Most rasters here are 256 x 256 pixels of 1 m, covering x and y from 0 to 256, and are read in
# blocks of 100 pixels.


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(blocks, "BLOCK_SIZE", 100)


# =============================================================================
# Helpers
# =============================================================================


def _write(path, pixels, *, crs="EPSG:32618", in_strips=False, **options):
    """Write a raster of 1 m pixels, in strips or in blocks of 64 pixels, and return its path."""
    count, height, width = pixels.shape
    if not in_strips:
        options.update(tiled=True, blockxsize=64, blockysize=64)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=pixels.dtype,
        crs=crs,
        transform=from_origin(0, height, 1, 1),
        **options,
    ) as dst:
        dst.write(pixels)
    return path


def _random_pixels(count=3, size=256):
    return np.random.default_rng(1).integers(0, 256, (count, size, size), dtype=np.uint8)


@pytest.fixture
def tiled_raster(tmp_path):
    return _write(tmp_path / "tiled.tif", _random_pixels())


@pytest.fixture
def tiled_rgba_raster(tmp_path):
    path = _write(tmp_path / "tiled_rgba.tif", _random_pixels(count=4))
    with rasterio.open(path, "r+") as dst:
        rgb = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
        dst.colorinterp = [*rgb, ColorInterp.alpha]
    return path


@pytest.fixture
def huge_raster(tmp_path):
    """An empty raster of 40,000 x 40,000 pixels, which takes almost no room on the disk."""
    path = tmp_path / "huge.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40_000,
        height=40_000,
        count=3,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(0, 40_000, 1, 1),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        sparse_ok=True,
    ):
        pass
    return path


def _cut(raster, tile_size=64, tile_overlap=0.5, **options):
    return grid_tiles(
        Sources.from_paths(raster),
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        **options,
    )


def _cut_windows(raster, windows, table=Tiles):
    """Return a table of the given (col, row, width, height) windows of the raster."""
    with rasterio.open(raster) as src:
        georef = read_georef(src)
    georefs = []
    for col, row, width, height in windows:
        georefs.append(window_georef(georef, col_off=col, row_off=row, width=width, height=height))
    return table.build(georef=georefs, source_path=str(raster))


def _get_blocks(plan):
    """Return the blocks of all the images, each once, in the order they are needed."""
    return list(dict.fromkeys(block for image in plan for block in image.blocks))


def _count_pixels(block):
    return block.window.width * block.window.height


def _read(images):
    """Read each block once, and return the pixels of each image by its row number."""
    plan = plan_reads(images)
    block_pixels = {}
    for block in _get_blocks(plan):
        with rasterio.open(block.path) as src:
            block_pixels[block] = read_block(src, block)
    return {image.row: assemble_image(image, block_pixels) for image in plan}


def _read_one_by_one(images):
    """Return the pixels of each image, read on its own, by its row number."""
    pixels = {}
    for row, image in images.df.iterrows():
        with rasterio.open(images.get_disk_paths()[row]) as src:
            pixels[row] = read_window(src, image[Col.GEOREF], image[Col.BANDS])
    return pixels


def _check_same_as_one_by_one(images):
    pixels, expected = _read(images), _read_one_by_one(images)
    assert sorted(pixels) == list(range(len(images)))
    for row in expected:
        assert pixels[row].dtype == expected[row].dtype
        np.testing.assert_array_equal(pixels[row], expected[row])


# =============================================================================
# The images have the right pixels
# =============================================================================

TILE_SIZES = [
    (64, 0),
    (64, 0.5),
    (90, 0.75),
    (100, 0),  # the size of a block
    (150, 0.5),  # larger than a block
    (300, 0),  # larger than the raster
]


@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])  # strips, then blocks
@pytest.mark.parametrize("tile_size, tile_overlap", TILE_SIZES)
def test_tiles_are_the_same_as_read_one_by_one(raster, tile_size, tile_overlap, request):
    _check_same_as_one_by_one(_cut(request.getfixturevalue(raster), tile_size, tile_overlap))


@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])
@pytest.mark.parametrize("seed", range(5))
def test_windows_of_any_size_anywhere(raster, seed, request):
    # As crops: in no order, close or far from each other, some past the edges of the raster.
    rng = np.random.default_rng(seed)
    windows = np.column_stack([rng.integers(-60, 250, (40, 2)), rng.integers(1, 220, (40, 2))])
    crops = _cut_windows(request.getfixturevalue(raster), windows.tolist(), table=Crops)
    _check_same_as_one_by_one(crops)


@pytest.mark.parametrize(
    "dtype, nodata, crs",
    [("uint8", None, None), ("uint16", 0, "EPSG:32618"), ("float32", -9999, "EPSG:32618")],
)
def test_other_types_of_rasters(tmp_path, dtype, nodata, crs):
    # The last tiles go past the edges, where the pixels are the nodata value.
    pixels = _random_pixels().astype(dtype)
    raster = _write(tmp_path / "other.tif", pixels, crs=crs, nodata=nodata)
    _check_same_as_one_by_one(_cut(raster, tile_size=90))


def _get_real_grid(raster, kind):
    """Return the georef of the real raster, resampled to 10 cm in one of several ways."""
    with rasterio.open(raster) as src:
        crs = "EPSG:32721" if kind == "in another CRS" else src.crs
        transform, width, height = calculate_default_transform(
            src.crs, crs, src.width, src.height, *src.bounds, resolution=0.1
        )
        if kind == "rotated":
            transform = transform * Affine.rotation(20)
    return make_georef(
        transform=transform, crs=crs, width=width, height=height, count=4, dtype="uint8"
    )


@pytest.mark.parametrize("kind", ["resampled", "in another CRS", "rotated"])
def test_resampled_tiles_are_the_same_as_read_one_by_one(real_raster, kind):
    grid = _get_real_grid(real_raster, kind)
    georefs = []
    for row in range(0, 400, 50):
        for col in range(0, 400, 50):
            tile = window_georef(grid, col_off=col, row_off=row, width=130, height=130)
            georefs.append(tile)
    tiles = Tiles.build(georef=georefs, source_path=str(real_raster))

    # A tile and a block can differ a little: GDAL's warping is more or less sharp depending on the
    # shape of what it reads. They must be much closer than if they were one pixel away.
    pixels, expected = _read(tiles), _read_one_by_one(tiles)
    for row in expected:
        tile, expected_tile = pixels[row].astype(int), expected[row].astype(int)
        one_pixel_away = np.abs(expected_tile[:, :, 1:] - expected_tile[:, :, :-1]).mean()
        assert np.abs(tile - expected_tile).mean() <= one_pixel_away / 2


def test_the_images_of_a_folder(tiles_dir):
    tiles = Tiles.from_image_dir(tiles_dir)
    _check_same_as_one_by_one(tiles)
    # They have 128 pixels, more than a block, but a file with a single image is read at once.
    assert [len(image.blocks) for image in plan_reads(tiles)] == [1, 1]


def test_images_with_other_pixels_or_bands_have_their_own_blocks(tiled_raster):
    # The same tile four times: as it is, in larger pixels, with one band, and half a pixel away.
    tile = _cut(tiled_raster).df[Col.GEOREF][0]
    larger = _cut(tiled_raster, scale_factor=0.5).df[Col.GEOREF][0]
    moved = {**tile, "transform": [1, 0, 0.5, 0, -1, 256]}
    tiles = Tiles.build(georef=[tile, larger, tile, moved], source_path=str(tiled_raster))
    tiles.df[Col.BANDS] = [[1, 2, 3], [1, 2, 3], [3], [1, 2, 3]]
    assert len(_get_blocks(plan_reads(tiles))) == 4
    _check_same_as_one_by_one(tiles)


def test_the_alpha_band_is_read_for_images_with_skip_conditions(rgb_raster, tiled_rgba_raster):
    conditions = {"ignore_black_white_alpha_tiles_threshold": 0.5}
    pixels = _read(_cut(tiled_rgba_raster, skip_conditions=conditions))
    np.testing.assert_array_equal(pixels[0], _random_pixels(count=4)[:, :64, :64])
    # It isn't read without conditions, or if the raster has none.
    assert _read(_cut(tiled_rgba_raster))[0].shape == (3, 64, 64)
    assert _read(_cut(rgb_raster, skip_conditions=conditions))[0].shape == (3, 64, 64)


def test_images_need_a_file(rgb_raster):
    tiles = _cut(rgb_raster)
    assert plan_reads(tiles.select([])) == []
    with pytest.raises(ValueError, match="neither a file nor a source file"):
        plan_reads(tiles.select(range(len(tiles)), columns={Col.SOURCE_PATH: None}))


# =============================================================================
# The blocks
# =============================================================================


@pytest.mark.parametrize("tile_size, tile_overlap", TILE_SIZES)
def test_no_pixel_is_read_twice(tiled_raster, tile_size, tile_overlap):
    plan = plan_reads(_cut(tiled_raster, tile_size, tile_overlap))
    size = max(image.window.col_off + image.window.width for image in plan)
    n_reads = np.zeros((size, size), dtype=int)
    for block in _get_blocks(plan):
        n_reads[block.window.toslices()] += 1
    assert (n_reads == 1).all()


def test_the_blocks_of_a_raster_stored_in_blocks(tiled_raster):
    # The last tiles start at 224 and end at 288: 100 + 100 + 88.
    read_blocks = _get_blocks(plan_reads(_cut(tiled_raster)))
    shapes = [(block.window.height, block.window.width) for block in read_blocks]
    assert sorted(shapes) == [(88, 88), *[(88, 100)] * 2, *[(100, 88)] * 2, *[(100, 100)] * 4]


def test_the_blocks_of_a_raster_stored_in_strips_are_as_wide_as_the_images(rgb_raster):
    read_blocks = _get_blocks(plan_reads(_cut(rgb_raster)))
    shapes = [(block.window.height, block.window.width) for block in read_blocks]
    assert shapes == [(100, 288), (100, 288), (88, 288)]


def test_blocks_are_at_least_as_large_as_those_of_the_file(tiled_raster, monkeypatch):
    monkeypatch.setattr(blocks, "BLOCK_SIZE", 10)
    read_blocks = _get_blocks(plan_reads(_cut(tiled_raster, tile_overlap=0)))
    assert {(block.window.height, block.window.width) for block in read_blocks} == {(64, 64)}


def test_what_is_between_scattered_images_is_not_read(tiled_raster):
    # Two tiles of 20 pixels in the same block, and one in the opposite corner.
    windows = [(0, 0, 20, 20), (20, 0, 20, 20), (230, 230, 20, 20)]
    read_blocks = _get_blocks(plan_reads(_cut_windows(tiled_raster, windows)))
    shapes = [(block.window.height, block.window.width) for block in read_blocks]
    assert shapes == [(20, 40), (20, 20)]


# =============================================================================
# The order
# =============================================================================


def test_images_are_read_along_each_row_of_blocks(tiled_raster):
    # Tiles of 50 pixels, on 6 columns: the first row of blocks has the tiles of rows 0 and 1.
    plan = plan_reads(_cut(tiled_raster, tile_size=50, tile_overlap=0))
    rows = [image.row for image in plan]
    assert rows[:12] == [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]
    assert rows[12:14] == [12, 18]


def test_the_order_does_not_depend_on_the_order_of_the_table(tiled_raster):
    tiles = _cut(tiled_raster)
    shuffled = tiles.select(np.random.default_rng(0).permutation(len(tiles)))
    ids = [tiles.df[Col.TILE_ID][image.row] for image in plan_reads(tiles)]
    shuffled_ids = [shuffled.df[Col.TILE_ID][image.row] for image in plan_reads(shuffled)]
    assert shuffled_ids == ids


def test_the_dates_of_a_tile_follow_each_other(rgb_raster, tiled_raster):
    sources = Sources.from_paths([rgb_raster, tiled_raster], timestamp=[2024, 2025])
    tiles = grid_tiles(sources, tile_size=64, tile_overlap=0.5)
    plan = plan_reads(tiles)
    ids = [tiles.df[Col.TILE_ID][image.row] for image in plan]
    dates = [tiles.df[Col.TIMESTAMP][image.row] for image in plan]
    assert ids[::2] == ids[1::2]
    assert dates == [2024, 2025] * (len(plan) // 2)
    _check_same_as_one_by_one(tiles)


# =============================================================================
# Speed and memory
# =============================================================================


def test_a_huge_raster(huge_raster, monkeypatch):
    # As in inference: tiles of 1777 pixels overlapping by 75%, on 91 columns and 91 rows.
    monkeypatch.setattr(blocks, "BLOCK_SIZE", 2048)
    tiles = _cut(huge_raster, tile_size=1777, tile_overlap=0.75)
    assert len(tiles) == 91 * 91

    # Finding the blocks takes a second or two. The limit is far above, for slow computers.
    start = time.perf_counter()
    plan = plan_reads(tiles)
    assert time.perf_counter() - start < 20

    # Read one by one, each pixel would be read 15 times on average.
    n_pixels_read = sum(_count_pixels(block) for block in _get_blocks(plan))
    assert n_pixels_read == (90 * 444 + 1777) ** 2
    assert len(tiles) * 1777**2 / n_pixels_read == pytest.approx(15, abs=0.1)

    # Forget each block after its last image: about one row of blocks is in memory at a time.
    last_image = {block: number for number, image in enumerate(plan) for block in image.blocks}
    in_memory = set()
    most_pixels = 0
    for number, image in enumerate(plan):
        in_memory.update(image.blocks)
        most_pixels = max(most_pixels, sum(_count_pixels(block) for block in in_memory))
        in_memory = {block for block in in_memory if last_image[block] > number}
    one_row_of_blocks = 2048 * (90 * 444 + 1777)
    assert most_pixels < 1.25 * one_row_of_blocks


def test_blocks_are_faster_than_one_by_one(tmp_path, monkeypatch):
    # 169 tiles of 256 pixels, overlapping by 75%. Blocks should be 5 to 15 times faster.
    monkeypatch.setattr(blocks, "BLOCK_SIZE", 512)
    raster = _write(tmp_path / "large.tif", _random_pixels(size=1024), compress="deflate")
    tiles = _cut(raster, tile_size=256, tile_overlap=0.75, scale_factor=0.8)

    start = time.perf_counter()
    _read_one_by_one(tiles)
    one_by_one_duration = time.perf_counter() - start

    start = time.perf_counter()
    _read(tiles)
    assert time.perf_counter() - start < one_by_one_duration / 2
