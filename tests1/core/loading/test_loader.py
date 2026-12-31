import shutil
import threading
import time
import weakref

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_origin
from shapely.geometry import box

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col
from canopyrs1.core.loading import loader
from canopyrs1.core.loading import plan_reads as plan_reads_module
from canopyrs1.core.loading.loader import ImageLoader
from canopyrs1.core.loading.plan_reads import Block, ImageToRead, plan_reads
from canopyrs1.core.loading.prepare_image import get_bands_to_read, prepare_image
from canopyrs1.core.raster.read import read_window
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.crops import object_crops
from canopyrs1.core.tiling.grid import grid_tiles

# The rasters are 256 x 256 pixels of 1 m, covering x and y from 0 to 256. The left half of
# rgba_raster is transparent. They are stored in strips, and read in blocks of 40 rows.

# The memory limits: one that changes nothing, and one so low that rasters are read in sections of
# 40 pixels.
NO_SECTIONS = 2048
SMALL_SECTIONS = 0.001

SKIP_HALF_EMPTY = {"ignore_black_white_alpha_tiles_threshold": 0.5}


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 40)
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 40)


def _cut(rasters, tile_size=64, tile_overlap=0.5, **options):
    timestamp = list(range(len(rasters))) if isinstance(rasters, list) else None
    sources = Sources.from_paths(rasters, timestamp=timestamp)
    return grid_tiles(sources, tile_size=tile_size, tile_overlap=tile_overlap, **options)


def _read_one_by_one(images):
    """Return each image, read on its own and prepared, by its row number."""
    pixels = {}
    for row, image in images.df.iterrows():
        with rasterio.open(images.get_disk_paths()[row]) as src:
            bands = get_bands_to_read(src, image[Col.BANDS], needs_alpha=True)
            own_pixels = read_window(src, image[Col.GEOREF], bands)
        pixels[row] = prepare_image(own_pixels, image, images.df.crs)
    return pixels


def _check_same_as_one_by_one(images, **options):
    """Check that the loader gives each image once, with the same pixels as read on its own."""
    loaded = list(ImageLoader(images, **options))
    assert sorted(row for row, _ in loaded) == list(range(len(images)))
    expected = _read_one_by_one(images)
    for row, pixels in loaded:
        if expected[row] is None:
            assert pixels is None
        else:
            np.testing.assert_array_equal(pixels, expected[row])


@pytest.fixture
def slow_reads(monkeypatch):
    """Make each block take 20 ms more to read, as on the cloud, and return the blocks read."""
    read_blocks = []
    read = Block.read

    def read_slowly(block):
        read_blocks.append(block)
        time.sleep(0.02)
        return read(block)

    monkeypatch.setattr(Block, "read", read_slowly)
    return read_blocks


@pytest.fixture
def opened_files(monkeypatch):
    """Return the files opened by the loader."""
    files = []
    rasterio_open = rasterio.open

    def open_and_remember(path, *args, **kwargs):
        src = rasterio_open(path, *args, **kwargs)
        files.append(src)
        return src

    monkeypatch.setattr(rasterio, "open", open_and_remember)
    return files


# =============================================================================
# The pixels
# =============================================================================


@pytest.mark.parametrize("n_reading_threads, n_preprocessing_threads", [(1, 1), (8, 4), (3, 8)])
@pytest.mark.parametrize("n_images_ahead", [0, 1, 16, 1000])
def test_the_images_are_the_same_as_read_one_by_one(
    rgb_raster, n_reading_threads, n_preprocessing_threads, n_images_ahead
):
    _check_same_as_one_by_one(
        _cut(rgb_raster, tile_overlap=0.75),
        n_reading_threads=n_reading_threads,
        n_preprocessing_threads=n_preprocessing_threads,
        n_images_ahead=n_images_ahead,
    )


def test_a_low_memory_limit_does_not_change_the_images(rgb_raster):
    _check_same_as_one_by_one(_cut(rgb_raster), max_mb=SMALL_SECTIONS)


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
def test_images_with_an_aoi_and_skip_conditions(rgba_raster, max_mb):
    tiles = _cut(rgba_raster, skip_conditions=SKIP_HALF_EMPTY)
    aoi = gpd.GeoDataFrame(geometry=[box(0, 100, 200, 256)], crs="EPSG:32618")
    tiles = assign_to_aois(tiles, load_aois({"train": aoi}, tiles.df.crs))
    _check_same_as_one_by_one(tiles, max_mb=max_mb)
    # Some are skipped, and some aren't.
    skipped = [pixels is None for _, pixels in ImageLoader(tiles)]
    assert any(skipped) and not all(skipped)


def test_images_with_their_bands_in_another_order(rgba_raster):
    tiles = _cut(rgba_raster, skip_conditions=SKIP_HALF_EMPTY)
    tiles.df[Col.BANDS] = [[3, 1]] * len(tiles)
    _check_same_as_one_by_one(tiles)


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
def test_several_dates(rgb_raster, rgba_raster, max_mb):
    tiles = _cut([rgb_raster, rgba_raster])
    _check_same_as_one_by_one(tiles, max_mb=max_mb)
    # The dates of a tile follow each other.
    ids = [tiles.df[Col.TILE_ID][row] for row, _ in ImageLoader(tiles, max_mb=max_mb)]
    assert ids[::2] == ids[1::2]


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
def test_crops(rgb_raster, max_mb):
    sources = Sources.from_paths(rgb_raster)
    tiles = grid_tiles(sources, tile_size=256)
    corners = np.random.default_rng(0).uniform(0, 240, (50, 2))
    trees = [box(x, y, x + 15, y + 10) for x, y in corners]
    objects = Objects.build(
        geometry=trees, geom_kind="box", crs="EPSG:32618", columns={Col.TILE_ID: 0}
    )
    crops, _ = object_crops(objects, tiles, sources, tile_size=32)
    _check_same_as_one_by_one(crops, max_mb=max_mb)


def test_the_images_of_a_folder(tiles_dir):
    _check_same_as_one_by_one(Tiles.from_image_dir(tiles_dir))


def test_a_table_without_images(rgb_raster):
    empty = ImageLoader(_cut(rgb_raster).select([]))
    assert len(empty) == 0 and list(empty) == []


# =============================================================================
# The six rules of the loader (see Phase 8 of the migration plan)
# =============================================================================


def _get_live_arrays(monkeypatch, owner, function):
    """Keep track of the arrays returned by a ``function`` of the class ``owner``, and return a
    function counting those still in memory."""
    arrays = []
    original = getattr(owner, function)

    def keep_track(*args, **kwargs):
        pixels = original(*args, **kwargs)
        arrays.append(weakref.ref(pixels))
        return pixels

    monkeypatch.setattr(owner, function, keep_track)
    return lambda: sum(array() is not None for array in arrays)


def test_rule_1_memory_is_limited(tmp_path, monkeypatch):
    # A tall raster, read in 100 blocks of 40 rows. Its 400 tiles of 40 pixels touch 1 block each.
    raster = tmp_path / "tall.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        width=160,
        height=4000,
        count=3,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(0, 4000, 1, 1),
    ) as dst:
        dst.write(np.ones((3, 4000, 160), dtype=np.uint8))
    count_blocks = _get_live_arrays(monkeypatch, Block, "read")
    count_images = _get_live_arrays(monkeypatch, ImageToRead, "assemble")
    images = ImageLoader(
        _cut(raster, tile_size=40, tile_overlap=0),
        n_reading_threads=2,
        n_preprocessing_threads=2,
        n_images_ahead=8,
    )
    assert len(images) == 400

    most_blocks, most_images = 0, 0
    for number, _ in enumerate(images):
        if number % 40 == 0:
            time.sleep(0.05)  # leave time to read too far ahead, if nothing stopped it
        most_blocks = max(most_blocks, count_blocks())
        most_images = max(most_images, count_images())
    # At most 4 blocks ahead, 1 for the image being prepared, and 2 or 3 for the 8 images ahead.
    assert 4 <= most_blocks <= 8
    # The 8 images ahead, and the one or two being used.
    assert 8 <= most_images <= 10


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
def test_rule_2_each_block_is_read_once(rgb_raster, slow_reads, max_mb):
    tiles = _cut(rgb_raster, tile_overlap=0.75)
    list(ImageLoader(tiles, max_mb=max_mb))
    expected = {block.window for image in plan_reads(tiles, max_mb) for block in image.blocks}
    assert len(slow_reads) == len(expected)
    assert {block.window for block in slow_reads} == expected


def test_rule_3_images_always_come_in_the_same_order(rgb_raster, monkeypatch):
    tiles = _cut(rgb_raster, tile_overlap=0.75)
    expected = [image.row for image in plan_reads(tiles)]
    rng = np.random.default_rng(0)
    for owner, function in [(Block, "read"), (ImageToRead, "assemble")]:
        original = getattr(owner, function)

        def take_a_random_time(*args, original=original):
            time.sleep(rng.uniform(0, 0.005))
            return original(*args)

        monkeypatch.setattr(owner, function, take_a_random_time)
    for _ in range(3):
        assert [row for row, _ in ImageLoader(tiles)] == expected


def _count_loader_threads():
    return sum("ThreadPoolExecutor" in thread.name for thread in threading.enumerate())


@pytest.mark.parametrize(
    "owner, function",
    [(Block, "read"), (ImageToRead, "assemble"), (loader, "prepare_image")],
)
@pytest.mark.parametrize("failing_call", [1, 5])
def test_rule_4_an_error_stops_the_loop(rgb_raster, monkeypatch, owner, function, failing_call):
    original = getattr(owner, function)
    calls = []

    def fail_once(*args):
        calls.append(args)
        if len(calls) == failing_call:
            raise OSError("the cloud is down")
        return original(*args)

    monkeypatch.setattr(owner, function, fail_once)
    with pytest.raises(OSError, match="the cloud is down"):
        list(ImageLoader(_cut(rgb_raster)))
    assert _count_loader_threads() == 0


def test_rule_4_a_missing_file_stops_the_loop(rgb_raster):
    images = ImageLoader(_cut(rgb_raster))
    rgb_raster.unlink()
    with pytest.raises(RasterioIOError, match="rgb.tif"):
        list(images)


def test_rule_5_everything_stops_if_the_loop_ends_early(rgb_raster, slow_reads, opened_files):
    images = ImageLoader(_cut(rgb_raster), n_reading_threads=1, n_images_ahead=0)
    for _ in images:
        break
    assert _count_loader_threads() == 0
    assert opened_files and all(src.closed for src in opened_files)
    # The raster has 8 blocks: those that weren't started aren't read.
    n_read = len(slow_reads)
    assert n_read < 8
    time.sleep(0.05)
    assert len(slow_reads) == n_read


def test_rule_5_everything_stops_at_the_end(rgb_raster, opened_files):
    images = ImageLoader(_cut(rgb_raster))
    rows = [row for row, _ in images]
    assert _count_loader_threads() == 0
    assert opened_files and all(src.closed for src in opened_files)
    # The same loader can be used again.
    assert [row for row, _ in images] == rows


def test_only_the_files_being_read_are_open(tiles_dir, monkeypatch, opened_files):
    # With thousands of images in a folder, there would be too many open files for the system.
    for number in range(2, 40):
        shutil.copy(tiles_dir / "tile_0.tif", tiles_dir / f"tile_{number}.tif")
    n_open = []
    read_window = plan_reads_module.read_window

    def count_open_files(*args):
        n_open.append(sum(not file.closed for file in opened_files))
        return read_window(*args)

    monkeypatch.setattr(plan_reads_module, "read_window", count_open_files)
    list(ImageLoader(Tiles.from_image_dir(tiles_dir), n_reading_threads=4))
    assert len(n_open) == 40
    assert max(n_open) <= 4


def test_the_pixels_are_right_from_a_busy_server(rgb_raster, busy_server):
    expected = dict(ImageLoader(_cut(rgb_raster)))
    loaded = dict(ImageLoader(_cut(busy_server)))
    assert len(loaded) == len(expected)
    for row in expected:
        np.testing.assert_array_equal(loaded[row], expected[row])


# =============================================================================
# Speed. The reads are made slow, so that the timings don't depend on the computer
# =============================================================================


def test_threads_read_at_the_same_time(rgb_raster, monkeypatch):
    # 256 rows in blocks of 32: 8 blocks. Each read waits until all 8 have started, so it fails
    # after 10 s if they aren't read at the same time.
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 32)
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 32)
    all_started = threading.Barrier(8)
    read = Block.read

    def read_with_the_others(block):
        all_started.wait(timeout=10)
        return read(block)

    monkeypatch.setattr(Block, "read", read_with_the_others)
    images = ImageLoader(_cut(rgb_raster, tile_overlap=0), n_reading_threads=8)
    assert len(list(images)) == 16


def test_the_next_images_are_loaded_while_the_model_works(rgb_raster, slow_reads):
    # The 16 tiles need 7 blocks, read one after the other in 20 ms each. The model takes 30 ms per
    # tile: it only waits for the first one, which needs 2 blocks.
    tiles = _cut(rgb_raster, tile_overlap=0)
    images = iter(ImageLoader(tiles, n_reading_threads=1, n_images_ahead=4))
    next(images)
    waited = 0
    for _ in range(len(tiles) - 1):
        time.sleep(0.03)  # the model
        start = time.perf_counter()
        next(images)
        waited += time.perf_counter() - start
    assert len(slow_reads) == 7
    # Without reading ahead, it would wait 0.1 s for the 5 other blocks.
    assert waited < 0.05
