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
from canopyrs1.core.loading import plan_reads as plan_reads_module
from canopyrs1.core.loading.plan_reads import plan_reads
from canopyrs1.core.raster.read import read_window
from canopyrs1.core.tables.imagery import Crops, Sources, Tiles
from canopyrs1.core.tiling.grid import grid_tiles

# Most rasters here are 256 x 256 pixels of 1 m, covering x and y from 0 to 256, and are read in
# blocks of 100 pixels. Tiles of 64 pixels overlapping by half start every 32 pixels, from 0 to 224,
# so they cover 288 pixels.

# The memory limits of most tests: one that changes nothing, and one so low that rasters are read in
# sections of one block, so of 100 pixels.
NO_SECTIONS = 2048
SMALL_SECTIONS = 0.001


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 100)
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 100)


@pytest.fixture
def real_blocks(monkeypatch):
    """Use the real size of the blocks, for the tests on huge rasters."""
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 2048)
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 256)


# =============================================================================
# Helpers
# =============================================================================


def _write(
    path,
    pixels,
    *,
    crs="EPSG:32618",
    in_strips=False,
    pixel_size=1,
    corner=None,
    **options,
):
    """Write a raster, in strips or in blocks of 64 pixels, and return its path. ``corner`` is the x
    and y of its top-left corner. By default, its bottom-left corner is at (0, 0)."""
    count, height, width = pixels.shape
    if not in_strips:
        options = {"tiled": True, "blockxsize": 64, "blockysize": 64, **options}
    x, y = corner or (0, height * pixel_size)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=count,
        dtype=pixels.dtype,
        crs=crs,
        transform=from_origin(x, y, pixel_size, pixel_size),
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


def _write_huge(path, in_strips=False):
    """Write an empty raster of 40,000 x 40,000 pixels, which takes almost no room on the disk, and
    return its path."""
    options = {"tiled": True, "blockxsize": 512, "blockysize": 512}
    if in_strips:
        options = {"blockysize": 16}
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
        sparse_ok=True,
        **options,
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


def _get_shapes(images, **options):
    """Return the height and width of the blocks of ``images``, in the order they are needed."""
    read_blocks = _get_blocks(plan_reads(images, **options))
    return [(block.window.height, block.window.width) for block in read_blocks]


def _count_reads(plan):
    """Return how many times each pixel is read, over all the pixels covered by the images."""
    n_rows = max(image.window.row_off + image.window.height for image in plan)
    n_cols = max(image.window.col_off + image.window.width for image in plan)
    n_reads = np.zeros((n_rows, n_cols), dtype=int)
    for block in _get_blocks(plan):
        n_reads[block.window.toslices()] += 1
    return n_reads


def _count_pixels(block):
    return block.window.width * block.window.height


def _get_most_pixels_in_memory(plan):
    """Return how many pixels are in memory at most, if each block is forgotten after its last
    image."""
    last_image = {block: number for number, image in enumerate(plan) for block in image.blocks}
    in_memory = set()
    most_pixels = 0
    for number, image in enumerate(plan):
        in_memory.update(image.blocks)
        most_pixels = max(most_pixels, sum(_count_pixels(block) for block in in_memory))
        in_memory = {block for block in in_memory if last_image[block] > number}
    return most_pixels


def _read(images, **options):
    """Read each block once, and return the pixels of each image by its row number."""
    plan = plan_reads(images, **options)
    block_pixels = {block: block.read() for block in _get_blocks(plan)}
    return {image.row: image.assemble(block_pixels) for image in plan}


def _read_one_by_one(images):
    """Return the pixels of each image, read on its own, by its row number."""
    pixels = {}
    for row, image in images.df.iterrows():
        with rasterio.open(images.get_disk_paths()[row]) as src:
            pixels[row] = read_window(src, image[Col.GEOREF], image[Col.BANDS])
    return pixels


def _check_same_as_one_by_one(images, **options):
    pixels, expected = _read(images, **options), _read_one_by_one(images)
    assert sorted(pixels) == list(range(len(images)))
    for row in expected:
        n_bands = len(expected[row])  # an alpha band may follow
        assert pixels[row].dtype == expected[row].dtype
        np.testing.assert_array_equal(pixels[row][:n_bands], expected[row])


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


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])  # strips, then blocks
@pytest.mark.parametrize("tile_size, tile_overlap", TILE_SIZES)
def test_tiles_are_the_same_as_read_one_by_one(raster, tile_size, tile_overlap, max_mb, request):
    tiles = _cut(request.getfixturevalue(raster), tile_size, tile_overlap)
    _check_same_as_one_by_one(tiles, max_mb=max_mb)


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])
@pytest.mark.parametrize("seed", range(5))
def test_windows_of_any_size_anywhere(raster, seed, max_mb, request):
    # As crops: in no order, close or far from each other, some past the edges of the raster.
    rng = np.random.default_rng(seed)
    windows = np.column_stack([rng.integers(-60, 250, (40, 2)), rng.integers(1, 220, (40, 2))])
    crops = _cut_windows(request.getfixturevalue(raster), windows.tolist(), table=Crops)
    _check_same_as_one_by_one(crops, max_mb=max_mb)


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("strip_height", [1, 7, 64, 256])
@pytest.mark.parametrize("min_block_height", [10, 100])
def test_strips_of_any_height(tmp_path, monkeypatch, strip_height, min_block_height, max_mb):
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", min_block_height)
    raster = _write(
        tmp_path / "strips.tif",
        _random_pixels(),
        in_strips=True,
        blockysize=strip_height,
        compress="deflate",  # otherwise, GDAL can read a part of a strip
    )
    _check_same_as_one_by_one(_cut(raster, tile_size=90), max_mb=max_mb)


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("width, height", [(16, 16), (64, 16), (16, 128), (256, 64), (512, 512)])
def test_files_with_blocks_of_any_shape(tmp_path, width, height, max_mb):
    pixels = _random_pixels()
    raster = _write(tmp_path / "blocks.tif", pixels, blockxsize=width, blockysize=height)
    _check_same_as_one_by_one(_cut(raster, tile_size=90), max_mb=max_mb)


@pytest.mark.parametrize("in_strips", [True, False])
def test_pixels_line_up_despite_rounding_errors(tmp_path, in_strips):
    # Pixels of 3 cm, with the large coordinates of a real UTM raster.
    raster = _write(
        tmp_path / "real_coordinates.tif",
        _random_pixels(),
        in_strips=in_strips,
        pixel_size=0.03,
        corner=(623456.78, 5012345.67),
    )
    tiles = _cut(raster)
    assert (_count_reads(plan_reads(tiles)) == 1).all()
    _check_same_as_one_by_one(tiles)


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


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("kind", ["resampled", "in another CRS", "rotated"])
def test_resampled_tiles_are_the_same_as_read_one_by_one(real_raster, kind, max_mb):
    grid = _get_real_grid(real_raster, kind)
    georefs = []
    for row in range(0, 400, 50):
        for col in range(0, 400, 50):
            tile = window_georef(grid, col_off=col, row_off=row, width=130, height=130)
            georefs.append(tile)
    tiles = Tiles.build(georef=georefs, source_path=str(real_raster))

    # A tile and a block can differ a little: GDAL's warping is more or less sharp depending on the
    # shape of what it reads. They must be much closer than if they were one pixel away.
    pixels, expected = _read(tiles, max_mb=max_mb), _read_one_by_one(tiles)
    for row in expected:
        tile, expected_tile = pixels[row].astype(int), expected[row].astype(int)
        one_pixel_away = np.abs(expected_tile[:, :, 1:] - expected_tile[:, :, :-1]).mean()
        assert np.abs(tile - expected_tile).mean() <= one_pixel_away / 2


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("main_source", [0, 1])
def test_dates_with_other_pixels_or_another_extent(tmp_path, tiled_raster, main_source, max_mb):
    # One date has pixels of 2 m, and the other only covers the bottom-left quarter.
    coarse = _write(
        tmp_path / "coarse.tif", _random_pixels(size=128), in_strips=True, pixel_size=2
    )
    small = _write(tmp_path / "small.tif", _random_pixels(size=128))
    sources = Sources.from_paths([tiled_raster, coarse, small], timestamp=[2023, 2024, 2025])
    tiles = grid_tiles(sources, tile_size=64, tile_overlap=0.5, main_source=main_source)
    assert tiles.df[Col.TILE_ID].value_counts().nunique() > 1
    _check_same_as_one_by_one(tiles, max_mb=max_mb)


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


@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])
@pytest.mark.parametrize("tile_size, tile_overlap", TILE_SIZES)
def test_no_pixel_is_read_twice(raster, tile_size, tile_overlap, request):
    tiles = _cut(request.getfixturevalue(raster), tile_size, tile_overlap)
    assert (_count_reads(plan_reads(tiles)) == 1).all()


def test_the_blocks_of_a_raster_stored_in_blocks(tiled_raster):
    # The images cover 288 pixels: 100 + 100 + 88.
    shapes = _get_shapes(_cut(tiled_raster))
    assert sorted(shapes) == [(88, 88), *[(88, 100)] * 2, *[(100, 88)] * 2, *[(100, 100)] * 4]


def test_blocks_are_at_least_as_large_as_those_of_the_file(tiled_raster, monkeypatch):
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 10)
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 10)
    assert set(_get_shapes(_cut(tiled_raster, tile_overlap=0))) == {(64, 64)}


@pytest.mark.parametrize(
    "min_block_height, strip_height, expected_heights",
    [
        (10, 8, [34] * 8 + [16]),  # 34 x 288 pixels is about 100 x 100
        (50, 8, [50] * 5 + [38]),  # never under the minimum
        (10, 64, [64] * 4 + [32]),  # never under the height of a strip
        (10, 256, [256, 32]),  # the whole raster is one strip
    ],
)
def test_blocks_in_strips_are_wide_and_less_high(
    tmp_path, monkeypatch, min_block_height, strip_height, expected_heights
):
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", min_block_height)
    raster = _write(
        tmp_path / "strips.tif",
        _random_pixels(),
        in_strips=True,
        blockysize=strip_height,
        compress="deflate",  # otherwise, GDAL can read a part of a strip
    )
    assert _get_shapes(_cut(raster)) == [(height, 288) for height in expected_heights]


def test_blocks_in_strips_are_never_higher_than_normal_blocks(rgb_raster, monkeypatch):
    # The images are only 20 pixels wide: 100 x 100 pixels would be 500 pixels high.
    monkeypatch.setattr(plan_reads_module, "MIN_BLOCK_HEIGHT", 10)
    windows = [(0, 0, 20, 20), (0, 90, 20, 20)]
    assert _get_shapes(_cut_windows(rgb_raster, windows)) == [(100, 20), (10, 20)]


def test_strips_are_decoded_once_for_images_in_smaller_pixels(rgb_raster):
    # In pixels of 50 cm, the images cover 544 pixels, more than the 256 of the raster.
    shapes = _get_shapes(_cut(rgb_raster, scale_factor=2))
    assert {width for _, width in shapes} == {544}


@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])
def test_what_is_between_scattered_images_is_not_read(raster, request):
    # Two tiles of 20 pixels in the same block, and one in the opposite corner.
    windows = [(0, 0, 20, 20), (20, 0, 20, 20), (230, 230, 20, 20)]
    tiles = _cut_windows(request.getfixturevalue(raster), windows)
    assert _get_shapes(tiles) == [(20, 40), (20, 20)]


# =============================================================================
# The sections, for rasters too wide for the memory
# =============================================================================


def _count_sections(images, max_mb):
    windows = plan_reads_module._get_windows(images)
    return plan_reads_module._find_sections(windows, max_mb).nunique()


@pytest.mark.parametrize(
    "dtype, count, dates, n_sections",
    [
        ("uint8", 3, [2024], 1),
        ("uint8", 4, [2024], 2),
        ("uint16", 3, [2024], 3),
        ("uint8", 3, [2024, 2025], 3),
    ],
)
def test_the_number_of_sections_depends_on_the_memory_of_a_pixel(
    tmp_path, dtype, count, dates, n_sections
):
    # In 0.15 MB, a row of blocks of 100 pixels and 3 bands can have 524 columns: 64 are left for
    # the images that end past their section, and 200 for the next blocks. The sections then have
    # 260 columns, more than the raster. With the alpha band, they have 129 columns, and with
    # uint16 or two dates, 100, which is the minimum.
    pixels = _random_pixels(count=count).astype(dtype)
    paths = [_write(tmp_path / f"{date}.tif", pixels) for date in dates]
    if count == 4:
        with rasterio.open(paths[0], "r+") as dst:
            dst.colorinterp = [*dst.colorinterp[:3], ColorInterp.alpha]
    tiles = grid_tiles(
        Sources.from_paths(paths, timestamp=dates),
        tile_size=64,
        tile_overlap=0.5,
        skip_conditions={"ignore_black_white_alpha_tiles_threshold": 0.5} if count == 4 else None,
    )
    assert _count_sections(tiles, max_mb=0.15) == n_sections
    assert _count_sections(tiles, max_mb=NO_SECTIONS) == 1
    _check_same_as_one_by_one(tiles, max_mb=0.15)


def test_sections_are_read_one_after_the_other(tiled_raster):
    # Tiles of 50 pixels, on 6 columns and 6 rows: each section has 2 columns, so 12 tiles.
    tiles = _cut(tiled_raster, tile_size=50, tile_overlap=0)
    cols = [image.row % 6 for image in plan_reads(tiles, max_mb=SMALL_SECTIONS)]
    assert [set(cols[:12]), set(cols[12:24]), set(cols[24:])] == [{0, 1}, {2, 3}, {4, 5}]


@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])
def test_only_what_two_sections_share_is_read_twice(raster, request):
    # The tiles of the 3 sections start at 0 to 96, 128 to 192, and 224. They cover the columns 0
    # to 160, 128 to 256, and 224 to 288.
    plan = plan_reads(_cut(request.getfixturevalue(raster)), max_mb=SMALL_SECTIONS)
    expected = np.ones((288, 288), dtype=int)
    expected[:, 128:160] = 2
    expected[:, 224:256] = 2
    np.testing.assert_array_equal(_count_reads(plan), expected)


def test_blocks_in_strips_are_as_wide_as_their_section(rgb_raster):
    shapes = _get_shapes(_cut(rgb_raster), max_mb=SMALL_SECTIONS)
    assert [width for _, width in shapes] == [160] * 3 + [128] * 3 + [64] * 3


def test_the_dates_of_a_tile_are_in_the_same_section(rgb_raster, tiled_raster):
    sources = Sources.from_paths([rgb_raster, tiled_raster], timestamp=[2024, 2025])
    tiles = grid_tiles(sources, tile_size=64, tile_overlap=0.5)
    plan = plan_reads(tiles, max_mb=SMALL_SECTIONS)
    ids = [tiles.df[Col.TILE_ID][image.row] for image in plan]
    assert ids[::2] == ids[1::2]
    _check_same_as_one_by_one(tiles, max_mb=SMALL_SECTIONS)


# =============================================================================
# The order
# =============================================================================


def test_images_are_read_block_after_block(tiled_raster):
    # Tiles of 50 pixels, on 6 columns: each block has 2 columns and 2 rows of tiles.
    plan = plan_reads(_cut(tiled_raster, tile_size=50, tile_overlap=0))
    rows = [image.row for image in plan]
    assert rows[:12] == [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
    assert rows[12:16] == [12, 13, 18, 19]


@pytest.mark.parametrize("max_mb", [NO_SECTIONS, SMALL_SECTIONS])
@pytest.mark.parametrize("raster", ["rgb_raster", "tiled_raster"])
def test_the_order_does_not_depend_on_the_order_of_the_table(raster, max_mb, request):
    tiles = _cut(request.getfixturevalue(raster))
    shuffled = tiles.select(np.random.default_rng(0).permutation(len(tiles)))
    ids = [tiles.df[Col.TILE_ID][image.row] for image in plan_reads(tiles, max_mb)]
    shuffled_ids = [shuffled.df[Col.TILE_ID][image.row] for image in plan_reads(shuffled, max_mb)]
    assert shuffled_ids == ids
    _check_same_as_one_by_one(shuffled, max_mb=max_mb)


def test_rasters_are_read_one_after_the_other(rgb_raster, tiled_raster):
    # The same tiles on two rasters, in a random order.
    georefs = _cut(rgb_raster).df[Col.GEOREF].to_list()
    paths = [str(rgb_raster)] * len(georefs) + [str(tiled_raster)] * len(georefs)
    tiles = Tiles.build(georef=georefs * 2, source_path=paths)
    tiles = tiles.select(np.random.default_rng(0).permutation(len(tiles)))
    read_paths = [tiles.df[Col.SOURCE_PATH][image.row] for image in plan_reads(tiles)]
    assert read_paths == paths
    _check_same_as_one_by_one(tiles)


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


def test_a_huge_raster(tmp_path, real_blocks):
    # As in inference: tiles of 1777 pixels overlapping by 75%, on 91 columns and 91 rows.
    tiles = _cut(_write_huge(tmp_path / "huge.tif"), tile_size=1777, tile_overlap=0.75)
    assert len(tiles) == 91 * 91

    # Finding the blocks takes a second or two. The limit is far above, for slow computers.
    start = time.perf_counter()
    plan = plan_reads(tiles)
    assert time.perf_counter() - start < 20

    # Read one by one, each pixel would be read 15 times on average.
    n_pixels_read = sum(_count_pixels(block) for block in _get_blocks(plan))
    assert n_pixels_read == (90 * 444 + 1777) ** 2
    assert len(tiles) * 1777**2 / n_pixels_read == pytest.approx(15, abs=0.1)

    # About one row of blocks is in memory at a time.
    one_row_of_blocks = 2048 * (90 * 444 + 1777)
    assert _get_most_pixels_in_memory(plan) < 1.25 * one_row_of_blocks


def test_a_huge_raster_in_strips(tmp_path, real_blocks):
    raster = _write_huge(tmp_path / "huge.tif", in_strips=True)
    plan = plan_reads(_cut(raster, tile_size=1777, tile_overlap=0.75))
    width = 90 * 444 + 1777
    read_blocks = _get_blocks(plan)
    assert {block.window.width for block in read_blocks} == {width}
    assert max(block.window.height for block in read_blocks) == 256
    assert sum(_count_pixels(block) for block in read_blocks) == width**2
    # As for a raster in blocks, a bit more than the height of a tile is in memory at a time.
    assert _get_most_pixels_in_memory(plan) < 1.25 * 2048 * width


def test_a_huge_raster_with_a_memory_limit(tmp_path, real_blocks):
    tiles = _cut(_write_huge(tmp_path / "huge.tif"), tile_size=1777, tile_overlap=0.75)
    plan = plan_reads(tiles, max_mb=128)
    assert sorted(image.row for image in plan) == list(range(len(tiles)))

    # The pixels are uint8, with 3 bands. The limit is respected, and used well.
    most_mb = 3 * _get_most_pixels_in_memory(plan) / 1024**2
    assert 100 < most_mb <= 128

    # The raster is read in 3 sections. At their 2 borders, 1777 - 444 pixels are read twice.
    n_pixels_read = sum(_count_pixels(block) for block in _get_blocks(plan))
    size = 90 * 444 + 1777
    assert n_pixels_read == size * (size + 2 * (1777 - 444))


@pytest.mark.parametrize(
    "dates_in_strips, highest_mb",
    [
        ([False], 64),
        ([True], 64),
        ([False, False], 128),
        ([True, True], 128),
        # The blocks of the two dates don't have the same height: some are kept for longer.
        ([False, True], 1.5 * 128),
        ([True, False], 1.5 * 128),
    ],
)
def test_the_memory_limit_with_strips_and_dates(tmp_path, real_blocks, dates_in_strips, highest_mb):
    paths = []
    for number, in_strips in enumerate(dates_in_strips):
        paths.append(_write_huge(tmp_path / f"{number}.tif", in_strips))
    sources = Sources.from_paths(paths, timestamp=list(range(len(paths))))
    tiles = grid_tiles(sources, tile_size=1777, tile_overlap=0.5)
    plan = plan_reads(tiles, max_mb=64 * len(paths))
    most_mb = 3 * _get_most_pixels_in_memory(plan) / 1024**2
    assert most_mb <= highest_mb


def test_blocks_are_faster_than_one_by_one(tmp_path, monkeypatch):
    # 169 tiles of 256 pixels, overlapping by 75%. Blocks should be 5 to 15 times faster.
    monkeypatch.setattr(plan_reads_module, "BLOCK_SIZE", 512)
    raster = _write(tmp_path / "large.tif", _random_pixels(size=1024), compress="deflate")
    tiles = _cut(raster, tile_size=256, tile_overlap=0.75, scale_factor=0.8)

    start = time.perf_counter()
    _read_one_by_one(tiles)
    one_by_one_duration = time.perf_counter() - start

    start = time.perf_counter()
    _read(tiles)
    assert time.perf_counter() - start < one_by_one_duration / 2
