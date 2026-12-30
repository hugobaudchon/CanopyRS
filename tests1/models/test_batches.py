import threading

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from shapely.geometry import box

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.loading.loader import ImageLoader
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.crops import object_crops
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.models.batches import ImageBatches

# The rasters are 256 x 256 pixels of 1 m, covering x and y from 0 to 256. Tiles of 64 pixels make 4
# rows of 4 tiles, numbered row after row. The left half of rgba_raster is transparent, so with
# SKIP_EMPTY its tiles in columns 0 and 1 are skipped.

SKIP_EMPTY = {"ignore_black_white_alpha_tiles_threshold": 0.9}
LEFT_TILES = [0, 1, 4, 5, 8, 9, 12, 13]
RIGHT_TILES = [2, 3, 6, 7, 10, 11, 14, 15]


def _cut(rasters, tile_size=64, **options):
    timestamp = options.pop("timestamp", None)
    modality = options.pop("modality", "rgb")
    sources = Sources.from_paths(rasters, timestamp=timestamp, modality=modality)
    return grid_tiles(sources, tile_size=tile_size, **options)


def _get_samples(images, batch_size=4, **settings):
    """Return the sample of each tile or crop, by its id."""
    samples = {}
    batches = ImageBatches(images, batch_size=batch_size, device="cpu", **settings)
    for ids, batch_samples in batches:
        assert len(ids) == len(batch_samples) <= batch_size
        samples.update(zip(ids, batch_samples, strict=True))
    return samples


def _get_filled_slots(sample):
    return [image is not None for image in sample]


@pytest.fixture
def left_half(tmp_path):
    """Return the path of a raster covering only the left half of the others."""
    path = tmp_path / "left_half.tif"
    pixels = np.random.default_rng(1).integers(1, 255, (3, 256, 128), dtype=np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=128,
        height=256,
        count=3,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(0, 256, 1, 1),
    ) as dst:
        dst.write(pixels)
    return path


# =============================================================================
# The images
# =============================================================================


def test_images_are_floats_from_0_to_1(rgb_raster):
    samples = _get_samples(_cut(rgb_raster))
    with rasterio.open(rgb_raster) as src:
        pixels = src.read()
    assert sorted(samples) == list(range(16))
    for tile_id, sample in samples.items():
        row, col = divmod(tile_id, 4)
        expected = pixels[:, row * 64 : row * 64 + 64, col * 64 : col * 64 + 64] / 255
        assert len(sample) == 1
        assert sample[0].dtype == torch.float32
        np.testing.assert_allclose(sample[0].numpy(), expected, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_images_are_sent_to_the_gpu(rgb_raster):
    tiles = _cut(rgb_raster)
    on_cpu = _get_samples(tiles)
    for ids, samples in ImageBatches(tiles, batch_size=4, device="cuda"):
        for tile_id, sample in zip(ids, samples):
            assert sample[0].device.type == "cuda"
            torch.testing.assert_close(sample[0].cpu(), on_cpu[tile_id][0])


def test_the_pixels_outside_the_aoi_are_black(rgb_raster):
    tiles = _cut(rgb_raster, tile_size=256)
    aoi = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 256)], crs="EPSG:32618")
    tiles = assign_to_aois(tiles, load_aois({"train": aoi}, tiles.df.crs))
    [sample] = _get_samples(tiles).values()
    assert sample[0][:, :, :100].any()
    assert not sample[0][:, :, 100:].any()


def test_crops_are_named_by_their_crop_id(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    tiles = grid_tiles(sources, tile_size=256)
    trees = [box(x, 100, x + 20, 120) for x in (30, 90, 150)]
    objects = Objects.build(
        geometry=trees, geom_kind=GeomKind.BOX, crs="EPSG:32618", columns={Col.TILE_ID: 0}
    )
    crops, _ = object_crops(objects, tiles, sources, tile_size=32)
    crops = crops.select([2, 0])
    assert sorted(_get_samples(crops)) == sorted(crops.df[Col.CROP_ID])


def test_the_images_of_a_folder(tiles_dir):
    samples = _get_samples(Tiles.from_image_dir(tiles_dir))
    assert {tile_id: sample[0].shape for tile_id, sample in samples.items()} == {
        0: (3, 128, 128),
        1: (3, 128, 128),
    }


# =============================================================================
# The batches
# =============================================================================


@pytest.mark.parametrize(
    "batch_size, expected_sizes",
    [(1, [1] * 16), (5, [5, 5, 5, 1]), (8, [8, 8]), (16, [16]), (100, [16])],
)
def test_the_size_of_the_batches(rgb_raster, batch_size, expected_sizes):
    batches = ImageBatches(_cut(rgb_raster), batch_size=batch_size, device="cpu")
    assert [len(ids) for ids, _ in batches] == expected_sizes
    assert len(batches) == len(expected_sizes)


def test_batches_are_in_the_order_of_the_loader(rgb_raster):
    tiles = _cut(rgb_raster, tile_overlap=0.5)
    batches = ImageBatches(tiles, batch_size=3, device="cpu")
    batch_ids = [tile_id for ids, _ in batches for tile_id in ids]
    assert batch_ids == [tiles.df[Col.TILE_ID][row] for row, _ in ImageLoader(tiles)]


def test_a_table_without_images(rgb_raster):
    batches = ImageBatches(_cut(rgb_raster).select([]), batch_size=4, device="cpu")
    assert len(batches) == 0 and list(batches) == []


def test_the_settings_of_the_loader(rgb_raster, left_half):
    # By default, 2 batches of 4 tiles with 2 dates are read ahead.
    tiles = _cut([rgb_raster, left_half], timestamp=[2024, 2025])
    assert ImageBatches(tiles, batch_size=4, device="cpu").loader.n_images_ahead == 16
    batches = ImageBatches(
        tiles, batch_size=4, device="cpu", n_images_ahead=3, n_reading_threads=2
    )
    assert batches.loader.n_images_ahead == 3
    assert batches.loader.n_reading_threads == 2


# =============================================================================
# The slots
# =============================================================================


def test_every_sample_has_a_slot_per_date(rgb_raster, left_half):
    samples = _get_samples(_cut([rgb_raster, left_half], timestamp=[2024, 2025]))
    assert sorted(samples) == list(range(16))
    for tile_id, sample in samples.items():
        assert _get_filled_slots(sample) == [True, tile_id in LEFT_TILES]


def test_slots_are_sorted_by_date(rgb_raster, left_half):
    # The first raster is the most recent one, so it is in the second slot.
    samples = _get_samples(_cut([rgb_raster, left_half], timestamp=[2025, 2024]))
    for tile_id, sample in samples.items():
        assert _get_filled_slots(sample) == [tile_id in LEFT_TILES, True]


def test_slots_are_sorted_by_date_then_modality(rgb_raster, left_half):
    # The slots are: 2024 chm, 2024 rgb, 2025 rgb.
    rasters = [rgb_raster, left_half, rgb_raster]
    tiles = _cut(rasters, timestamp=[2024, 2024, 2025], modality=["rgb", "chm", "rgb"])
    for tile_id, sample in _get_samples(tiles).items():
        assert _get_filled_slots(sample) == [tile_id in LEFT_TILES, True, True]


def test_modalities_without_dates(rgb_raster, left_half):
    samples = _get_samples(_cut([rgb_raster, left_half], modality=["rgb", "chm"]))
    for tile_id, sample in samples.items():
        assert _get_filled_slots(sample) == [tile_id in LEFT_TILES, True]


def test_the_order_of_the_table_does_not_change_the_samples(rgb_raster, left_half):
    tiles = _cut([rgb_raster, left_half], timestamp=[2024, 2025])
    shuffled = tiles.select(np.random.default_rng(0).permutation(len(tiles)))
    samples, shuffled_samples = _get_samples(tiles), _get_samples(shuffled)
    assert samples.keys() == shuffled_samples.keys()
    for tile_id, sample in samples.items():
        for image, shuffled_image in zip(sample, shuffled_samples[tile_id], strict=True):
            assert (image is None) == (shuffled_image is None)
            assert image is None or torch.equal(image, shuffled_image)


# =============================================================================
# The skipped images
# =============================================================================


def test_skipped_tiles_are_in_no_batch(rgba_raster):
    # With one date, a tile's row number is its id.
    tiles = _cut(rgba_raster, skip_conditions=SKIP_EMPTY)
    batches = ImageBatches(tiles, batch_size=3, device="cpu")
    batch_ids = [ids for ids, _ in batches]
    assert [len(ids) for ids in batch_ids] == [3, 3, 2]
    assert sorted(sum(batch_ids, [])) == RIGHT_TILES
    assert sorted(batches.skipped_rows) == LEFT_TILES
    # They aren't counted twice if the batches are used again.
    list(batches)
    assert sorted(batches.skipped_rows) == LEFT_TILES


def test_a_tile_skipped_on_one_date_only_is_kept(rgb_raster, rgba_raster):
    tiles = _cut([rgb_raster, rgba_raster], timestamp=[2024, 2025], skip_conditions=SKIP_EMPTY)
    batches = ImageBatches(tiles, batch_size=4, device="cpu")
    for ids, samples in batches:
        for tile_id, sample in zip(ids, samples):
            assert _get_filled_slots(sample) == [True, tile_id in RIGHT_TILES]

    # The rows skipped are those of the second date only.
    skipped = tiles.df.iloc[batches.skipped_rows]
    assert sorted(skipped[Col.TILE_ID]) == LEFT_TILES
    assert set(skipped[Col.TIMESTAMP]) == {2025}


def test_every_tile_can_be_skipped(rgba_raster):
    tiles = _cut(rgba_raster, skip_conditions=SKIP_EMPTY).select(LEFT_TILES)
    batches = ImageBatches(tiles, batch_size=4, device="cpu")
    assert list(batches) == []
    assert sorted(batches.skipped_rows) == list(range(8))


# =============================================================================
# The end of the loop
# =============================================================================


def _count_loader_threads():
    return sum("ThreadPoolExecutor" in thread.name for thread in threading.enumerate())


def test_the_threads_stop_if_the_loop_ends_early(rgb_raster):
    for _ in ImageBatches(_cut(rgb_raster), batch_size=2, device="cpu"):
        break
    assert _count_loader_threads() == 0


def test_a_missing_file_stops_the_loop(rgb_raster):
    batches = ImageBatches(_cut(rgb_raster), batch_size=2, device="cpu")
    rgb_raster.unlink()
    with pytest.raises(rasterio.errors.RasterioIOError, match="rgb.tif"):
        list(batches)
