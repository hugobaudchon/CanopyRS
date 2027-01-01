import warnings

import numpy as np
import pytest

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import get_footprint
from canopyrs1.core.loading.loader import ImageLoader
from canopyrs1.core.tables.imagery import Sources
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.core.tiling.levels import TileLevel, grid_levels

# rgb_raster: 256 x 256 pixels of 1 m. Fine tiles of 64 pixels of 1 m make 4 rows of 4 tiles, and
# coarse tiles of 64 pixels of 2 m make 2 rows of 2.

FINE = TileLevel(tile_size=64, ground_resolution=1.0)
COARSE = TileLevel(tile_size=64, ground_resolution=2.0)


def _get_ground_sizes(tiles):
    """Return the width of the ground each tile shows, in metres."""
    widths = []
    for georef in tiles.df[Col.GEOREF]:
        min_x, _, max_x, _ = get_footprint(georef).bounds
        widths.append(round(max_x - min_x, 6))
    return widths


def test_each_level_has_its_own_tiles(rgb_raster):
    tiles = grid_levels(Sources.from_paths(rgb_raster), [FINE, COARSE])
    assert list(tiles.df[Col.TILE_ID]) == list(range(16 + 4))
    assert list(tiles.df[Col.GROUND_RESOLUTION]) == [1.0] * 16 + [2.0] * 4
    assert _get_ground_sizes(tiles) == [64] * 16 + [128] * 4


def test_levels_can_have_another_tile_size_and_overlap(rgb_raster):
    levels = [FINE, TileLevel(tile_size=32, tile_overlap=0.5, ground_resolution=2.0)]
    tiles = grid_levels(Sources.from_paths(rgb_raster), levels)
    # The coarse tiles start every 32 m, on 8 rows of 8.
    assert len(tiles) == 16 + 64
    assert _get_ground_sizes(tiles) == [64] * 80


def test_one_level_gives_the_tiles_of_grid_tiles(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    level = TileLevel(tile_size=100, tile_overlap=0.5, scale_factor=0.5)
    tiles = grid_levels(sources, [level])
    expected = grid_tiles(sources, tile_size=100, tile_overlap=0.5, scale_factor=0.5)
    assert tiles.df.equals(expected.df)


def test_the_dates_of_a_tile_share_its_id_at_each_level(rgb_raster, rgba_raster):
    sources = Sources.from_paths([rgb_raster, rgba_raster], timestamp=[2024, 2025])
    tiles = grid_levels(sources, [FINE, COARSE])
    assert list(tiles.df[Col.TILE_ID]) == [tile_id for tile_id in range(20) for _ in range(2)]
    assert list(tiles.df[Col.TIMESTAMP]) == [2024, 2025] * 20


def test_the_other_settings_are_those_of_every_level(rgb_raster, rgba_raster):
    conditions = {"ignore_black_white_alpha_tiles_threshold": 0.5}
    sources = Sources.from_paths([rgb_raster, rgba_raster], timestamp=[2024, 2025])
    tiles = grid_levels(sources, [FINE, COARSE], skip_conditions=[None, conditions])
    assert list(tiles.df[Col.SKIP_CONDITIONS]) == [None, conditions] * 20


def test_a_level_without_a_resolution_keeps_the_pixels_of_the_raster(rgb_raster):
    levels = [TileLevel(tile_size=128), COARSE]
    tiles = grid_levels(Sources.from_paths(rgb_raster), levels)
    assert tiles.df[Col.GROUND_RESOLUTION].isna().tolist() == [True] * 4 + [False] * 4
    assert _get_ground_sizes(tiles) == [128] * 8


def test_levels_of_a_raster_in_degrees(unprojected_raster):
    # The first level is in degrees, as the raster, and the second in UTM.
    levels = [TileLevel(tile_size=128), COARSE]
    tiles = grid_levels(Sources.from_paths(unprojected_raster), levels)
    assert tiles.df.crs == "EPSG:4326"
    assert {georef["crs"] for georef in tiles.df[Col.GEOREF]} == {"EPSG:4326", "EPSG:32618"}
    # In the table, they are all on the same ground.
    fine = tiles.df.geometry[tiles.df[Col.GROUND_RESOLUTION].isna()].union_all()
    coarse = tiles.df.geometry[tiles.df[Col.GROUND_RESOLUTION].notna()].union_all()
    assert fine.intersection(coarse).area > 0.95 * min(fine.area, coarse.area)


def _get_corners(tiles, ground_resolution):
    """Return the top-left corner of each tile of a level."""
    is_in_level = tiles.df[Col.GROUND_RESOLUTION] == ground_resolution
    georefs = tiles.df[Col.GEOREF][is_in_level]
    return {(georef["transform"][2], georef["transform"][5]) for georef in georefs}


@pytest.mark.parametrize("tile_size, tile_overlap", [(64, 0), (64, 0.5), (60, 0.75), (57, 0.6)])
def test_the_levels_line_up(rgb_raster, tile_size, tile_overlap):
    resolutions = [0.5, 1.0, 2.0]
    levels = [TileLevel(tile_size, tile_overlap, resolution) for resolution in resolutions]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        tiles = grid_levels(Sources.from_paths(rgb_raster), levels)
    # Every coarse tile starts where a tile of the next finer level does.
    assert _get_corners(tiles, 2.0) <= _get_corners(tiles, 1.0) <= _get_corners(tiles, 0.5)


@pytest.mark.parametrize("scale_factor", [1.0, 0.5])
def test_no_warning_for_a_single_level(rgb_raster, scale_factor):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        level = TileLevel(tile_size=100, tile_overlap=0.3, scale_factor=scale_factor)
        grid_levels(Sources.from_paths(rgb_raster), [level])


@pytest.mark.parametrize(
    "fine, coarse",
    [
        (TileLevel(64, 0.5, 1.0), TileLevel(64, 0.5, 1.5)),
        (TileLevel(64, 0.5, 1.0), TileLevel(50, 0.5, 2.0)),
        (TileLevel(64, 0.5, 1.0), TileLevel(64, 0.25, 1.0)),
        (TileLevel(64, 0.5), TileLevel(64, 0.5, scale_factor=0.4)),
    ],
)
def test_a_warning_if_the_levels_do_not_line_up(rgb_raster, fine, coarse):
    with pytest.warns(UserWarning, match="don't line up"):
        tiles = grid_levels(Sources.from_paths(rgb_raster), [fine, coarse])
    assert len(tiles) > 0


def test_a_warning_if_the_levels_are_not_in_the_same_crs(unprojected_raster):
    levels = [TileLevel(tile_size=128), COARSE]
    with pytest.warns(UserWarning, match="don't line up"):
        grid_levels(Sources.from_paths(unprojected_raster), levels)


def test_the_loader_reads_all_the_levels(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    both = dict(ImageLoader(grid_levels(sources, [FINE, COARSE])))
    fine = dict(ImageLoader(grid_levels(sources, [FINE])))
    coarse = dict(ImageLoader(grid_levels(sources, [COARSE])))
    assert len(both) == 20
    for row in range(16):
        np.testing.assert_array_equal(both[row], fine[row])
    for row in range(4):
        np.testing.assert_array_equal(both[16 + row], coarse[row])


def test_there_must_be_a_level(rgb_raster):
    with pytest.raises(ValueError, match="at least one level"):
        grid_levels(Sources.from_paths(rgb_raster), [])


def test_without_sources():
    assert len(grid_levels(Sources.build(georef=[]), [FINE, COARSE])) == 0
