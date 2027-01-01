"""Cutting the sources of one place into tiles at several levels: the same ground at several
resolutions, for example fine tiles for small trees and coarse ones for large trees."""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from canopyrs1.core.constants import Col
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tiling.grid import get_tile_step, grid_tiles


@dataclass(frozen=True)
class TileLevel:
    """The settings of the tiles of one level. They are those of ``grid_tiles``, so a list as
    ``ground_resolution`` has one value per source, and not one per level."""

    tile_size: int
    tile_overlap: float = 0.0
    ground_resolution: float | Sequence[float] | None = None
    scale_factor: float | None = None


def _warn_if_not_aligned(
    levels: Sequence[TileLevel],
    tiles_per_level: list[Tiles],
    main_source_id: int,
) -> None:
    """Warn if some tiles of a level don't start where a tile of the finest level does. The tiles of
    every level start at the same corner, so they line up if the distance between two tiles is a
    multiple of the finest level's."""
    # find the CRS of each level, and the distance between two of its tiles on the ground
    all_crs = set()
    distances = []
    for level, tiles in zip(levels, tiles_per_level):
        is_on_main_source = tiles.df[Col.SOURCE_ID] == main_source_id
        georef = tiles.df[Col.GEOREF][is_on_main_source].iloc[0]
        x_per_col, _, _, y_per_col, _, _ = georef["transform"]
        pixel_size = math.hypot(x_per_col, y_per_col)
        all_crs.add(georef["crs"])
        distances.append(get_tile_step(level.tile_size, level.tile_overlap) * pixel_size)

    # check that each distance is a multiple of the smallest one, past rounding errors
    are_multiples = True
    for distance in distances:
        ratio = distance / min(distances)
        if abs(ratio - round(ratio)) > 1e-3:
            are_multiples = False

    if len(all_crs) > 1 or not are_multiples:
        warnings.warn(
            "The tiles of the levels don't line up. Their objects can still be merged. To line "
            "them up, use the same tile_size and tile_overlap at every level, and resolutions that "
            "are multiples of the finest one, such as 0.03, 0.06 and 0.12",
            UserWarning,
            stacklevel=3,
        )


def grid_levels(
    sources: Sources,
    levels: Sequence[TileLevel],
    *,
    main_source: int = 0,
    cover_all_sources: bool = False,
    skip_conditions: dict | Sequence[dict | None] | None = None,
) -> Tiles:
    """Cut the sources of one place into tiles at each of ``levels``, and return them all in one
    table, level after level. Each tile has its own ``tile_id``. With one level, the tiles are those
    of ``grid_tiles``, which explains the other parameters: they are the same for every level.

    Warns if the tiles of the levels don't line up. Raises a ValueError if there are no levels, or
    for the same reasons as ``grid_tiles``."""
    if len(levels) == 0:
        raise ValueError("Give at least one level to cut the tiles at")

    tiles_per_level = []
    for level in levels:
        tiles = grid_tiles(
            sources,
            tile_size=level.tile_size,
            tile_overlap=level.tile_overlap,
            ground_resolution=level.ground_resolution,
            scale_factor=level.scale_factor,
            main_source=main_source,
            cover_all_sources=cover_all_sources,
            skip_conditions=skip_conditions,
        )
        tiles_per_level.append(tiles)

    if len(sources) > 0:
        main_source_id = sources.df[Col.SOURCE_ID].iloc[main_source]
        _warn_if_not_aligned(levels, tiles_per_level, main_source_id)
    return Tiles.concat(tiles_per_level)
