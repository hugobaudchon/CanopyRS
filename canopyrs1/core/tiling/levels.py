"""Cutting the sources of one place into tiles at several levels: the same ground at several
resolutions, for example fine tiles for small trees and coarse ones for large trees."""

from collections.abc import Sequence
from dataclasses import dataclass

from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tiling.grid import grid_tiles


@dataclass(frozen=True)
class TileLevel:
    """The settings of the tiles of one level. They are those of ``grid_tiles``."""

    tile_size: int
    tile_overlap: float = 0.0
    ground_resolution: float | Sequence[float] | None = None
    scale_factor: float | None = None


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

    Raises a ValueError if there are no levels, or for the same reasons as ``grid_tiles``."""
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
    return Tiles.concat(tiles_per_level)
