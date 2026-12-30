"""Removing the objects found near the edge of their tile, where trees are often cut. The next
tile, if it overlaps enough, sees them whole."""

import numpy as np
import shapely

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import get_footprints
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects


def drop_edge_objects(objects: Objects, tiles: Tiles, margin: float) -> Objects:
    """Return the objects that are entirely inside their tile, away from its edges by at least
    ``margin``. The others are left out.

    ``margin`` is a share of the tile's size, from 0 to under 0.5: 0.05 leaves out a band of 5% of
    the tile's width on the left and right, and of 5% of its height at the top and bottom. With 0,
    every object is kept.

    Raises a ValueError if ``margin`` is out of range, if the objects or the tiles have no CRS, or
    if an object's tile isn't in ``tiles``."""
    # check the inputs
    if not 0 <= margin < 0.5:
        raise ValueError(f"The margin must be from 0 to under 0.5: got {margin}")
    if not objects.has_crs or not tiles.has_crs:
        raise ValueError("The objects and their tiles need a CRS")
    objects.check_ids(tiles)
    if margin == 0:
        return objects

    # shrink each tile by the margin: a tile's rows on several sources show the same ground
    unique_tiles = tiles.df.drop_duplicates(Col.TILE_ID)
    footprints = get_footprints(unique_tiles[Col.GEOREF].to_list(), objects.df.crs)
    inner_areas = footprints.scale(1 - 2 * margin, 1 - 2 * margin)
    inner_areas.index = unique_tiles[Col.TILE_ID]

    # keep the objects inside their tile's inner area
    inner_area_of_object = inner_areas.loc[objects.df[Col.TILE_ID]]
    is_inside = shapely.within(objects.df.geometry.to_numpy(), inner_area_of_object.to_numpy())
    return objects.select(np.flatnonzero(is_inside))
