"""Putting labels on tiles: each label is cut to the tiles it overlaps."""

import geopandas as gpd
import numpy as np
from shapely.geometry import MultiPoint, Point
from shapely.geometry.base import BaseGeometry

from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.geometry.shapes import get_overlaps, infer_geom_kind, repair_polygon
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects

# The area of the whole label a piece comes from. Only used while cutting the labels.
_LABEL_AREA = "label_area"


def _repair_shape(shape: BaseGeometry) -> BaseGeometry:
    """Return ``shape`` repaired if it is a polygon (see ``repair_polygon``). A point is returned
    unchanged."""
    if isinstance(shape, (Point, MultiPoint)):
        return shape
    return repair_polygon(shape)


def _cut_to_tiles(labels: gpd.GeoDataFrame, tiles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return one row per label and tile it overlaps: the label's row, with the geometry cut to
    the tile's, the tile's ``tile_id``, and the area of the whole label."""
    label_rows, tile_rows = get_overlaps(labels.geometry, tiles.geometry)
    pieces = labels.iloc[label_rows].reset_index(drop=True)
    overlapped_tiles = tiles.iloc[tile_rows].reset_index(drop=True)

    pieces[_LABEL_AREA] = pieces.geometry.area
    pieces[Col.TILE_ID] = overlapped_tiles[Col.TILE_ID]
    cut_shapes = pieces.geometry.intersection(overlapped_tiles.geometry, align=False)
    pieces[Col.GEOMETRY] = cut_shapes.map(_repair_shape).to_numpy()
    return pieces


def labels_on_tiles(
    labels: Objects,
    tiles: Tiles,
    *,
    min_intersection_ratio: float = 0.9,
) -> Objects:
    """Cut each of ``labels`` to the tiles it overlaps, and return the pieces, in the CRS of
    ``tiles``. Each piece is a new object on its tile (``tile_id``), with its own ``object_id``
    and the other columns of its label. On tiles assigned to AOIs (see ``assign_to_aois``), only
    what is inside the tile's AOI counts.

    A piece is kept if it is more than ``min_intersection_ratio`` of its label, and more than half
    a pixel wide and high. A point is kept if it is inside the tile, not on its edge.

    A tree labelled at several dates keeps one ``object_id`` for its pieces on the same tile. A box
    whose piece is no longer a rectangle, such as one cut by a slanted AOI, becomes a mask.

    Raises a ValueError if ``labels`` or ``tiles`` have no CRS, or if ``min_intersection_ratio``
    isn't from 0 to under 1."""
    if not labels.has_crs or not tiles.has_crs:
        raise ValueError("Labels are put on tiles by location: both need a CRS")
    if not 0 <= min_intersection_ratio < 1:
        raise ValueError(
            f"min_intersection_ratio must be from 0 to under 1: got {min_intersection_ratio}"
        )

    # keep one row per tile, as its rows on several sources show the same ground
    is_repeated = tiles.df[Col.TILE_ID].duplicated()
    tiles = tiles.select(np.flatnonzero(~is_repeated))

    # move the labels to the tiles' CRS, and cut them
    labels_df = labels.df.to_crs(tiles.df.crs)
    labels_df[Col.GEOMETRY] = labels_df.geometry.map(_repair_shape).to_numpy()
    pieces = _cut_to_tiles(labels_df, tiles.df)

    # keep the pieces with enough of their label, and every point
    is_point = pieces[Col.GEOM_KIND] == GeomKind.POINT
    is_enough = pieces.geometry.area > min_intersection_ratio * pieces[_LABEL_AREA]
    pieces = pieces[is_point | is_enough].reset_index(drop=True)

    # find the kind of the boxes that were cut, as they may no longer be rectangles
    is_box = pieces[Col.GEOM_KIND] == GeomKind.BOX
    is_cut = pieces.geometry.area < (1 - 1e-9) * pieces[_LABEL_AREA]  # past rounding errors
    cut_boxes = is_box & is_cut
    pieces.loc[cut_boxes, Col.GEOM_KIND] = infer_geom_kind(pieces.geometry[cut_boxes])

    # give a new id to each label on each tile: a tree's rows at several dates share it
    same_label_and_tile = pieces.groupby([Col.OBJECT_ID, Col.TILE_ID], sort=False)
    pieces[Col.OBJECT_ID] = same_label_and_tile.ngroup()
    on_tiles = Objects(pieces.drop(columns=_LABEL_AREA))

    # leave out the pieces of half a pixel or less, but no point
    bounds = on_tiles.get_geometry_in_tile_coords(tiles, pixels=True).bounds
    width = bounds["maxx"] - bounds["minx"]
    height = bounds["maxy"] - bounds["miny"]
    is_large_enough = (width > 0.5) & (height > 0.5)
    is_point = on_tiles.df[Col.GEOM_KIND] == GeomKind.POINT
    return on_tiles.select(np.flatnonzero(is_large_enough | is_point))
