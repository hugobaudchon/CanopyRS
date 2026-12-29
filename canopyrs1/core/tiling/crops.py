"""Cutting one crop around each object, as a window: no pixel is read.

- The pixel grid is the main source's pixels at the requested resolution, as in ``grid_tiles``.
- A crop is a square of the pixel grid, centred on its object, on each source of its tile.
"""

import math
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, crs_to_pixel, get_pixel_footprint, window_georef
from canopyrs1.core.geometry.shapes import get_largest_part
from canopyrs1.core.tables.imagery import Crops, Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.grid import get_georefs_on_sources, get_pixel_grid

# Columns only used while cutting the crops: they are in none of the tables returned.
_OBJECT_ROW = "object_row"
_OBJECT_TIMESTAMP = "object_timestamp"
_SHARE_INSIDE = "share_inside"


def _check_sizes(
    tile_size: int | None,
    variable_size: bool,
    pixel_buffer: int,
    min_tile_size: int | None,
) -> None:
    """Raise a ValueError if crops can't have these sizes (see ``object_crops``)."""
    if not variable_size and (tile_size is None or tile_size < 1):
        raise ValueError(f"Crops of a fixed size need a tile_size of at least 1: got {tile_size}")
    sizes = [size for size in (tile_size, min_tile_size) if size is not None]
    if variable_size and (min(sizes, default=1) < 1 or pixel_buffer < 0):
        raise ValueError(
            f"Crops of a variable size need a tile_size and a min_tile_size of at least 1, or "
            f"None, and a pixel_buffer of 0 or more: got {tile_size}, {min_tile_size} and "
            f"{pixel_buffer}"
        )


def _match_objects_with_tiles(objects: Objects, tiles: Tiles) -> gpd.GeoDataFrame:
    """Return one row per object and row of its tile, with the object's geometry and row number,
    and the tile's columns. An object with a ``timestamp`` is only matched with its tile's rows of
    that date. Raises a ValueError if an object has no match."""
    objects.check_ids(tiles)

    # objects without a CRS are in their tile's pixels: move them to the coordinates of its file
    if objects.has_crs and tiles.has_crs:
        geometry = objects.df.geometry
    else:
        geometry = objects.get_geometry_in_tile_coords(tiles)

    object_columns = gpd.GeoDataFrame(
        {
            _OBJECT_ROW: range(len(objects)),
            _OBJECT_TIMESTAMP: objects.df.get(Col.TIMESTAMP),
            Col.TILE_ID: objects.df[Col.TILE_ID],
        },
        geometry=geometry,
    )
    tile_columns = tiles.df.drop(columns=[Col.GEOMETRY, Col.GEOREF])
    matches = object_columns.merge(tile_columns, on=Col.TILE_ID)

    has_no_date = matches[_OBJECT_TIMESTAMP].isna()
    has_same_date = matches[_OBJECT_TIMESTAMP] == matches[Col.TIMESTAMP]
    matches = matches[has_no_date | has_same_date]
    if matches[_OBJECT_ROW].nunique() < len(objects):
        raise ValueError("Some objects have a timestamp that none of their tile's rows has")
    return matches


def _split_by_file(matches: gpd.GeoDataFrame) -> list[tuple[Sources, gpd.GeoDataFrame]]:
    """Return the rows of ``matches`` cut from each file, with that file as their only source: the
    ``source_path`` of their tile, or else its own file. This is for tiles without sources, such
    as a folder of images."""
    if Col.SOURCE_ID in matches.columns or matches[_OBJECT_ROW].duplicated().any():
        raise ValueError(
            "Tiles with a source_id, or with several rows, need the sources they were cut from"
        )
    files = matches[Col.SOURCE_PATH].fillna(matches[Col.PATH])
    if files.isna().any():
        raise ValueError("Some tiles have neither a file nor a source file")

    groups = []
    for file, rows in matches.groupby(files):
        source = Sources.from_paths(file)
        rows = rows.copy()
        rows[Col.SOURCE_ID] = source.df[Col.SOURCE_ID].iloc[0]
        groups.append((source, rows))
    return groups


def _crop_window(
    shape: BaseGeometry,
    pixel_grid: Georef,
    tile_size: int | None,
    variable_size: bool,
    pixel_buffer: int,
    min_tile_size: int | None,
) -> Georef:
    """Return the square window to cut around ``shape`` (in pixels of ``pixel_grid``), centred on
    its largest part. The sizes are those of ``object_crops``."""
    shape = get_largest_part(shape)
    x, y = shape.centroid.x, shape.centroid.y

    if variable_size:
        # large enough to hold the whole shape, plus the buffer on each side
        min_x, min_y, max_x, max_y = shape.bounds
        half_size = max(x - min_x, max_x - x, y - min_y, max_y - y) + pixel_buffer
        size = int(2 * half_size)
        if tile_size is not None:
            size = min(size, tile_size)
        if min_tile_size is not None:
            size = max(size, min_tile_size)
        size = max(size, 1)
    else:
        size = tile_size

    return window_georef(
        pixel_grid,
        col_off=math.floor(x - size / 2),
        row_off=math.floor(y - size / 2),
        width=size,
        height=size,
    )


def _share_inside(shapes: np.ndarray, pixel_grid: Georef) -> np.ndarray:
    """Return, for each of ``shapes`` (in pixels of ``pixel_grid``), the share of its area that
    is inside the pixel grid, from 0 to 1. A shape without an area, such as a point, counts as
    fully inside."""
    shapes = shapely.make_valid(shapes)
    area = shapely.area(shapes)
    inside = shapely.area(shapely.intersection(shapes, get_pixel_footprint(pixel_grid)))
    return np.divide(inside, area, out=np.ones(len(shapes)), where=area > 0)


def _cut_from_sources(
    rows: gpd.GeoDataFrame,
    windows: list[Georef],
    sources: Sources,
    pixel_sizes: list[float],
    main_source: int,
) -> gpd.GeoDataFrame:
    """Return ``rows`` with the georef of their crop and the file it is cut from: the ground of
    each row's window, on the row's source."""
    source_ids = pd.Index(sources.df[Col.SOURCE_ID])
    source_rows = source_ids.get_indexer(rows[Col.SOURCE_ID])
    pairs = list(enumerate(source_rows))

    rows = rows.copy()
    rows[Col.GEOREF] = get_georefs_on_sources(windows, pairs, sources, pixel_sizes, main_source)
    rows[Col.SOURCE_PATH] = sources.get_disk_paths().iloc[source_rows].to_list()
    return rows


def object_crops(
    objects: Objects,
    tiles: Tiles,
    sources: Sources | None = None,
    *,
    tile_size: int | None,
    variable_size: bool = False,
    pixel_buffer: int = 5,
    min_tile_size: int | None = None,
    main_source: int = 0,
    ground_resolution: float | Sequence[float] | None = None,
    scale_factor: float | None = None,
    min_intersection_ratio: float = 0.0,
) -> tuple[Crops, Objects]:
    """Cut one square crop around each object and return ``(crops, objects)``: the crops, and the
    same objects, still on their tile, each with its ``crop_id``. The crops are only windows: no
    pixel is read here. If there are no objects, both tables are empty.

    Each crop is centred on its object (on its largest part, if it has several). It has one row
    per source of its object's tile (only those of the object's ``timestamp``, if it has one),
    and these rows share its ``crop_id``: as for tiles, the same ground at each source's own pixel
    size. A crop is cut from the source files, so it can reach past the edges of the tile.

    - ``objects``, ``tiles``: the objects to cut crops around, and the tiles they are on.
    - ``sources``: the sources the tiles were cut from. None for tiles without a ``source_id``,
      such as a folder of images: each crop is then cut from its tile's ``source_path``, or else
      its own file.
    - ``tile_size``: the width and height of a crop on the main source, in pixels. With
      ``variable_size``, it is the largest size allowed, and None means no limit.
    - ``variable_size``: if True, each crop is just large enough to hold its object plus
      ``pixel_buffer``.
    - ``pixel_buffer``: with ``variable_size``, the pixels added on each side of the object.
    - ``min_tile_size``: with ``variable_size``, the smallest size allowed, in pixels.
    - ``main_source``, ``ground_resolution``, ``scale_factor``: the source whose pixels the crops
      are laid over, and the pixel size of the crops, as in ``grid_tiles``.
    - ``min_intersection_ratio``: objects with less than this share of their area inside the main
      source get no crop, and are left out of the objects returned. From 0 to 1; at 0, the
      default, no object is left out.

    Raises a ValueError if:

    - ``tile_size`` is missing or under 1 without ``variable_size``;
    - ``tile_size`` or ``min_tile_size`` is under 1, or ``pixel_buffer`` is negative, with
      ``variable_size``;
    - an object isn't on ``tiles``, or has an empty geometry, or a ``timestamp`` its tile
      doesn't have;
    - a tile isn't on ``sources``, or ``sources`` is missing for tiles with a ``source_id`` or for
      an object whose tile has several rows;
    - without ``sources``, an object's tile has neither a file nor a source file;
    - ``main_source``, ``ground_resolution`` or ``scale_factor`` can't be used (see
      ``grid_tiles``)."""
    # check the inputs
    _check_sizes(tile_size, variable_size, pixel_buffer, min_tile_size)
    if objects.df.geometry.is_empty.any():
        raise ValueError("Some objects have an empty geometry: no crop can be centred on them")
    if sources is not None:
        tiles.check_ids(sources)
    if len(objects) == 0:
        return Crops.build(georef=[]), objects.select([], columns={Col.CROP_ID: []})

    # match each object with the rows of its tile: each match becomes one row of the crops
    matches = _match_objects_with_tiles(objects, tiles)
    if sources is not None:
        groups = [(sources, matches)]
    else:
        groups = _split_by_file(matches)

    # cut the crops of each group
    cut_groups = []
    for group_sources, rows in groups:
        pixel_grid, _, pixel_sizes = get_pixel_grid(
            group_sources, main_source, ground_resolution, scale_factor
        )
        geometry = rows.geometry
        if geometry.crs is not None:
            geometry = geometry.to_crs(pixel_grid["crs"])
        shapes = crs_to_pixel(geometry, pixel_grid)

        windows = []
        for shape in shapes:
            window = _crop_window(
                shape, pixel_grid, tile_size, variable_size, pixel_buffer, min_tile_size
            )
            windows.append(window)

        rows = _cut_from_sources(rows, windows, group_sources, pixel_sizes, main_source)
        rows[_SHARE_INSIDE] = _share_inside(shapes, pixel_grid)
        cut_groups.append(rows)
    crop_rows = pd.concat(cut_groups).sort_index()  # back in the objects' order

    # leave out the objects too far outside the main source
    crop_rows = crop_rows[crop_rows[_SHARE_INSIDE] >= min_intersection_ratio - 1e-9]

    # build the crops, numbered from 0, and give each object its crop
    crop_ids, kept_objects = pd.factorize(crop_rows[_OBJECT_ROW])
    columns = {Col.CROP_ID: crop_ids, Col.BANDS: crop_rows[Col.BANDS].to_list()}
    if sources is not None:
        columns[Col.SOURCE_ID] = crop_rows[Col.SOURCE_ID].to_list()
    crops = Crops.build(
        georef=crop_rows[Col.GEOREF],
        source_path=crop_rows[Col.SOURCE_PATH].to_list(),
        modality=crop_rows[Col.MODALITY].to_list(),
        timestamp=crop_rows[Col.TIMESTAMP].to_list(),
        columns=columns,
    )
    cropped_objects = objects.select(kept_objects, columns={Col.CROP_ID: range(len(kept_objects))})
    return crops, cropped_objects
