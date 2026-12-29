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

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, crs_to_pixel, get_pixel_footprint, window_georef
from canopyrs1.core.geometry.shapes import get_largest_part
from canopyrs1.core.tables.imagery import Crops, Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.grid import get_georefs_on_sources, get_pixel_grid


def _crop_squares(
    shapes: np.ndarray,
    tile_size: int | None,
    variable_size: bool,
    pixel_buffer: int,
    min_tile_size: int | None,
) -> list[tuple[int, int, int]]:
    """Return the square to cut around each of ``shapes`` (in pixels of the pixel grid), as
    (col_off, row_off, size): centred on the middle of the shape's largest part. The size is
    ``tile_size``, or, with ``variable_size``, fitted to the shape (see ``object_crops``)."""
    # the middle of each shape's largest part
    parts = np.empty(len(shapes), dtype=object)
    parts[:] = [get_largest_part(shape) for shape in shapes]
    middles = shapely.centroid(parts)
    xs, ys = shapely.get_x(middles), shapely.get_y(middles)

    # the size of each square
    if variable_size:
        # twice the furthest the part goes from its middle, plus the buffer on each side
        min_x, min_y, max_x, max_y = shapely.bounds(parts).T
        reach = np.max([xs - min_x, max_x - xs, ys - min_y, max_y - ys], axis=0)
        sizes = 2 * reach + 2 * pixel_buffer
        if tile_size is not None:
            sizes = np.minimum(sizes, tile_size)
        if min_tile_size is not None:
            sizes = np.maximum(sizes, min_tile_size)
        sizes = np.maximum(sizes.astype(int), 1)
    else:
        sizes = np.full(len(shapes), tile_size)

    return [
        (math.floor(x - size / 2), math.floor(y - size / 2), int(size))
        for x, y, size in zip(xs, ys, sizes)
    ]


def _share_inside(shapes: np.ndarray, pixel_grid: Georef) -> np.ndarray:
    """Return, for each of ``shapes`` (in pixels of ``pixel_grid``), the share of its area that
    is inside the pixel grid, from 0 to 1. A shape without an area, such as a point, counts as
    fully inside."""
    shapes = shapely.make_valid(shapes)
    area = shapely.area(shapes)
    inside = shapely.area(shapely.intersection(shapes, get_pixel_footprint(pixel_grid)))
    return np.divide(inside, area, out=np.ones(len(shapes)), where=area > 0)


def _tile_sources(tiles: pd.DataFrame, files: pd.Series) -> Sources:
    """Return the sources ``tiles`` were cut from, by ``source_id``, read from their ``files``
    (one per tile row)."""
    rows = tiles.assign(file=files).drop_duplicates(Col.SOURCE_ID).sort_values(Col.SOURCE_ID)
    sources = Sources.from_paths(
        rows["file"].to_list(),
        modality=rows[Col.MODALITY].to_list(),
        timestamp=rows[Col.TIMESTAMP].to_list(),
    )
    return sources.select(range(len(rows)), columns={Col.SOURCE_ID: rows[Col.SOURCE_ID].to_list()})


def object_crops(
    objects: Objects,
    tiles: Tiles,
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
    same objects with their crop. The crops are only windows: no pixel is read here. If there are
    no objects, both tables are empty.

    Each crop is centred on its object (on its largest part, if it has several). It has one row
    per source of its object's tile (only those of the object's ``timestamp``, if it has one),
    and these rows share its ``crop_id``: as for tiles, the same ground at each source's own pixel
    size. A crop is cut from the source files, so it can reach past the edges of the tile. On
    tiles without a source, such as a folder of images, it is cut from the tile's own file.

    The returned objects are the same ones, still on their tile, each with its ``crop_id``.

    - ``objects``, ``tiles``: the objects to cut crops around, and the tiles they are on.
    - ``tile_size``: the width and height of a crop on the main source, in pixels. With
      ``variable_size``, it is the largest size allowed, and None means no limit.
    - ``variable_size``: if True, each crop is just large enough to hold its object plus
      ``pixel_buffer``.
    - ``pixel_buffer``: with ``variable_size``, the pixels added on each side of the object.
    - ``min_tile_size``: with ``variable_size``, the smallest size allowed, in pixels.
    - ``main_source``: the ``source_id`` of the source whose pixels the crops are laid over.
    - ``ground_resolution``, ``scale_factor``: the pixel size of the crops, as in ``grid_tiles``.
    - ``min_intersection_ratio``: objects with less than this share of their area inside the main
      source get no crop, and are left out of the objects returned. From 0 to 1; at 0, the
      default, no object is left out.

    Raises a ValueError if:

    - ``tile_size`` is missing or under 1 without ``variable_size``;
    - ``tile_size`` or ``min_tile_size`` is under 1, or ``pixel_buffer`` is negative, with
      ``variable_size``;
    - an object isn't on ``tiles``, or has an empty geometry, or a ``timestamp`` its tile
      doesn't have;
    - a tile has neither a file nor a source file, or several rows without a ``source_id``;
    - ``main_source`` isn't a source of the tiles;
    - ``ground_resolution`` or ``scale_factor`` can't be used (see ``grid_tiles``)."""
    # check the sizes
    if not variable_size and (tile_size is None or tile_size < 1):
        raise ValueError(f"Crops of a fixed size need a tile_size of at least 1: got {tile_size}")
    sizes = [size for size in (tile_size, min_tile_size) if size is not None]
    if variable_size and (min(sizes, default=1) < 1 or pixel_buffer < 0):
        raise ValueError(
            f"Crops of a variable size need a tile_size and a min_tile_size of at least 1, or "
            f"None, and a pixel_buffer of 0 or more: got {tile_size}, {min_tile_size} and "
            f"{pixel_buffer}"
        )

    # each object's geometry, in its tile's CRS
    geometry = objects.get_geometry_in_tile_coords(tiles).to_numpy()
    if shapely.is_empty(geometry).any():
        raise ValueError("Some objects have an empty geometry: no crop can be centred on them")

    # the rows of each object's tile, at its date if it has one: its crop has a row for each
    rows_of_tile = tiles.df.groupby(Col.TILE_ID).indices
    row_dates = tiles.df[Col.TIMESTAMP].to_numpy()
    dates = objects.df.get(Col.TIMESTAMP, [None] * len(objects))
    object_rows = [
        [row for row in rows_of_tile[tile_id] if pd.isna(date) or row_dates[row] == date]
        for tile_id, date in zip(objects.df[Col.TILE_ID], dates)
    ]
    if not all(object_rows):
        raise ValueError("Some objects have a timestamp that none of their tile's rows has")

    # the file each tile row is cut from: its source's, or else its own
    files = tiles.df[Col.SOURCE_PATH].fillna(tiles.df[Col.PATH])
    if files.isna().any():
        raise ValueError("Some tiles have neither a file nor a source file")
    has_sources = Col.SOURCE_ID in tiles.df.columns
    if not has_sources and any(len(rows) > 1 for rows in object_rows):
        raise ValueError("Tiles with several rows need a source_id, to cut crops on each source")
    row_sources = tiles.df[Col.SOURCE_ID].to_numpy() if has_sources else np.zeros(len(tiles), int)

    # the objects cut on the same pixel grid: all of them, or those of each file if the tiles have
    # no sources. The tiles of a group share their CRS
    groups = {}
    for k, (row, *_) in enumerate(object_rows):
        file = None if has_sources else files.iloc[row]
        tile_crs = tiles.df[Col.GEOREF].iloc[row]["crs"]
        groups.setdefault((file, tile_crs), []).append(k)

    georefs = [[] for _ in range(len(objects))]  # those of each object's crop, one per row
    kept = np.ones(len(objects), dtype=bool)
    for (file, tile_crs), group in groups.items():
        # the pixel grid, and each source's pixel size in it
        sources = _tile_sources(tiles.df, files) if has_sources else Sources.from_paths(file)
        source_ids = sources.df[Col.SOURCE_ID].to_list()
        if main_source not in source_ids:
            raise ValueError(f"main_source {main_source} isn't a source of the tiles: {source_ids}")
        main_row = source_ids.index(main_source)
        pixel_grid, _, pixel_sizes = get_pixel_grid(
            sources, main_row, ground_resolution, scale_factor
        )

        # the objects in pixels of the pixel grid
        shapes = geometry[group]
        if tile_crs is not None and tile_crs != pixel_grid["crs"]:
            shapes = gpd.GeoSeries(shapes, crs=tile_crs).to_crs(pixel_grid["crs"]).to_numpy()
        shapes = crs_to_pixel(shapes, pixel_grid)

        # the objects too far outside the main source
        if min_intersection_ratio > 0:
            kept[group] = _share_inside(shapes, pixel_grid) >= min_intersection_ratio - 1e-9

        # a square around each object
        squares = [
            window_georef(pixel_grid, col_off=col_off, row_off=row_off, width=size, height=size)
            for col_off, row_off, size in _crop_squares(
                shapes, tile_size, variable_size, pixel_buffer, min_tile_size
            )
        ]

        # a row per square and source of the object's tile
        pairs = [
            (i, source_ids.index(row_sources[row]))
            for i, k in enumerate(group)
            for row in object_rows[k]
        ]
        on_sources = get_georefs_on_sources(squares, pairs, sources, pixel_sizes, main_row)
        for (i, _), georef in zip(pairs, on_sources):
            georefs[group[i]].append(georef)

    # the crops, one per object kept, in the objects' order
    kept_rows = np.flatnonzero(kept)
    crop_rows = [(crop_id, row) for crop_id, k in enumerate(kept_rows) for row in object_rows[k]]
    per_crop = tiles.df.iloc[[row for _, row in crop_rows]]
    columns = {
        Col.CROP_ID: [crop_id for crop_id, _ in crop_rows],
        Col.BANDS: per_crop[Col.BANDS].to_list(),
    }
    if has_sources:
        columns[Col.SOURCE_ID] = per_crop[Col.SOURCE_ID].to_list()
    crops = Crops.build(
        georef=[georef for k in kept_rows for georef in georefs[k]],
        source_path=files.loc[per_crop.index].to_list(),
        modality=per_crop[Col.MODALITY].to_list(),
        timestamp=per_crop[Col.TIMESTAMP].to_list(),
        columns=columns,
    )

    # the same objects, each with its crop
    cropped_objects = objects.select(kept_rows, columns={Col.CROP_ID: range(len(kept_rows))})
    return crops, cropped_objects
