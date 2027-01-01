"""Cutting the sources of one place into tiles along the same lines on the ground, as windows:
no pixel is read.

- The main grid is the main source's pixels at the requested resolution: its CRS, its pixel size
  and its starting corner.
- The tile windows are the squares the tiles are cut along, laid over the main grid.
- Each source has its own pixel grid, and its tiles are whole pixels of it. Neighbouring tiles then
  share their pixels, so they can be read together.
"""

import math
import warnings
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from shapely.geometry.base import BaseGeometry

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import (
    Georef,
    crs_to_pixel,
    get_footprint,
    is_north_up,
    resize_georef,
    window_georef,
)
from canopyrs1.core.geometry.shapes import get_overlaps
from canopyrs1.core.raster.open import open_raster
from canopyrs1.core.raster.read import check_skip_conditions
from canopyrs1.core.raster.resampling import get_resampled_georef
from canopyrs1.core.tables.imagery import Sources, Tiles


def get_tile_step(tile_size: int, tile_overlap: float) -> int:
    """Return how many pixels after a tile the next one starts."""
    return int((1 - tile_overlap) * tile_size)


def _tile_windows(
    main_grid: Georef,
    area: BaseGeometry,
    tile_size: int,
    step: int,
) -> list[Georef]:
    """Return the tile windows over ``main_grid`` covering ``area`` (in the main grid's CRS),
    row after row: ``tile_size`` pixels wide, every ``step`` pixels from the main grid's top-left
    pixel, starting before it or going past its last pixel where ``area`` does."""
    # find the rows and columns of tile windows the area needs, past rounding errors
    min_col, min_row, max_col, max_row = crs_to_pixel(area, main_grid).bounds
    cols = range(math.floor(min_col / step + 1e-9), math.ceil(max_col / step - 1e-9))
    rows = range(math.floor(min_row / step + 1e-9), math.ceil(max_row / step - 1e-9))

    windows = []
    for row in rows:
        for col in cols:
            window = window_georef(
                main_grid,
                col_off=col * step,
                row_off=row * step,
                width=tile_size,
                height=tile_size,
            )
            windows.append(window)
    return windows


def _footprints_in_main_grid(
    sources: Sources,
    main_grid: Georef,
    main_source: int,
) -> gpd.GeoSeries:
    """Return every source's footprint in the CRS of ``main_grid``, the main source's being the
    main grid's own extent."""
    footprints = sources.df.geometry
    if sources.df.crs is not None:
        footprints = footprints.to_crs(main_grid["crs"])
    footprints = gpd.GeoSeries(footprints.to_numpy())
    footprints[main_source] = get_footprint(main_grid)
    return footprints


def _tile_pixel_sizes(
    sources: Sources,
    footprints: gpd.GeoSeries,
    ground_resolution: float | Sequence[float] | None,
) -> list[float]:
    """Return the pixel size of each source's tiles, in the units of its ``footprints``' CRS:
    ``ground_resolution`` (one value, or one per source), or else each source's own. Warns if a
    single value makes some sources coarser and others finer, which may not be intended."""
    # one value per source
    if np.ndim(ground_resolution) > 0:
        return [float(value) for value in ground_resolution]

    # no value: get each source's own pixel size, from the ground its pixels cover
    own_sizes = []
    for footprint, georef in zip(footprints, sources.df[Col.GEOREF]):
        n_pixels = georef["width"] * georef["height"]
        own_sizes.append(math.sqrt(footprint.area / n_pixels))
    if ground_resolution is None:
        return own_sizes

    # a single value: warn if it makes some sources coarser and others finer
    factors = [ground_resolution / own_size for own_size in own_sizes]
    if max(factors) > 1.01 and min(factors) < 0.99:
        details = []
        for path, own_size, factor in zip(sources.get_disk_paths(), own_sizes, factors):
            details.append(f"{Path(path).name} ({own_size:.3g} per pixel, ×{factor:.2g})")
        warnings.warn(
            f"A ground_resolution of {ground_resolution} makes some sources coarser and others "
            f"finer: {', '.join(details)}. Pass one ground_resolution per source if that isn't "
            f"intended",
            UserWarning,
            stacklevel=4,
        )
    return [float(ground_resolution)] * len(sources)


def _get_source_grid(
    source: Georef,
    main_grid: Georef,
    pixel_size: float,
    main_pixel_size: float,
    keeps_its_pixels: bool,
) -> Georef:
    """Return the pixel grid of ``source``, a source other than the main one, with its bands, dtype
    and nodata. ``pixel_size`` and ``main_pixel_size`` are those of its tiles and of the main
    source's, and ``keeps_its_pixels`` says that no other size was asked for."""
    # moving a source to another CRS can change its pixel size by up to 0.1%
    has_same_pixel_size = math.isclose(pixel_size, main_pixel_size, rel_tol=1e-3)
    has_same_crs = source["crs"] == main_grid["crs"]
    has_same_directions = is_north_up(source) and is_north_up(main_grid)

    if has_same_pixel_size:
        # use the main grid: both sources then have exactly the same tiles
        grid = main_grid
    elif keeps_its_pixels and has_same_crs and has_same_directions:
        # use the source's own pixels: they are read without resampling
        grid = source
    else:
        # use the main grid, in larger or smaller pixels
        factor = main_pixel_size / pixel_size
        width = max(1, round(main_grid["width"] * factor))
        height = max(1, round(main_grid["height"] * factor))
        grid = resize_georef(main_grid, width, height)

    return {
        **grid,
        "count": source["count"],
        "dtype": source["dtype"],
        "nodata": source["nodata"],
    }


def get_pixel_grids(
    sources: Sources,
    main_source: int,
    ground_resolution: float | Sequence[float] | None,
    scale_factor: float | None,
) -> tuple[list[Georef], gpd.GeoSeries]:
    """Return the pixel grid of each of ``sources``, and its footprint in the CRS of the main grid,
    that of the row ``main_source``. The parameters, the warning and the errors are those of
    ``grid_tiles``."""
    # check the main source and the resolutions
    if not 0 <= main_source < len(sources):
        raise ValueError(f"main_source {main_source} isn't one of the {len(sources)} sources")
    if scale_factor is not None and len(sources) > 1:
        raise ValueError("A scale_factor only works for one source: use a ground_resolution")
    has_one_per_source = np.ndim(ground_resolution) > 0
    if has_one_per_source and len(ground_resolution) != len(sources):
        raise ValueError(
            f"Give one ground_resolution per source: got {len(ground_resolution)} for "
            f"{len(sources)} sources"
        )

    # make the main grid: the main source's pixels at the requested resolution
    main_resolution = ground_resolution[main_source] if has_one_per_source else ground_resolution
    with open_raster(sources.get_disk_paths()[main_source]) as src:
        main_grid = get_resampled_georef(
            src,
            ground_resolution=main_resolution,
            scale_factor=scale_factor,
        )

    # find where each source is on the main grid, and the pixel size of its tiles
    footprints = _footprints_in_main_grid(sources, main_grid, main_source)
    pixel_sizes = _tile_pixel_sizes(sources, footprints, ground_resolution)

    # make the grid of each source
    grids = []
    for row, source in enumerate(sources.df[Col.GEOREF]):
        if row == main_source:
            grids.append(main_grid)
            continue
        grid = _get_source_grid(
            source,
            main_grid,
            pixel_size=pixel_sizes[row],
            main_pixel_size=pixel_sizes[main_source],
            keeps_its_pixels=ground_resolution is None,
        )
        grids.append(grid)
    return grids, footprints


def get_resolution_columns(
    sources: Sources,
    ground_resolution: float | Sequence[float] | None,
    scale_factor: float | None,
) -> pd.DataFrame:
    """Return the ``ground_resolution`` and ``scale_factor`` columns of the images cut from each of
    ``sources``, with a row per source. A value is missing if it wasn't asked for."""
    columns = {Col.GROUND_RESOLUTION: ground_resolution, Col.SCALE_FACTOR: scale_factor}
    return pd.DataFrame(columns, index=range(len(sources))).astype(float)


def get_window_on_grid(window: Georef, grid: Georef) -> Georef:
    """Return the ground of ``window``, a window of the main grid, as the closest whole pixels of
    ``grid``. Its edges are at most a pixel away from those of ``window``."""
    # find where the window is, in pixels of the grid
    window_to_grid = ~Affine(*grid["transform"]) * Affine(*window["transform"])
    left, top = window_to_grid * (0, 0)
    right, bottom = window_to_grid * (window["width"], window["height"])

    # remove the rounding errors, so that all the windows of a size get the same number of pixels
    width, height = round(right - left, 6), round(bottom - top, 6)
    left, top = round(left, 6), round(top, 6)

    return window_georef(
        grid,
        col_off=round(left),
        row_off=round(top),
        width=max(1, round(width)),
        height=max(1, round(height)),
    )


def _get_conditions_per_source(
    skip_conditions: dict | Sequence[dict | None] | None,
    n_sources: int,
) -> list[dict | None]:
    """Return the skip conditions of each of the ``n_sources`` sources: ``skip_conditions`` for
    every source if it is one dict or None, or its values if it is a list. The errors are those
    of ``grid_tiles``."""
    is_one_for_all = skip_conditions is None or isinstance(skip_conditions, dict)
    if is_one_for_all:
        per_source = [skip_conditions] * n_sources
    else:
        per_source = list(skip_conditions)

    if len(per_source) != n_sources:
        raise ValueError(
            f"Give one skip_conditions per source: got {len(per_source)} for {n_sources} sources"
        )
    for conditions in per_source:
        check_skip_conditions(conditions)
    return per_source


def _tiles_of_windows(
    tile_windows: list[Georef],
    sources: Sources,
    grids: list[Georef],
    footprints: gpd.GeoSeries,
    settings: pd.DataFrame,
) -> Tiles:
    """Return the tiles of the tile windows, window after window. A tile has a row per source
    covering its window, cut along the source's pixel grid in ``grids``. Each row has the window's
    number as its ``tile_id``, its source's file as its ``source_path``, and its source's id,
    modality, timestamp and bands. It also has the columns of ``settings``, which has a row per
    source."""
    # find the sources each tile window covers, window after window
    areas = [get_footprint(window) for window in tile_windows]
    window_rows, source_rows = get_overlaps(areas, footprints)

    # cut each window along the pixel grid of its source
    georefs = []
    for window_row, source_row in zip(window_rows, source_rows):
        georefs.append(get_window_on_grid(tile_windows[window_row], grids[source_row]))

    # build a tile row for each, with what it takes from its source
    per_tile = sources.df.iloc[source_rows]
    settings_per_tile = settings.iloc[source_rows]
    return Tiles.build(
        georef=georefs,
        source_path=per_tile[Col.PATH].to_list(),
        modality=per_tile[Col.MODALITY].to_list(),
        timestamp=per_tile[Col.TIMESTAMP].to_list(),
        columns={
            Col.BANDS: per_tile[Col.BANDS].to_list(),
            Col.SOURCE_ID: per_tile[Col.SOURCE_ID].to_list(),
            Col.TILE_ID: window_rows,
            **{column: settings_per_tile[column].to_list() for column in settings_per_tile},
        },
    )


def grid_tiles(
    sources: Sources,
    *,
    tile_size: int,
    tile_overlap: float = 0.0,
    main_source: int = 0,
    ground_resolution: float | Sequence[float] | None = None,
    scale_factor: float | None = None,
    cover_all_sources: bool = False,
    skip_conditions: dict | Sequence[dict | None] | None = None,
) -> Tiles:
    """Cut the sources of one place into tiles and return them. Every source (each date or
    modality of the place) is cut along the same lines on the ground. A tile has one row per
    source it overlaps, and these rows share its ``tile_id``. The rows are only windows into the
    source files: no pixel is read here. If there are no sources, the table returned is empty.

    The tile windows start at the main source's top-left corner and go row after row; the last
    row and column can reach past its edges. On another source, a row shows the same ground, in
    whole pixels of that source: its edges can be up to a pixel away from the window's. With the
    same pixel size for every source, it is exactly the same ground.

    - ``sources``: the rasters to tile.
    - ``tile_size``: the width and height of a tile on the main source, in pixels.
    - ``tile_overlap``: how much of a tile the next one also covers, from 0 to under 1 (0.5 is
      half of it).
    - ``main_source``: which source the tile windows are laid over, as its row number in
      ``sources``.
    - ``ground_resolution``: the pixel size wanted for the tiles, in metres. Give one value for
      every source, or a list with one value per source. If None, each source keeps its own
      pixel size.
    - ``scale_factor``: only for a single source, in place of ``ground_resolution``. The source's
      width and height are multiplied by it, so 0.5 gives pixels twice as large.
    - ``cover_all_sources``: if True, tile windows are added wherever another source reaches
      past the main one, so that every source is tiled entirely. By default, the parts of the
      other sources that are outside the main source get no tiles.
    - ``skip_conditions``: when to skip a tile once its pixels are read, for example if it is
      mostly empty (see ``should_skip``). Give one dict for every source, or a list with one per
      source (None for a source whose tiles are never skipped). They are only stored on the
      tiles here: ``write_tiles`` and the models apply them.

    Each row keeps the ``ground_resolution`` or ``scale_factor`` it was cut at, if one was given.

    Warns if a single ``ground_resolution`` makes some sources coarser and others finer.

    Raises a ValueError if:

    - ``tile_size`` is under 1;
    - ``tile_overlap`` is negative, or so large that the next tile wouldn't start at least one
      pixel further;
    - ``main_source`` isn't a row of ``sources``;
    - ``scale_factor`` is given for several sources, or together with ``ground_resolution``;
    - ``ground_resolution`` or ``skip_conditions`` is a list that doesn't have one value per
      source;
    - ``skip_conditions`` has a condition that ``should_skip`` doesn't know."""
    # check the sizes
    step = get_tile_step(tile_size, tile_overlap)
    if tile_size < 1 or tile_overlap < 0 or step < 1:
        raise ValueError(
            f"Tile windows need a tile_size of at least 1 and a tile_overlap from 0 to under 1, "
            f"moving them by at least a pixel: got {tile_size} and {tile_overlap}"
        )

    # check the skip conditions, and get those of each source
    conditions_per_source = _get_conditions_per_source(skip_conditions, len(sources))

    if len(sources) == 0:
        return Tiles.build(georef=[])

    # the pixel grid of each source, and its footprint
    grids, source_footprints = get_pixel_grids(
        sources, main_source, ground_resolution, scale_factor
    )

    # the tile windows: over the main source only, or over every source if asked. With overlapping
    # tiles, a window added above or left of the main source can still reach it
    area = source_footprints.union_all() if cover_all_sources else source_footprints[main_source]
    tile_windows = _tile_windows(grids[main_source], area, tile_size, step)

    # put together what the tiles of each source keep: their resolution and skip conditions
    settings = get_resolution_columns(sources, ground_resolution, scale_factor)
    settings[Col.SKIP_CONDITIONS] = conditions_per_source

    # a row per tile window and source covering it
    return _tiles_of_windows(tile_windows, sources, grids, source_footprints, settings)
