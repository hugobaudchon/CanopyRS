"""Writing tiles to disk, one GeoTIFF file per tile row."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.enums import ColorInterp

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, crs_to_pixel, get_footprints
from canopyrs1.core.loading.loader import ImageLoader
from canopyrs1.core.naming import NameConvention
from canopyrs1.core.raster.conversion import to_uint8
from canopyrs1.core.raster.open import open_raster
from canopyrs1.core.raster.read import should_skip
from canopyrs1.core.raster.resampling import get_resampled_georef
from canopyrs1.core.raster.write import write_raster
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.types import PathLike


def _get_first_pixel(georef: Georef, raster: Georef) -> tuple[int, int]:
    """Return the column and row of ``raster`` where the tile described by ``georef`` starts.
    Raises a ValueError if their pixels don't have the same size."""
    # move the tile to the raster's pixels
    footprint = get_footprints([georef], georef["crs"])
    if georef["crs"] is not None:
        footprint = footprint.to_crs(raster["crs"])
    footprint = crs_to_pixel(footprint.iloc[0], raster)

    # Check the pixel sizes. On a second source they can be a few percent off, as a tile needs a
    # whole number of pixels.
    raster_pixels_per_tile_pixel = footprint.area / (georef["width"] * georef["height"])
    if not 0.9 < raster_pixels_per_tile_pixel < 1.1:
        raise ValueError(
            f"A tile's pixels don't have the size its {Col.GROUND_RESOLUTION} or "
            f"{Col.SCALE_FACTOR} says, or the size of its source's if it has neither"
        )

    col, row = footprint.exterior.coords[0]  # a footprint starts at its top-left corner
    return round(col), round(row)


def _get_resolution(tile: pd.Series) -> dict[str, float | None]:
    """Return the ``ground_resolution`` and the ``scale_factor`` that ``tile`` was cut at, as the
    arguments of the functions that take them. They are None if they weren't given."""
    resolution = {}
    for column in (Col.GROUND_RESOLUTION, Col.SCALE_FACTOR):
        value = tile.get(column)
        resolution[column] = None if pd.isna(value) else value
    return resolution


def _get_file_names(tiles: gpd.GeoDataFrame) -> list[str]:
    """Return the file name of each of ``tiles`` (see ``NameConvention.get_tile_name``). Raises a
    ValueError if two of them have the same."""
    rasters = {}  # the georef of each source file, at each resolution its tiles were cut at
    names = []
    for _, tile in tiles.iterrows():
        source_path = tile[Col.SOURCE_PATH]
        resolution = _get_resolution(tile)
        key = (source_path, *resolution.values())
        if key not in rasters:
            with open_raster(source_path) as src:
                rasters[key] = get_resampled_georef(src, **resolution)

        georef = tile[Col.GEOREF]
        col, row = _get_first_pixel(georef, rasters[key])
        name = NameConvention.get_tile_name(
            NameConvention.get_product_name(source_path),
            col=col,
            row=row,
            width=georef["width"],
            height=georef["height"],
            tile_id=tile[Col.TILE_ID],
            aoi=tile.get(Col.AOI),
            **resolution,
        )
        names.append(name)

    if len(set(names)) < len(names):
        raise ValueError(
            "Two tiles would be written to the same file: give their source files different names"
        )
    return names


def _is_skipped(tile: pd.Series, pixels: np.ndarray, colorinterp: list[ColorInterp]) -> bool:
    """Return whether the skip conditions of ``tile`` say to skip it. ``pixels`` has every band of
    its source, but only the tile's own bands and the alpha band are checked."""
    conditions = tile.get(Col.SKIP_CONDITIONS)
    if pd.isna(conditions):
        return False
    own_pixels = pixels[[band - 1 for band in tile[Col.BANDS]]]
    alpha = None
    if ColorInterp.alpha in colorinterp:
        alpha = pixels[colorinterp.index(ColorInterp.alpha)]
    return should_skip(own_pixels, conditions, alpha=alpha)


def _write_one(
    tile: pd.Series,
    pixels: np.ndarray,
    colorinterp: list[ColorInterp],
    as_uint8: bool,
) -> Georef | None:
    """Write the ``pixels`` of ``tile``, a row of a tiles table, to its ``path``, and return the
    georef of the file. If the tile is to be skipped, write nothing and return None.
    ``colorinterp`` says what each band is, such as red or alpha."""
    if _is_skipped(tile, pixels, colorinterp):
        return None

    # convert the pixels: the source's nodata value may not exist in uint8
    georef = tile[Col.GEOREF]
    if as_uint8 and pixels.dtype != np.uint8:
        pixels = to_uint8(pixels, nodata=georef["nodata"])
        georef = {**georef, "dtype": "uint8", "nodata": None}

    write_raster(tile[Col.PATH], pixels, georef, colorinterp=colorinterp)
    return georef


def _write_all(
    tiles: Tiles,
    images: ImageLoader,
    colorinterps: dict[str, list[ColorInterp]],
    as_uint8: bool,
    n_workers: int,
) -> dict[int, Georef | None]:
    """Write the ``images`` of ``tiles`` in parallel, as they are loaded, and return what
    ``_write_one`` returns for each row of ``tiles``. ``colorinterps`` says what the bands of each
    source file are."""
    georefs = {}
    tasks = deque()
    with ThreadPoolExecutor(max_workers=n_workers) as writing_threads:
        for row, pixels in images:
            tile = tiles.df.iloc[row]
            colorinterp = colorinterps[tile[Col.SOURCE_PATH]]
            task = writing_threads.submit(_write_one, tile, pixels, colorinterp, as_uint8)
            tasks.append((row, task))

            # wait for the oldest file if there are many, to limit the memory
            if len(tasks) > 2 * n_workers:
                oldest_row, oldest_task = tasks.popleft()
                georefs[oldest_row] = oldest_task.result()

        for row, task in tasks:
            georefs[row] = task.result()
    return georefs


def write_tiles(
    tiles: Tiles,
    folder: PathLike,
    *,
    as_uint8: bool = False,
    n_workers: int = 8,
) -> Tiles:
    """Write ``tiles`` to GeoTIFF files in ``folder``, creating it if needed, and return the tiles
    written, each with its file as its ``path``. They keep their ids and their other columns.

    There is one file per row, so a tile on several sources has several. A file holds every band
    of its source, and its pixels outside the tile's AOI are black. Its name has the resolution the
    tile was cut at (see ``NameConvention.get_tile_name``).

    A row is skipped if its ``skip_conditions`` say so (see ``grid_tiles``). It gets no file and is
    left out of the tiles returned, even if the tile's rows on other sources are kept. The tiles
    returned have no ``skip_conditions`` left, as they have been checked.

    - ``as_uint8``: convert the pixels to uint8 (see ``to_uint8``).
    - ``n_workers``: how many files are written at the same time. The sources are read by an
      ``ImageLoader``, which has its own threads.

    Raises a ValueError if a tile has no ``source_path``, if its pixels don't have the size its
    ``ground_resolution`` or ``scale_factor`` says, or if two rows would have the same file name."""
    if tiles.df[Col.SOURCE_PATH].isna().any():
        raise ValueError("Only tiles cut from a source can be written: some have no source_path")

    # choose each row's file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = _get_file_names(tiles.df)
    paths = [str(folder / name) for name in names]
    tiles = tiles.select(range(len(tiles)), columns={Col.PATH: paths})

    # find the bands of each source, and what each one is
    all_bands, colorinterps = {}, {}
    for source_path in tiles.df[Col.SOURCE_PATH].unique():
        with open_raster(source_path) as src:
            all_bands[source_path] = list(src.indexes)
            colorinterps[source_path] = list(src.colorinterp)

    # Read every band from the sources. The loader doesn't skip any tile: it would check all the
    # bands, and not only the tile's own.
    columns = {
        Col.PATH: None,
        Col.BANDS: [all_bands[source_path] for source_path in tiles.df[Col.SOURCE_PATH]],
        Col.SKIP_CONDITIONS: None,
    }
    images = ImageLoader(tiles.select(range(len(tiles)), columns=columns))
    georefs = _write_all(tiles, images, colorinterps, as_uint8, n_workers)

    # keep the rows that were written: they are checked, so they have no conditions left
    written_rows = [row for row in range(len(tiles)) if georefs[row] is not None]
    columns = {
        Col.GEOREF: [georefs[row] for row in written_rows],
        Col.SKIP_CONDITIONS: None,
    }
    return tiles.select(written_rows, columns=columns)
