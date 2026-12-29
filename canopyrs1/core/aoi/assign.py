"""Assigning tiles to the AOIs they are in, and masking the pixels outside."""

import geopandas as gpd
import numpy as np
from shapely.geometry.base import BaseGeometry

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, crs_to_pixel
from canopyrs1.core.geometry.masks import polygon_to_mask
from canopyrs1.core.geometry.shapes import get_overlaps, keep_polygon_parts
from canopyrs1.core.tables.imagery import Imagery
from canopyrs1.core.types import CRSLike


def assign_to_aois(tiles: Imagery, aois: gpd.GeoDataFrame) -> Imagery:
    """Return a copy of each tile per AOI it overlaps (see ``load_aois``), as a table of the same
    type: its ``aoi`` is the AOI's name, and its geometry the part of the tile inside it. Each
    copy is a new tile, with a new id, which the rows of one tile in the same AOI share. Tiles
    outside every AOI, or only touching one, are left out. Raises a ValueError if ``aois`` isn't
    in the CRS of ``tiles``."""
    if aois.crs != tiles.df.crs:
        raise ValueError(f"The AOIs are in {aois.crs}, the tiles in {tiles.df.crs}")

    # the tiles each AOI overlaps, in the AOIs' order, then the tiles'
    aoi_ids, rows = get_overlaps(aois.geometry, tiles.df.geometry)

    # the part of each of these tiles inside its AOI
    parts = tiles.df.geometry.iloc[rows].intersection(aois.geometry.iloc[aoi_ids], align=False)
    parts = parts.map(keep_polygon_parts).to_numpy()  # without lines where their edges meet

    # a new id for each tile's copy in each AOI, numbered in the copies' order
    old_ids = tiles.df[tiles.id_column].to_numpy()[rows]
    numbers = {}
    new_ids = [numbers.setdefault(copy, len(numbers)) for copy in zip(aoi_ids, old_ids)]

    # a copy of each tile per AOI, cut to the AOI
    names = aois["aoi"].to_numpy()[aoi_ids]
    columns = {Col.AOI: names, Col.GEOMETRY: parts, tiles.id_column: new_ids}
    return tiles.select(rows, columns=columns)


def get_usable_mask(geometry: BaseGeometry, crs: CRSLike | None, georef: Georef) -> np.ndarray:
    """Return the mask of an image's usable pixels: 1 where a pixel's centre is inside
    ``geometry`` (its row's geometry, in the table's ``crs``), 0 elsewhere. ``georef`` is the
    image's."""
    if crs is not None:
        geometry = gpd.GeoSeries([geometry], crs=crs).to_crs(georef["crs"]).iloc[0]
    return polygon_to_mask(crs_to_pixel(geometry, georef), georef["height"], georef["width"])
