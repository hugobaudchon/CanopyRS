"""Assigning tiles to the AOIs they are in, and masking the pixels outside."""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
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

    # find the tiles each AOI overlaps, in the AOIs' order, then the tiles'
    aoi_rows, tile_rows = get_overlaps(aois.geometry, tiles.df.geometry)
    overlapped_tiles = tiles.df.iloc[tile_rows].reset_index(drop=True)
    overlapping_aois = aois.iloc[aoi_rows].reset_index(drop=True)

    # cut each tile to its AOI, without the lines left where their edges meet
    parts = overlapped_tiles.geometry.intersection(overlapping_aois.geometry, align=False)
    parts = parts.map(keep_polygon_parts)

    # give a new id to each tile in each AOI: its rows on several sources share it
    copies = pd.DataFrame(
        {
            Col.AOI: overlapping_aois[Col.AOI],
            tiles.id_column: overlapped_tiles[tiles.id_column],
        }
    )
    new_ids = copies.groupby([Col.AOI, tiles.id_column], sort=False).ngroup()

    columns = {
        Col.AOI: copies[Col.AOI].to_numpy(),
        Col.GEOMETRY: parts.to_numpy(),
        tiles.id_column: new_ids.to_numpy(),
    }
    return tiles.select(tile_rows, columns=columns)


def get_usable_mask(
    geometry: BaseGeometry,
    crs: CRSLike | None,
    georef: Georef,
) -> np.ndarray | None:
    """Return the mask of an image's usable pixels: 1 where a pixel's centre is inside
    ``geometry`` (its row's geometry, in the table's ``crs``), 0 elsewhere. Return None, which is
    faster, if they are clearly all inside. ``georef`` is the image's."""
    if crs is not None:
        geometry = gpd.GeoSeries([geometry], crs=crs).to_crs(georef["crs"]).iloc[0]
    geometry = crs_to_pixel(geometry, georef)
    height, width = georef["height"], georef["width"]

    # don't draw the mask if all the pixel centres are clearly inside. The first is at (0.5, 0.5)
    around_all_centres = box(0.4, 0.4, width - 0.4, height - 0.4)
    if geometry.covers(around_all_centres):
        return None
    return polygon_to_mask(geometry, height, width)
