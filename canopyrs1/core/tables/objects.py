"""The objects table: boxes, masks and points, each found in an image."""

from collections.abc import Iterator, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from canopyrs1.core.constants import ALL_DATES, Col, GeomKind
from canopyrs1.core.geometry.georef import (
    Georef,
    crs_to_pixel,
    get_footprints,
    get_pixel_footprint,
    pixel_to_crs,
)
from canopyrs1.core.geometry.shapes import infer_geom_kind
from canopyrs1.core.tables.imagery import Imagery, Tiles
from canopyrs1.core.tables.table import Table
from canopyrs1.core.types import CRSLike, Geometries, PathLike

# The columns of the table returned by Objects.match_tile_rows.
OBJECT_ROW = "object_row"
TILE_ROW = "tile_row"


class Objects(Table):
    """Holds a set of boxes, masks or points, one per row, with their geometry and kind (see
    GeomKind).

    An object says which tile it is on with its ``tile_id``, and, once a crop is cut around it (see
    ``object_crops``), which one with its ``crop_id``. The functions that need these tiles or crops
    are given their table.

    When its tile was seen on several dates, an object also says which one it is from with its
    ``timestamp``, or that it is valid on all of them, with ``ALL_DATES``. A date is never guessed
    (see ``check_dates``).

    On tiles with a CRS, an object's geometry is always in a CRS. On tiles without one, such as
    plain images, it is in its tile's pixels.

    A step that makes objects from others (see ``select``) copies their columns, so a late step
    finds a score made several steps before in its own table. ``object_id`` is copied too: it says
    which thing an object is, from one step to the next.
    """

    id_column = Col.OBJECT_ID
    view_columns = (Col.TIMESTAMP, Col.MODALITY)

    def __init__(self, df: gpd.GeoDataFrame):
        """Wrap ``df``, which must have the ``geom_kind`` and ``tile_id`` columns (``build`` writes
        them). Raises a ValueError if a kind isn't one of GeomKind's."""
        super().__init__(df)
        unknown = set(df[Col.GEOM_KIND].dropna()) - GeomKind.ALL
        if unknown:
            raise ValueError(
                f"Unknown geom_kind {sorted(unknown)}, expected {sorted(GeomKind.ALL)}"
            )

    @classmethod
    def build(
        cls,
        *,
        geometry: Geometries,
        geom_kind: str | Sequence[str],
        crs: CRSLike | None = None,
        tile_id: int | Sequence[int] | None = None,
        columns: dict[str, object] | None = None,
    ) -> "Objects":
        """Return objects built from their ``geometry`` (in ``crs``, or in pixel coordinates if
        None), their ``geom_kind`` and the ``tile_id`` of their tile, if they are on one.
        ``columns`` holds any other column, by its Col name: ``{Col.DETECTOR_SCORE: scores}``.
        Every argument except ``geometry`` and ``crs`` can be one value for every object, or one
        per object."""
        data = {
            Col.GEOMETRY: list(geometry),
            Col.GEOM_KIND: geom_kind,
            Col.TILE_ID: tile_id,
            **(columns or {}),
        }
        return cls(gpd.GeoDataFrame(data, geometry=Col.GEOMETRY, crs=crs))

    @classmethod
    def build_from_pixels(
        cls,
        tiles: Tiles,
        *,
        geometry: Geometries,
        geom_kind: str | Sequence[str],
        tile_id: int | Sequence[int],
        columns: dict[str, object] | None = None,
    ) -> "Objects":
        """Return objects built as ``build`` does, from a ``geometry`` in the pixels of their
        tiles, as a model or a COCO file gives it. It is moved to the CRS of ``tiles``, if they
        have one. Raises a ValueError if a ``tile_id`` isn't in ``tiles``, or if a tile has rows
        with different pixel grids."""
        objects = cls.build(
            geometry=geometry,
            geom_kind=geom_kind,
            tile_id=tile_id,
            columns=columns,
        )
        moved = objects.df.geometry.to_numpy().copy()
        for georef, rows in objects._by_tile(tiles, one_pixel_grid=True):
            if tiles.has_crs:
                part = gpd.GeoSeries(pixel_to_crs(moved[rows], georef), crs=georef["crs"])
                moved[rows] = part.to_crs(tiles.df.crs).to_numpy()
        return cls(objects.df.set_geometry(gpd.GeoSeries(moved, crs=tiles.df.crs)))

    @classmethod
    def from_file(
        cls,
        path_or_gdf: PathLike | gpd.GeoDataFrame,
        *,
        tiles: Tiles | None = None,
    ) -> "Objects":
        """Return an objects table with one object per row of a vector file (a GeoPackage, a
        GeoJSON, or anything else geopandas reads) or of a GeoDataFrame, keeping all its columns.
        Each object's kind is the file's ``geom_kind`` if it has that column, or else is found from
        its geometry (see ``infer_geom_kind``).

        With ``tiles``, each object is on one of them: the one of the file's ``tile_id`` column, or,
        if it has none, the only tile of ``tiles``. Raises a ValueError if a kind is to be found and
        a geometry isn't a point or a polygon, if a ``tile_id`` isn't in ``tiles``, or if ``tiles``
        has several tiles and the file doesn't say which one each object is on."""
        # read the file, without changing a GeoDataFrame given
        if isinstance(path_or_gdf, gpd.GeoDataFrame):
            gdf = path_or_gdf.copy()
        else:
            gdf = gpd.read_file(path_or_gdf)
        if gdf.geometry.name != Col.GEOMETRY:
            gdf = gdf.rename_geometry(Col.GEOMETRY)

        # find the objects' kind, if the file doesn't say
        if Col.GEOM_KIND not in gdf.columns:
            image_crs = tiles.df.crs if tiles is not None else None
            gdf[Col.GEOM_KIND] = infer_geom_kind(gdf.geometry, crs=gdf.crs, image_crs=image_crs)

        # put every object on the only tile, if the file doesn't say which one it is on
        if Col.TILE_ID not in gdf.columns:
            tile_ids = [] if tiles is None else tiles.df[Col.TILE_ID].unique()
            if len(tile_ids) > 1:
                raise ValueError(
                    f"The objects need a {Col.TILE_ID} column to say which of the "
                    f"{len(tile_ids)} tiles each one is on"
                )
            gdf[Col.TILE_ID] = tile_ids[0] if len(tile_ids) else None
        objects = cls(gdf)
        if tiles is not None:
            objects.check_ids(tiles)
        return objects

    @classmethod
    def from_imagery(cls, imagery: Imagery) -> "Objects":
        """Return an objects table with one box per image of ``imagery`` (tiles or crops), covering
        the whole image, in the table's CRS, or in pixels if it has none. Each box has its tile's
        ``tile_id``. A folder of crops becomes the objects the classifier reads them for, one per
        crop, with its ``crop_id`` and no tile."""
        georefs = imagery.df[Col.GEOREF]
        if imagery.has_crs:
            geometry = get_footprints(georefs, imagery.df.crs)
        else:
            geometry = [get_pixel_footprint(georef) for georef in georefs]
        return cls.build(
            geometry=geometry,
            geom_kind=GeomKind.BOX,
            crs=imagery.df.crs,
            columns={imagery.id_column: imagery.df[imagery.id_column].to_list()},
        )

    def select(
        self,
        rows: Sequence[int],
        columns: dict[str, object] | None = None,
    ) -> "Objects":
        """Return a table holding the objects at the row positions ``rows`` of this one, in the
        order asked. They are the same objects: each keeps its id and its other columns.
        ``columns`` sets other columns, by Col name, as in ``build``:
        ``{Col.AGGREGATOR_SCORE: scores}``. Raises a ValueError if a position is outside this
        table."""
        return Objects(self._select_rows(rows, columns))

    def match_tile_rows(self, tiles: Tiles) -> pd.DataFrame:
        """Find the rows of ``tiles`` each object is seen on: those of its tile that have its
        ``timestamp``, or all of them if it has ``ALL_DATES``. If ``tiles`` have one date or none,
        an object doesn't need a ``timestamp``: it is on all the rows of its tile. A number and its
        text, 0 and "0", are the same date.

        Returns a table with one line per match, in the order of the objects: the row position of
        the object (``OBJECT_ROW``) and that of the tile (``TILE_ROW``).

        Raises a ValueError if an object's tile isn't in ``tiles``, if its date isn't one of its
        tile's, or if its date is missing while ``tiles`` have several."""
        self.check_ids(tiles)

        # names of the two date columns, only used in this function
        object_date = "object_date"
        tile_date = "tile_date"

        # list the objects and the tiles' rows, each with its tile and date
        object_rows = pd.DataFrame(
            {
                OBJECT_ROW: range(len(self)),
                Col.TILE_ID: self.df[Col.TILE_ID],
                object_date: self.df.get(Col.TIMESTAMP),
            }
        )
        tile_rows = pd.DataFrame(
            {
                TILE_ROW: range(len(tiles)),
                Col.TILE_ID: tiles.df[Col.TILE_ID],
                tile_date: tiles.df[Col.TIMESTAMP],
            }
        )

        # refuse a missing date if it could be any of several
        have_several_dates = tile_rows[tile_date].nunique() > 1
        if have_several_dates and object_rows[object_date].isna().any():
            raise ValueError(
                f"The tiles have several dates: each object needs its {Col.TIMESTAMP}, or "
                f"ALL_DATES if it is valid on all of them"
            )

        # match each object with the rows of its tile, and keep those of its date
        matches = object_rows.merge(tile_rows, on=Col.TILE_ID)
        has_no_date = matches[object_date].isna()
        is_on_all_dates = matches[object_date] == ALL_DATES
        has_same_date = matches[object_date] == matches[tile_date]
        # a GeoPackage gives numbers back as text if they were saved along with ALL_DATES
        has_same_text = matches[object_date].astype(str) == matches[tile_date].astype(str)
        matches = matches[has_no_date | is_on_all_dates | has_same_date | has_same_text]
        if matches[OBJECT_ROW].nunique() < len(self):
            raise ValueError("Some objects have a timestamp that none of their tile's rows has")
        return matches[[OBJECT_ROW, TILE_ROW]].reset_index(drop=True)

    def check_dates(self, tiles: Tiles) -> None:
        """Raise a ValueError if an object's date is missing while ``tiles`` have several, or isn't
        one of its tile's (see ``match_tile_rows``)."""
        self.match_tile_rows(tiles)

    def get_geometry_in_tile_coords(self, tiles: Tiles, pixels: bool = False) -> gpd.GeoSeries:
        """Return each object's geometry in the CRS of its tile in ``tiles``, or in its tile's
        pixels if ``pixels`` is True. Raises a ValueError if an object's tile isn't in ``tiles``, if
        only one of the objects and ``tiles`` has a CRS, or if pixels are used and a tile has rows
        with different pixel grids."""
        if len(self) and self.has_crs != tiles.has_crs:
            raise ValueError(
                "Objects on tiles with a CRS need their geometry in a CRS, and objects on tiles "
                "without one need it in pixels (see Objects.build_from_pixels)"
            )
        geometry = self.df.geometry.to_numpy().copy()
        for georef, rows in self._by_tile(tiles, one_pixel_grid=pixels or not self.has_crs):
            part = geometry[rows]
            if self.has_crs:
                part = gpd.GeoSeries(part, crs=self.df.crs).to_crs(georef["crs"]).to_numpy()
                if pixels:
                    # without the rounding errors of the CRS: 1024, not 1023.99999998
                    part = crs_to_pixel(part, georef)
                    part = shapely.transform(part, lambda xy: xy.round(6) + 0.0)  # no -0.0
            elif not pixels:
                part = pixel_to_crs(part, georef)
            geometry[rows] = part
        return gpd.GeoSeries(geometry, index=self.df.index)

    def _by_tile(self, tiles: Tiles, one_pixel_grid: bool) -> Iterator[tuple[Georef, np.ndarray]]:
        """Yield the georef of each tile the objects are on, with the row positions of its objects.
        If ``one_pixel_grid``, raise a ValueError when a tile's rows don't share theirs; if not,
        they may only share their CRS."""
        self.check_ids(tiles)
        tile_rows = tiles.df.groupby(Col.TILE_ID).indices
        for tile_id, rows in self.df.groupby(Col.TILE_ID).indices.items():
            georefs = tiles.df[Col.GEOREF].iloc[tile_rows[tile_id]].to_list()
            pixel_grids = set()
            for georef in georefs:
                pixel_grids.add((*georef["transform"], georef["width"], georef["height"]))
            if one_pixel_grid and len(pixel_grids) > 1:
                raise ValueError(
                    f"The rows of tile {tile_id} have different pixel grids, so its pixels could "
                    f"be those of any of them: keep one of its rows (see Tiles.select)"
                )
            yield georefs[0], rows
