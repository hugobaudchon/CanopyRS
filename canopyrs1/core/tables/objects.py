"""The objects table: boxes, masks and points, each found in an image."""

from collections.abc import Sequence

import geopandas as gpd

from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.geometry.georef import crs_to_pixel, get_pixel_footprint, pixel_to_crs
from canopyrs1.core.geometry.shapes import infer_geom_kind
from canopyrs1.core.tables.contracts import Schema
from canopyrs1.core.tables.imagery import Crops, Imagery, Tiles
from canopyrs1.core.tables.table import Table
from canopyrs1.core.types import CRSLike, Geometries, PathLike


class Objects(Table):
    """Holds a set of boxes, masks or points, one per row, with their geometry and kind (see
    GeomKind).

    Each object points to the tile it is on, in ``tiles``, through ``tile_id``. Once crops are
    cut around the objects (see ``object_crops``), each object also points to its crop in
    ``crops``, through ``crop_id``. The objects stay on their tile.

    A step that makes objects from others (see ``select``) copies their columns, so a late step
    finds a score made several steps before in its own table. ``instance_id`` is copied the same
    way: it says which thing an object is, from one step to the next.
    """

    id_column = Col.OBJECT_ID

    def __init__(
        self,
        df: gpd.GeoDataFrame,
        tiles: Tiles | None = None,
        crops: Crops | None = None,
    ):
        """Wrap ``df``, which must have the ``geom_kind`` and ``tile_id`` columns
        (``build`` writes them), and the ``crop_id`` column if ``crops`` is given. Raises a
        ValueError if a kind isn't one of GeomKind's, if ``tiles`` isn't a Tiles table, or if a
        tile id or a crop id isn't in its table."""
        if tiles is not None and not isinstance(tiles, Tiles):
            raise ValueError(f"Objects are on tiles: got a {type(tiles).__name__} table")
        df[Col.OBJECT_ID] = range(len(df))  # an object's id is its row number
        super().__init__(df)
        self.tiles = tiles
        self.crops = crops
        self._check_parent_ids(Col.TILE_ID, tiles)
        self._check_parent_ids(Col.CROP_ID, crops)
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
        tiles: Tiles | None = None,
        crop_id: int | Sequence[int] | None = None,
        crops: Crops | None = None,
        columns: dict[str, object] | None = None,
    ) -> "Objects":
        """Return objects built from their ``geometry`` (in ``crs``, or in pixel coordinates if
        None) and ``geom_kind``, with their tiles (``tile_id`` and ``tiles``), and, if crops
        were cut around them, their ``crop_id`` and ``crops`` table. ``columns`` holds any other
        column, by its Col name: ``{Col.DETECTOR_SCORE: scores}``. ``geom_kind``, the ids and each
        column can be one value for every object, or one per object. Raises a ValueError if only
        one of ``crop_id`` and ``crops`` is given."""
        if (crop_id is None) != (crops is None):
            raise ValueError("Give both crop_id and crops, or neither")
        data = {
            Col.GEOMETRY: list(geometry),
            Col.GEOM_KIND: geom_kind,
            Col.TILE_ID: tile_id,
            **(columns or {}),
        }
        if crops is not None:
            data[Col.CROP_ID] = crop_id
        df = gpd.GeoDataFrame(data, geometry=Col.GEOMETRY, crs=crs)
        return cls(df, tiles=tiles, crops=crops)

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

        With ``tiles``, the objects are linked to the tiles they are on, through the file's
        ``tile_id`` column, or, if it has none, to the only tile of ``tiles``. Raises a ValueError
        if a kind is to be found and a geometry isn't a point or a polygon, or if ``tiles`` has
        several tiles and the file doesn't say which one each object is on."""
        # read the file, without changing a GeoDataFrame given
        if isinstance(path_or_gdf, gpd.GeoDataFrame):
            gdf = path_or_gdf.copy()
        else:
            gdf = gpd.read_file(path_or_gdf)
        gdf = gdf.rename_geometry(Col.GEOMETRY) if gdf.geometry.name != Col.GEOMETRY else gdf

        # find the objects' kind, if the file doesn't say
        if Col.GEOM_KIND not in gdf.columns:
            image_crs = tiles.df.crs if tiles is not None else None
            gdf[Col.GEOM_KIND] = infer_geom_kind(gdf.geometry, crs=gdf.crs, image_crs=image_crs)

        # link the objects to the tiles
        if Col.TILE_ID not in gdf.columns:
            tile_ids = [] if tiles is None else tiles.df[tiles.id_column].unique()
            if len(tile_ids) > 1:
                raise ValueError(
                    f"The objects need a {Col.TILE_ID} column to say which of the "
                    f"{len(tile_ids)} tiles each one is on"
                )
            # every object is on the only tile
            gdf[Col.TILE_ID] = tile_ids[0] if len(tile_ids) else None
        return cls(gdf, tiles=tiles)

    @classmethod
    def from_imagery(cls, imagery: Imagery) -> "Objects":
        """Return an objects table with one box per image of ``imagery`` (tiles or crops), covering
        the whole image, in its pixel coordinates. Each box has its tile's ``tile_id``. A folder of
        crops becomes the objects the classifier reads them for, one per crop, with its
        ``crop_id`` and no tile."""
        image_ids = imagery.df[imagery.id_column].to_list()
        is_crops = isinstance(imagery, Crops)
        return cls.build(
            geometry=[get_pixel_footprint(georef) for georef in imagery.df[Col.GEOREF]],
            geom_kind=GeomKind.BOX,
            tile_id=None if is_crops else image_ids,
            tiles=None if is_crops else imagery,
            crop_id=image_ids if is_crops else None,
            crops=imagery if is_crops else None,
        )

    def select(
        self,
        object_ids: Sequence[int],
        columns: dict[str, object] | None = None,
        tile_id: int | Sequence[int] | None = None,
        tiles: Tiles | None = None,
        crop_id: int | Sequence[int] | None = None,
        crops: Crops | None = None,
    ) -> "Objects":
        """Return a table holding the objects ``object_ids`` of this one, with all their columns.
        ``columns`` sets other columns, by Col name, as in ``build``:
        ``{Col.AGGREGATOR_SCORE: scores}``.

        They stay on their tiles, unless ``tile_id`` puts them on others: their geometry must
        then be in a CRS, or in the new tiles' pixels. ``tiles`` is the table their tiles are
        found in, if it isn't this one's (a part of it, for example). They keep their crops,
        unless ``crop_id`` and ``crops`` give them new ones. Raises a ValueError if only one of
        ``crop_id`` and ``crops`` is given."""
        if (crop_id is None) != (crops is None):
            raise ValueError("Give both crop_id and crops, or neither")
        rows = self._select_rows(object_ids, columns)

        # the objects' tiles: the same ones, or others
        if tile_id is not None:
            rows[Col.TILE_ID] = tile_id
        if tiles is None:
            tiles = self.tiles

        # the objects' crops: the same ones, or new ones
        if crops is None:
            crops = self.crops
        else:
            rows[Col.CROP_ID] = crop_id
        return Objects(rows, tiles=tiles, crops=crops)

    def schema(self) -> Schema:
        """Return what these objects offer, as a Schema (see ``Table.schema``), with the type of
        the imagery they were found in."""
        schema = super().schema()
        if self.tiles is not None:
            schema.on = type(self.tiles)
        return schema

    def get_geometry_in_tile_coords(self, pixels: bool = False) -> gpd.GeoSeries:
        """Return each object's geometry in its tile's CRS, or in its tile's pixels if ``pixels``
        is True (those of the tile's first row, if it has several). Raises a ValueError if an
        object has no tile."""
        # check every object has a tile
        if self.tiles is None or self.df[Col.TILE_ID].isna().any():
            raise ValueError("Every object needs its tile: tiles and a tile_id")

        # convert the objects of each tile with its georef
        georefs = self.tiles.df.drop_duplicates(Col.TILE_ID).set_index(Col.TILE_ID)[Col.GEOREF]
        geometry = self.df.geometry.to_numpy().copy()
        for tile_id, rows in self.df.groupby(Col.TILE_ID).indices.items():
            georef = georefs.loc[tile_id]
            part = geometry[rows]
            if self.has_crs:
                part = gpd.GeoSeries(part, crs=self.df.crs).to_crs(georef["crs"]).to_numpy()
                geometry[rows] = crs_to_pixel(part, georef) if pixels else part
            else:
                geometry[rows] = part if pixels else pixel_to_crs(part, georef)
        return gpd.GeoSeries(geometry, index=self.df.index)
