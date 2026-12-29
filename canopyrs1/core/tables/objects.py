"""The objects table: boxes, masks and points, each found in an image."""

from collections.abc import Sequence

import geopandas as gpd

from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.geometry.georef import crs_to_pixel, get_pixel_footprint, pixel_to_crs
from canopyrs1.core.geometry.shapes import infer_geom_kind
from canopyrs1.core.tables.contracts import Schema
from canopyrs1.core.tables.imagery import Crops, Imagery
from canopyrs1.core.tables.table import Table
from canopyrs1.core.types import CRSLike, Geometries, PathLike


class Objects(Table):
    """Holds a set of boxes, masks or points, one per row, with their geometry and kind (see
    GeomKind).

    Each object points to the image it was found on, in ``parent_imagery``, through
    ``parent_image_id``. Once crops are cut around the objects (see ``object_crops``), each object
    also points to its crop in ``crops``, through ``crop_id``. The objects stay on the image they
    were found on.

    A step that makes objects from others (see ``select``) copies their columns, so a late step
    finds a score made several steps before in its own table. ``instance_id`` is copied the same
    way: it says which thing an object is, from one step to the next.
    """

    id_column = Col.OBJECT_ID

    def __init__(
        self,
        df: gpd.GeoDataFrame,
        parent_imagery: Imagery | None = None,
        crops: Crops | None = None,
    ):
        """Wrap ``df``, which must have the ``geom_kind`` and ``parent_image_id`` columns
        (``build`` writes them), and the ``crop_id`` column if ``crops`` is given. Raises a
        ValueError if a kind isn't one of GeomKind's, or if an image id or a crop id is outside
        its table."""
        df[Col.OBJECT_ID] = range(len(df))  # an object's id is its row number
        super().__init__(df)
        self.parent_imagery = parent_imagery
        self.crops = crops
        self._check_parent_ids(Col.PARENT_IMAGE_ID, parent_imagery)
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
        parent_image_id: int | Sequence[int] | None = None,
        parent_imagery: Imagery | None = None,
        crop_id: int | Sequence[int] | None = None,
        crops: Crops | None = None,
        columns: dict[str, object] | None = None,
    ) -> "Objects":
        """Return objects built from their ``geometry`` (in ``crs``, or in pixel coordinates if
        None) and ``geom_kind``, with their images (``parent_image_id`` and ``parent_imagery``),
        and, if crops were cut around them, their ``crop_id`` and ``crops`` table. ``columns``
        holds any other column, by its Col name: ``{Col.DETECTOR_SCORE: scores}``. ``geom_kind``,
        the ids and each column can be one value for every object, or one per object. Raises a
        ValueError if only one of ``crop_id`` and ``crops`` is given."""
        if (crop_id is None) != (crops is None):
            raise ValueError("Give both crop_id and crops, or neither")
        data = {
            Col.GEOMETRY: list(geometry),
            Col.GEOM_KIND: geom_kind,
            Col.PARENT_IMAGE_ID: parent_image_id,
            **(columns or {}),
        }
        if crops is not None:
            data[Col.CROP_ID] = crop_id
        df = gpd.GeoDataFrame(data, geometry=Col.GEOMETRY, crs=crs)
        return cls(df, parent_imagery=parent_imagery, crops=crops)

    @classmethod
    def from_file(
        cls,
        path_or_gdf: PathLike | gpd.GeoDataFrame,
        *,
        parent_imagery: Imagery | None = None,
    ) -> "Objects":
        """Return an objects table with one object per row of a vector file (a GeoPackage, a
        GeoJSON, or anything else geopandas reads) or of a GeoDataFrame, keeping all its columns.
        Each object's kind is the file's ``geom_kind`` if it has that column, or else is found from
        its geometry (see ``infer_geom_kind``).

        With ``parent_imagery``, the objects are linked to the images they are on, through the
        file's ``parent_image_id`` column, or, if it has none, to the only image of
        ``parent_imagery``. Raises a ValueError if a kind is to be found and a geometry isn't a
        point or a polygon, or if ``parent_imagery`` has several images and the file doesn't say
        which one each object is on."""
        # read the file, without changing a GeoDataFrame given
        if isinstance(path_or_gdf, gpd.GeoDataFrame):
            gdf = path_or_gdf.copy()
        else:
            gdf = gpd.read_file(path_or_gdf)
        gdf = gdf.rename_geometry(Col.GEOMETRY) if gdf.geometry.name != Col.GEOMETRY else gdf

        # find the objects' kind, if the file doesn't say
        if Col.GEOM_KIND not in gdf.columns:
            image_crs = parent_imagery.df.crs if parent_imagery is not None else None
            gdf[Col.GEOM_KIND] = infer_geom_kind(gdf.geometry, crs=gdf.crs, image_crs=image_crs)

        # link the objects to the images
        if Col.PARENT_IMAGE_ID not in gdf.columns:
            if parent_imagery is None:
                gdf[Col.PARENT_IMAGE_ID] = None
            elif len(parent_imagery) == 1:
                gdf[Col.PARENT_IMAGE_ID] = 0  # every object is on the only image
            else:
                raise ValueError(
                    f"The objects need a {Col.PARENT_IMAGE_ID} column to say which of the "
                    f"{len(parent_imagery)} images each one is on"
                )
        return cls(gdf, parent_imagery=parent_imagery)

    @classmethod
    def from_imagery(cls, imagery: Imagery) -> "Objects":
        """Return an objects table with one box per image of ``imagery``, covering the whole image,
        in its pixel coordinates. A folder of crops becomes the objects the classifier reads them
        for, one per crop: each crop is then also its object's crop (``crop_id``)."""
        image_ids = list(range(len(imagery)))  # each image's row position
        is_crops = isinstance(imagery, Crops)
        return cls.build(
            geometry=[get_pixel_footprint(georef) for georef in imagery.df[Col.GEOREF]],
            geom_kind=GeomKind.BOX,
            parent_image_id=image_ids,
            parent_imagery=imagery,
            crop_id=image_ids if is_crops else None,
            crops=imagery if is_crops else None,
        )

    def select(
        self,
        object_ids: Sequence[int],
        columns: dict[str, object] | None = None,
        parent_image_id: int | Sequence[int] | None = None,
        parent_imagery: Imagery | None = None,
        crop_id: int | Sequence[int] | None = None,
        crops: Crops | None = None,
    ) -> "Objects":
        """Return a table holding the objects ``object_ids`` of this one, with all their columns.
        ``columns`` sets other columns, by Col name, as in ``build``:
        ``{Col.AGGREGATOR_SCORE: scores}``.

        They stay on their images, unless ``parent_image_id`` and ``parent_imagery`` put them on
        others, as in ``build``: their geometry must then be in a CRS, or in the new images'
        pixels. They keep their crops, unless ``crop_id`` and ``crops`` give them new ones.
        Raises a ValueError if only one of ``parent_image_id`` and ``parent_imagery``, or only one
        of ``crop_id`` and ``crops``, is given."""
        if (parent_image_id is None) != (parent_imagery is None):
            raise ValueError("Give both parent_image_id and parent_imagery, or neither")
        if (crop_id is None) != (crops is None):
            raise ValueError("Give both crop_id and crops, or neither")
        rows = self._select_rows(object_ids, columns)

        # the objects' images: the same ones, or new ones (new tiles, for example)
        if parent_imagery is None:
            parent_imagery = self.parent_imagery
        else:
            rows[Col.PARENT_IMAGE_ID] = parent_image_id

        # the objects' crops: the same ones, or new ones
        if crops is None:
            crops = self.crops
        else:
            rows[Col.CROP_ID] = crop_id
        return Objects(rows, parent_imagery=parent_imagery, crops=crops)

    def schema(self) -> Schema:
        """Return what these objects offer, as a Schema (see ``Table.schema``), with the type of
        the imagery they were found in."""
        schema = super().schema()
        if self.parent_imagery is not None:
            schema.on = type(self.parent_imagery)
        return schema

    def get_geometry_in_image_coords(self, pixels: bool = False) -> gpd.GeoSeries:
        """Return each object's geometry in its image's CRS, or in its image's pixels if
        ``pixels`` is True. Raises a ValueError if an object has no image."""
        # check every object has an image
        if self.parent_imagery is None or self.df[Col.PARENT_IMAGE_ID].isna().any():
            raise ValueError("Every object needs its image: parent_imagery and a parent_image_id")

        # convert the objects of each image with its georef
        geometry = self.df.geometry.to_numpy().copy()
        for image_id, rows in self.df.groupby(Col.PARENT_IMAGE_ID).indices.items():
            georef = self.parent_imagery.df[Col.GEOREF].iloc[image_id]
            part = geometry[rows]
            if self.has_crs:
                part = gpd.GeoSeries(part, crs=self.df.crs).to_crs(georef["crs"]).to_numpy()
                geometry[rows] = crs_to_pixel(part, georef) if pixels else part
            else:
                geometry[rows] = part if pixels else pixel_to_crs(part, georef)
        return gpd.GeoSeries(geometry, index=self.df.index)
