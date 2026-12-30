"""The imagery tables: images, each with its georef and the file its pixels are read from."""

import os
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import pandas as pd

from canopyrs1.core.constants import RGB_BANDS, Col, Modality
from canopyrs1.core.geometry.georef import Georef, get_footprints, read_georef
from canopyrs1.core.raster.open import open_raster
from canopyrs1.core.tables.table import Table
from canopyrs1.core.types import PathLike

_IMAGE_SUFFIXES = {".tif", ".tiff"}


class Imagery(Table):
    """Holds a set of images, one per row, each described by its georef. A row's geometry is
    where its usable pixels are: its footprint, cut to its AOI if it has one (the pixels outside
    are blacked out when read). It is in the CRS of the table's first image (in pixel coordinates
    for images without a CRS).

    The georef is what places an image: its pixels are read, and coordinates converted, with it,
    in the image's own CRS; the whole image is always ``get_footprint(georef)``. The geometry is
    only there to find images by area across the table (``df.sindex``), which is why it is in one
    CRS for the whole table.

    An image says where its pixels are: ``path`` is its own file, if it has one, and
    ``source_path`` is the raster it was cut from, if any. A tile cut from a raster is a window
    of it, with only a ``source_path``; saved to disk, it has both. An image read from a folder
    has only a ``path``. An image's pixels are read from its ``path``, or else from its
    ``source_path``, at its georef (see ``get_disk_paths``).

    Sources, Tiles and Crops share this class: they differ by their role, which the pipeline
    steps use to say what they need, and by their id column (``source_id``, ``tile_id``,
    ``crop_id``).
    """

    @classmethod
    def build(
        cls,
        *,
        georef: Sequence[Georef],
        path: str | Sequence[str | None] | None = None,
        source_path: str | Sequence[str | None] | None = None,
        bands: Sequence[int] = RGB_BANDS,
        modality: str | Sequence[str] = Modality.RGB,
        timestamp: int | Sequence[int] | None = None,
        columns: dict[str, object] | None = None,
    ) -> "Imagery":
        """Return images built from their ``georef`` (one per image), their ``path`` (their own
        file, None for windows), their ``source_path`` (the raster they were cut from, None if
        there is none), the ``bands`` to read (the same for every image), their ``modality`` and
        ``timestamp``. ``columns`` holds any other column, by its Col name:
        ``{Col.SKIP_CONDITIONS: conditions}``. Every argument except ``georef`` and ``bands`` can
        be one value for every image, or one per image."""
        georef = list(georef)
        crs = georef[0]["crs"] if georef else None  # the table's CRS: its first image's
        df = gpd.GeoDataFrame(
            {
                Col.GEOMETRY: get_footprints(georef, crs),
                Col.GEOREF: georef,
                Col.PATH: path,
                Col.SOURCE_PATH: source_path,
                Col.BANDS: [list(bands)] * len(georef),
                Col.MODALITY: modality,
                Col.TIMESTAMP: timestamp,
                **(columns or {}),
            },
            geometry=Col.GEOMETRY,
            crs=crs,
        )
        return cls(df)

    @classmethod
    def from_paths(
        cls,
        paths: PathLike | Sequence[PathLike],
        *,
        bands: Sequence[int] = RGB_BANDS,
        modality: str | Sequence[str] = Modality.RGB,
        timestamp: int | Sequence[int] | None = None,
    ) -> "Imagery":
        """Return a table of this type (Sources, Tiles or Crops) with one image per raster file in
        ``paths``: one path or a list, of local files or URLs. Each image's georef is read from its
        file's header, so no pixel is read. ``bands``, ``modality`` and ``timestamp`` are as in
        ``build``."""
        # one path or several
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        paths = [os.fspath(path) for path in paths]

        # read each georef from its file's header
        georefs = []
        for path in paths:
            with open_raster(path) as src:
                georefs.append(read_georef(src))
        return cls.build(
            georef=georefs,
            path=paths,
            bands=bands,
            modality=modality,
            timestamp=timestamp,
        )

    @classmethod
    def from_image_dir(
        cls,
        path: PathLike,
        *,
        bands: Sequence[int] = RGB_BANDS,
        modality: str | Sequence[str] = Modality.RGB,
        timestamp: int | Sequence[int] | None = None,
    ) -> "Imagery":
        """Return a table of this type (Sources, Tiles or Crops) with one image per GeoTIFF file
        (.tif or .tiff) in the folder ``path``, sorted by file name, as ``from_paths`` does.
        Subfolders aren't searched. Raises a ValueError if the folder has no GeoTIFF file."""
        # find the images
        paths = sorted(
            file
            for file in Path(path).iterdir()
            if file.is_file() and file.suffix.lower() in _IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"No .tif or .tiff images in {path}")

        # read the images' headers
        return cls.from_paths(
            paths,
            bands=bands,
            modality=modality,
            timestamp=timestamp,
        )

    @classmethod
    def concat(cls, tables: Sequence["Imagery"]) -> "Imagery":
        """Return one table with the images of all ``tables``, one after the other. They get new
        ids, numbered from 0: rows sharing an id in a table still share one, and those of two tables
        never do. The table is in the CRS of the first image. Raises a ValueError if there are no
        tables, or if only some of them have a CRS."""
        if len(tables) == 0:
            raise ValueError("Give at least one table")

        # an empty table may have no CRS, and has nothing to add
        tables = [table for table in tables if len(table)] or list(tables[:1])
        if len({table.has_crs for table in tables}) > 1:
            raise ValueError("Images with and without a CRS can't be in the same table")

        crs = tables[0].df.crs
        parts = []
        n_ids = 0
        for table in tables:
            part = table.df.to_crs(crs) if table.has_crs else table.df.copy()
            new_ids = part.groupby(cls.id_column, sort=False).ngroup()
            part[cls.id_column] = n_ids + new_ids
            n_ids += new_ids.nunique()
            parts.append(part)
        return cls(pd.concat(parts, ignore_index=True))

    def select(
        self,
        rows: Sequence[int],
        columns: dict[str, object] | None = None,
    ) -> "Imagery":
        """Return a table of the same type holding the images at the row positions ``rows`` of
        this one, in the order asked. They are the same images: each keeps its id, its file, its
        source file and its other columns. ``columns`` sets other columns, by Col name, as in
        ``build``: ``{Col.AOI: names}``. Raises a ValueError if a position is outside this
        table."""
        return type(self)(self._select_rows(rows, columns))

    def get_disk_paths(self) -> pd.Series:
        """Return, for each image, the path of the file its pixels are read from: its own file if
        it has one, otherwise the raster it was cut from (its ``source_path``). The value is
        missing if the image has neither."""
        return self.df[Col.PATH].fillna(self.df[Col.SOURCE_PATH])


class Sources(Imagery):
    """Whole input rasters of one place, such as orthomosaics: several dates or modalities of it,
    each with its own timestamp or modality. They are to be tiled together (see ``grid_tiles``).

    Each source has a ``source_id``, which the tiles and crops cut from it carry too.
    """

    id_column = Col.SOURCE_ID

    def __init__(self, df: gpd.GeoDataFrame):
        """Wrap ``df`` (see ``Imagery``). Raises a ValueError if two sources have the same
        timestamp and modality, or if a source doesn't overlap the first: other places are tiled
        separately."""
        super().__init__(df)

        # each source a different date or modality
        pairs = list(zip(df[Col.TIMESTAMP], df[Col.MODALITY]))
        if len(set(pairs)) < len(pairs):
            raise ValueError(
                "Sources are one place: two of them have the same timestamp and modality. Tile "
                "other places separately"
            )

        # all of the same place
        if len(df) and not df.geometry.intersects(df.geometry.iloc[0]).all():
            raise ValueError(
                "Sources are one place: one of them doesn't overlap the first. Tile other places "
                "separately"
            )


class Tiles(Imagery):
    """The images the models read: grid tiles of a source (windows, or files on disk), or images
    read from a folder. A tile is a window on the ground: it has one row per source it is seen on
    (a date, a modality), and these rows share its ``tile_id``.

    A row with ``skip_conditions`` hasn't been checked yet: the step that reads its pixels drops
    it if it is to be skipped (see ``should_skip``)."""

    id_column = Col.TILE_ID
    view_columns = (Col.SOURCE_ID, Col.TIMESTAMP, Col.MODALITY)


class Crops(Imagery):
    """The images cut around objects, one crop per object: what the classifier reads. Like a tile,
    a crop has one row per source it is seen on, and these rows share its ``crop_id``."""

    id_column = Col.CROP_ID
    view_columns = (Col.SOURCE_ID, Col.TIMESTAMP, Col.MODALITY)
