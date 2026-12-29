"""Cutting one crop around each object, as a window: no pixel is read.

- The pixel grid is the pixels a crop is cut from: those of the file its pixels are read from, at
  the requested resolution.
- A crop is a square of the pixel grid, centred on its object.
"""

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, crs_to_pixel, get_pixel_footprint, window_georef
from canopyrs1.core.geometry.shapes import get_largest_part
from canopyrs1.core.raster.resampling import get_resampled_georef
from canopyrs1.core.tables.imagery import Crops
from canopyrs1.core.tables.objects import Objects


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


def object_crops(
    objects: Objects,
    *,
    tile_size: int | None,
    variable_size: bool = False,
    pixel_buffer: int = 5,
    min_tile_size: int | None = None,
    ground_resolution: float | None = None,
    scale_factor: float | None = None,
    min_intersection_ratio: float = 0.0,
) -> tuple[Crops, Objects]:
    """Cut one square crop around each object and return ``(crops, objects)``: the crops, and the
    same objects with their crop. The crops are only windows: no pixel is read here. If there are
    no objects, both tables are empty.

    Each crop is centred on its object (on its largest part, if it has several). It is cut from
    the raster its object's image was cut from (that image's ``source_path``), or from the
    image's own file if it has no such raster, so a crop can reach past the edges of a tile. It
    has its image's modality, timestamp, bands and ``source_id`` (if the image has one), and its
    object's ``instance_id``, or the object's number if the objects have no ``instance_id``.

    The returned objects are the same ones, with their geometry as it was, still on the image
    they were found on. Each has its crop in ``crop_id``, and points to the object it came from.

    - ``objects``: the objects to cut crops around. Each one needs its image.
    - ``tile_size``: the width and height of a crop, in pixels. With ``variable_size``, it is the
      largest size allowed, and None means no limit.
    - ``variable_size``: if True, each crop is just large enough to hold its object plus
      ``pixel_buffer``.
    - ``pixel_buffer``: with ``variable_size``, the pixels added on each side of the object.
    - ``min_tile_size``: with ``variable_size``, the smallest size allowed, in pixels.
    - ``ground_resolution``: the pixel size wanted for the crops, in metres. If None, the crops
      keep the pixel size of the file they are read from.
    - ``scale_factor``: in place of ``ground_resolution``. The file's width and height are
      multiplied by it, so 0.5 gives pixels twice as large.
    - ``min_intersection_ratio``: objects with less than this share of their area inside the file
      their crop is read from get no crop, and are left out of the objects returned. From 0 to 1;
      at 0, the default, no object is left out.

    Raises a ValueError if:

    - ``tile_size`` is missing or under 1 without ``variable_size``;
    - ``tile_size`` or ``min_tile_size`` is under 1, or ``pixel_buffer`` is negative, with
      ``variable_size``;
    - an object has no image, or its image has neither a file nor a source file;
    - an object has an empty geometry;
    - both ``ground_resolution`` and ``scale_factor`` are given."""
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

    # each object's geometry in its image's CRS, and the image it is on
    geometry = objects.get_geometry_in_image_coords().to_numpy()
    if shapely.is_empty(geometry).any():
        raise ValueError("Some objects have an empty geometry: no crop can be centred on them")
    imagery = objects.parent_imagery
    image_ids = objects.df[Col.PARENT_IMAGE_ID].to_numpy().astype(int)
    images = imagery.df.iloc[image_ids]

    # the file each object's crop is cut from: the raster its image was cut from, or else the
    # image's own file
    cut_from = imagery.df[Col.SOURCE_PATH].fillna(imagery.df[Col.PATH])
    paths = cut_from.iloc[image_ids].to_numpy()
    if pd.isna(paths).any():
        raise ValueError("Some objects are on images with neither a file nor a source file")

    # the objects of each file, and of each CRS if the images of one file don't share theirs
    image_crss = [georef["crs"] for georef in images[Col.GEOREF]]
    groups = {}
    for object_id, file_and_crs in enumerate(zip(paths, image_crss)):
        groups.setdefault(file_and_crs, []).append(object_id)

    georefs = [None] * len(objects)
    kept = np.ones(len(objects), dtype=bool)
    for (path, image_crs), object_ids in groups.items():
        # the pixel grid: the file's pixels at the requested resolution
        with rasterio.open(path) as src:
            pixel_grid = get_resampled_georef(
                src,
                ground_resolution=ground_resolution,
                scale_factor=scale_factor,
            )

        # the objects in pixels of the pixel grid
        shapes = geometry[object_ids]
        if image_crs is not None and image_crs != pixel_grid["crs"]:
            shapes = gpd.GeoSeries(shapes, crs=image_crs).to_crs(pixel_grid["crs"]).to_numpy()
        shapes = crs_to_pixel(shapes, pixel_grid)

        # the objects too far outside the file
        if min_intersection_ratio > 0:
            kept[object_ids] = _share_inside(shapes, pixel_grid) >= min_intersection_ratio - 1e-9

        # a square around each object
        squares = _crop_squares(shapes, tile_size, variable_size, pixel_buffer, min_tile_size)
        for object_id, (col_off, row_off, size) in zip(object_ids, squares):
            georefs[object_id] = window_georef(
                pixel_grid, col_off=col_off, row_off=row_off, width=size, height=size
            )

    # the crops, one per object kept, in the objects' order
    kept_ids = np.flatnonzero(kept)
    kept_images = images.iloc[kept_ids]
    if objects.has_column(Col.INSTANCE_ID):
        instance_ids = objects.df[Col.INSTANCE_ID].to_numpy()[kept_ids]
    else:
        instance_ids = kept_ids
    columns = {Col.BANDS: kept_images[Col.BANDS].to_list(), Col.INSTANCE_ID: instance_ids}
    if Col.SOURCE_ID in kept_images.columns:  # images read from a folder have no source
        columns[Col.SOURCE_ID] = kept_images[Col.SOURCE_ID].to_list()
    crops = Crops.build(
        georef=[georefs[object_id] for object_id in kept_ids],
        source_path=paths[kept_ids],
        modality=kept_images[Col.MODALITY].to_list(),
        timestamp=kept_images[Col.TIMESTAMP].to_list(),
        columns=columns,
    )

    # the same objects, each with its crop
    cropped_objects = objects.select(kept_ids, crop_id=np.arange(len(kept_ids)), crops=crops)
    return crops, cropped_objects
