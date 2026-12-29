"""Reading and writing COCO files, the format detection and segmentation models train and are
evaluated on."""

import json
import warnings
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.coco_segmentation import decode_segmentation, encode_segmentation
from canopyrs1.core.geometry.shapes import infer_geom_kind
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.types import PathLike


def encode_annotation(
    polygon: BaseGeometry,
    *,
    annotation_id: int,
    image_id: int,
    category_id: int | None,
    height: int,
    width: int,
    rle: bool = False,
    score: float | None = None,
    other_attributes: dict | None = None,
) -> dict:
    """Return the COCO annotation of ``polygon``, a box or a mask in the pixel coordinates of its
    ``height`` x ``width`` image: its segmentation (see ``encode_segmentation``; RLE if ``rle``),
    and its ``bbox`` ([x, y, width, height]) and ``area``, both from the polygon itself.
    ``score`` and ``other_attributes`` are only added when given. Raises a ValueError if
    ``polygon`` is empty, or isn't a Polygon or a MultiPolygon."""
    # check the polygon
    if not isinstance(polygon, (Polygon, MultiPolygon)) or polygon.is_empty:
        empty = "an empty " if polygon.is_empty else "a "
        raise ValueError(f"A COCO annotation needs a polygon, not {empty}{polygon.geom_type}")

    # fill the fields every annotation has
    minx, miny, maxx, maxy = polygon.bounds
    annotation = {
        "id": int(annotation_id),
        "image_id": int(image_id),
        "category_id": None if category_id is None else int(category_id),
        "segmentation": encode_segmentation(polygon, rle=rle, height=height, width=width),
        "area": float(polygon.area),
        "bbox": [float(minx), float(miny), float(maxx - minx), float(maxy - miny)],
        "iscrowd": 0,
    }

    # add the optional ones
    if score is not None:
        annotation["score"] = float(score)
    if other_attributes:
        annotation["other_attributes"] = other_attributes
    return annotation


def _get_ids_of_names(categories: list[dict]) -> dict[str, int]:
    """Return the id each category name stands for, from a COCO ``categories`` list: each
    category's ``name`` and ``other_names`` give its ``id``. Raises a ValueError if the list isn't
    valid (see ``write_coco``)."""
    name_to_id = {}
    for category in categories:
        missing = {"id", "name", "supercategory"} - set(category)
        if missing:
            raise ValueError(f"The category {category} has no {', '.join(sorted(missing))}")

        other_names = category.get("other_names") or []
        for name in [category["name"], *other_names]:
            if name in name_to_id:
                raise ValueError(f"The category name {name!r} is given twice")
            name_to_id[name] = category["id"]

    ids = {category["id"] for category in categories}
    if len(ids) < len(categories):
        raise ValueError("Two categories have the same id")
    return name_to_id


def _make_categories(names: list) -> list[dict]:
    """Return a COCO categories list with one category per different name in ``names``, numbered
    from 1 in the order of the names. Missing names are ignored."""
    different_names = {name for name in names if not pd.isna(name)}
    categories = []
    for number, name in enumerate(sorted(different_names, key=str), start=1):
        categories.append({"id": number, "name": name, "supercategory": ""})
    return categories


def _coco_categories(
    names: list | None,
    categories: list[dict] | None,
    n_objects: int,
) -> tuple[list[dict], list[int]]:
    """Return the COCO categories, and each object's category id, from ``names`` (each object's
    category name, or None if the objects have none) and ``categories`` (a COCO categories list,
    or None). See ``write_coco`` for the rules."""
    # without names, put every object in the only category
    if names is None:
        if categories is None:
            categories = [{"id": 1, "name": "NoCategory", "supercategory": ""}]
        if len(categories) > 1:
            raise ValueError(
                f"Give a category column, to say which of the {len(categories)} categories each "
                f"object is in"
            )
        return categories, [categories[0]["id"]] * n_objects

    # find the id of each object's name
    if categories is None:
        categories = _make_categories(names)
    name_to_id = _get_ids_of_names(categories)
    category_ids = [name_to_id.get(name, -1) for name in names]

    # warn about the names without a category
    unknown = set()
    for name in names:
        if name not in name_to_id:
            unknown.add("(missing)" if pd.isna(name) else str(name))
    if unknown:
        warnings.warn(
            f"The categories {sorted(unknown)} aren't known: their objects get the category_id -1",
            UserWarning,
            stacklevel=3,
        )
    return categories, category_ids


def _plain(value: object) -> object:
    """Return ``value``, with a missing value (NaN, None) as None, so it is written as null."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return value


def write_coco(
    objects: Objects,
    tiles: Tiles,
    path: PathLike,
    *,
    description: str = "",
    categories: list[dict] | None = None,
    category_column: str | None = None,
    score_column: str | None = None,
    attribute_columns: Sequence[str] = (),
    rle: bool = False,
) -> Path:
    """Write ``objects`` (boxes and masks) and the ``tiles`` they are on to a COCO file at
    ``path``, creating its folder if needed, and return ``path``.

    - Images: every tile, in the table's order, with ids from 1. Each must have its own file, whose
      name the COCO file holds: write the tiles to disk first.
    - Annotations: one per object, in its order, with ids from 1 (see ``encode_annotation``; RLE
      segmentations if ``rle``). ``score_column`` gives each one's score, and
      ``attribute_columns`` its ``other_attributes``.
    - Categories: with a COCO ``categories`` list, each object's name in ``category_column`` is
      matched to a category's ``name`` or one of its ``other_names``. Without a list, there is a
      category per name in ``category_column``, numbered from 1 in the order of the names. A
      missing name, or one matching no category, gives the category_id -1, with a warning.
      Without a column, a list of one category is used for every object, and without a list
      either, a single "NoCategory".

    Raises a ValueError if an object isn't on ``tiles``, if a tile has no file of its own or has
    several rows (a COCO file has one image per tile), or if ``categories`` isn't valid (a category
    without an id, name or supercategory, a name or an id given twice, or several categories
    without a column).
    """
    # check the tiles
    imagery = tiles.df
    if imagery[Col.PATH].isna().any():
        raise ValueError(
            "Every image of a COCO file needs a file of its own: write the tiles to disk first"
        )
    if imagery[Col.TILE_ID].duplicated().any():
        raise ValueError(
            "A COCO file has one image per tile: keep the tiles' rows on one source first"
        )

    # describe the images
    image_of_tile = {}
    for number, (_, tile) in enumerate(imagery.iterrows(), start=1):
        image_of_tile[tile[Col.TILE_ID]] = {
            "id": number,
            "file_name": Path(tile[Col.PATH]).name,
            "width": tile[Col.GEOREF]["width"],
            "height": tile[Col.GEOREF]["height"],
        }

    # find each object's category
    names = objects.df[category_column].to_list() if category_column else None
    coco_categories, category_ids = _coco_categories(names, categories, len(objects))

    # describe each object, in its tile's pixels
    polygons = objects.get_geometry_in_tile_coords(tiles, pixels=True).to_list()
    tile_ids = objects.df[Col.TILE_ID].to_list()
    scores = objects.df[score_column].to_list() if score_column else [None] * len(objects)
    attributes = {column: objects.df[column].to_list() for column in attribute_columns}
    annotations = []
    for i, polygon in enumerate(polygons):
        image = image_of_tile[tile_ids[i]]
        annotation = encode_annotation(
            polygon,
            annotation_id=i + 1,
            image_id=image["id"],
            category_id=category_ids[i],
            height=image["height"],
            width=image["width"],
            rle=rle,
            score=_plain(scores[i]),
            other_attributes={column: _plain(values[i]) for column, values in attributes.items()},
        )
        annotations.append(annotation)

    # write the file
    coco = {
        "info": {
            "description": description,
            "version": "1.0",
            "year": str(date.today().year),
            "date_created": str(date.today()),
        },
        "licenses": [],
        "images": list(image_of_tile.values()),
        "annotations": annotations,
        "categories": coco_categories,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(coco, ensure_ascii=False, indent=2, default=lambda item: item.tolist())
    path.write_text(text, encoding="utf-8")
    return path


def _warn_about_boxes_and_areas(
    path: Path,
    polygons: list[BaseGeometry],
    annotations: list[dict],
) -> None:
    """Warn if the ``bbox`` and ``area`` the COCO file at ``path`` gives its ``annotations``
    aren't those of their ``polygons``, saying by how much."""
    # get the file's values, and those of the polygons
    file_areas = np.array([a.get("area", np.nan) for a in annotations], dtype=float)
    file_boxes = np.array([a.get("bbox", [np.nan] * 4) for a in annotations], dtype=float)
    minx, miny, maxx, maxy = shapely.bounds(polygons).T
    boxes = np.column_stack([minx, miny, maxx - minx, maxy - miny])

    # measure how far apart they are
    area_gaps = np.abs(shapely.area(polygons) - file_areas) / np.maximum(file_areas, 1e-9)
    box_gaps = np.abs(boxes - file_boxes).max(axis=1)
    different = (area_gaps > 1e-6) | (box_gaps > 1e-6)
    if different.any():
        warnings.warn(
            f"In {path.name}, the bbox and area of {different.sum()} of {len(annotations)} "
            f"annotations aren't those of their segmentation: the areas differ by "
            f"{np.nanmedian(area_gaps[different]):.1%} (median), and the boxes by up to "
            f"{np.nanmax(box_gaps[different]):.1f} pixels. They are recomputed from the "
            f"segmentations.",
            UserWarning,
            stacklevel=3,
        )


def _get_polygon(annotation: dict) -> BaseGeometry:
    """Return the polygon of a COCO ``annotation``: its segmentation, or its ``bbox`` ([x, y,
    width, height]) if it has none."""
    if annotation.get("segmentation"):
        return decode_segmentation(annotation["segmentation"])
    x, y, width, height = annotation["bbox"]
    return box(x, y, x + width, y + height)


def _get_columns(annotations: list[dict], categories: list[dict]) -> dict[str, list]:
    """Return the columns ``annotations`` give to their objects, as {name: one value per
    annotation}: their category's id and name, their score if any has one, and each of their
    ``other_attributes``. A value an annotation doesn't have is None."""
    category_names = {category["id"]: category["name"] for category in categories}
    category_ids = [annotation.get("category_id") for annotation in annotations]
    columns = {
        Col.CATEGORY_ID: category_ids,
        Col.CATEGORY_NAME: [category_names.get(category_id) for category_id in category_ids],
    }
    if any("score" in annotation for annotation in annotations):
        columns[Col.SCORE] = [annotation.get("score") for annotation in annotations]

    # add a column per attribute, in the order of their names
    attributes = [annotation.get("other_attributes") or {} for annotation in annotations]
    attribute_names = set().union(*attributes)
    for name in sorted(attribute_names):
        columns[name] = [values.get(name) for values in attributes]
    return columns


def read_coco(path: PathLike, images_dir: PathLike | None = None) -> tuple[Tiles, Objects]:
    """Return the images and annotations of the COCO file at ``path``, as a Tiles table and an
    Objects table.

    - Tiles: one per image, in the file's order, read from its file in ``images_dir`` (the COCO
      file's folder by default; see ``Imagery.from_paths``).
    - Objects: one per annotation, in the file's order: its segmentation, or its ``bbox`` if it has
      none, moved to the images' CRS if they have one. Their kind is found from their geometry in
      pixels (see ``infer_geom_kind``). Each has its ``category_id``, its category's name
      (``category_name``), its ``score`` if the file gives one, and each of its
      ``other_attributes``, as columns.

    The file's ``bbox`` and ``area`` aren't kept, as ``write_coco`` computes them from the
    segmentation; if they aren't those of the segmentations, a warning says by how much.
    """
    # read the file
    path = Path(path)
    coco = json.loads(path.read_text(encoding="utf-8"))
    images_dir = Path(images_dir) if images_dir is not None else path.parent
    annotations = coco["annotations"]

    # make the tiles, numbered in the order of the images
    tiles = Tiles.from_paths([images_dir / image["file_name"] for image in coco["images"]])
    tile_of_image = {}
    for tile_id, image in zip(tiles.df[Col.TILE_ID], coco["images"]):
        tile_of_image[image["id"]] = tile_id

    # read the polygons, and compare them with the boxes and areas the file gives
    polygons = [_get_polygon(annotation) for annotation in annotations]
    segmented_polygons = []
    segmented_annotations = []
    for polygon, annotation in zip(polygons, annotations):
        if annotation.get("segmentation"):
            segmented_polygons.append(polygon)
            segmented_annotations.append(annotation)
    if segmented_annotations:
        _warn_about_boxes_and_areas(path, segmented_polygons, segmented_annotations)

    # make the objects
    objects = Objects.build_from_pixels(
        tiles,
        geometry=polygons,
        geom_kind=infer_geom_kind(polygons),
        tile_id=[tile_of_image[annotation["image_id"]] for annotation in annotations],
        columns=_get_columns(annotations, coco.get("categories", [])),
    )
    return tiles, objects
