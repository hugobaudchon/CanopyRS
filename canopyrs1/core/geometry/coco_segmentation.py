"""Converting a polygon to and from a COCO segmentation, in pixel coordinates.

COCO stores a segmentation in one of two formats:
- polygons: a list with one flat list [x1, y1, x2, y2, ...] per part. It can't hold holes.
- RLE: the mask's pixels, run-length encoded, with the mask's size: {"size": [height, width],
  "counts": ...}. It keeps holes.
"""

import numpy as np
from pycocotools import mask as coco_mask
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry

from canopyrs1.core.geometry.masks import mask_to_polygon, polygon_to_mask, rasterize_in_bounds
from canopyrs1.core.geometry.shapes import repair_polygon


def _rle_counts(polygon: BaseGeometry, height: int, width: int) -> list[int]:
    """Return the run lengths of ``polygon_to_mask(polygon, height, width)``, read column after
    column, from the columns the polygon covers only: every column left and right of them is
    empty, so they only add to the first and last runs of zeros."""
    # make the mask of the columns the polygon covers
    pixels, row, col = rasterize_in_bounds(polygon, height, width)
    strip = np.zeros((height, pixels.shape[1]), dtype=np.uint8)
    strip[row : row + pixels.shape[0]] = pixels

    # measure its runs: groups of equal pixels, column after column
    flat = strip.ravel(order="F")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    run_edges = np.concatenate([[0], changes, [flat.size]])
    counts = np.diff(run_edges).tolist()

    # RLE counts start with a run of zeros: add an empty one if the first pixel is a 1
    if flat.size > 0 and flat[0] == 1:
        counts = [0, *counts]

    # add the empty columns on the left to the first run, which is of zeros
    counts[0] += height * col

    # add those on the right to the last run if it is of zeros, or else as a new run
    pixels_on_the_right = height * (width - col - pixels.shape[1])
    ends_with_zeros = len(counts) % 2 == 1
    if ends_with_zeros:
        counts[-1] += pixels_on_the_right
    elif pixels_on_the_right > 0:
        counts.append(pixels_on_the_right)
    return counts


def encode_segmentation(
    polygon: BaseGeometry,
    *,
    rle: bool = False,
    height: int | None = None,
    width: int | None = None,
    fast: bool = True,
) -> list[list[float]] | dict:
    """Return ``polygon`` (a Polygon or MultiPolygon, in pixel coordinates) as a COCO segmentation.

    - ``rle=False``: in the polygons format, one list per part. Holes are lost. An empty polygon
      gives an empty list.
    - ``rle=True``: in the RLE format, for a mask of ``height`` x ``width`` pixels, holding the
      pixels whose centre is inside the polygon (see ``polygon_to_mask``). Holes are kept. With
      ``fast``, only the columns the polygon covers are rasterized, which gives the same RLE much
      faster; otherwise the whole mask is.
    """
    if rle:
        if fast:
            uncompressed = {"size": [height, width], "counts": _rle_counts(polygon, height, width)}
            encoded = coco_mask.frPyObjects(uncompressed, height, width)
        else:
            mask = polygon_to_mask(polygon, height, width)
            encoded = coco_mask.encode(np.asfortranarray(mask))  # the memory order it needs
        return {"size": [int(height), int(width)], "counts": encoded["counts"].decode("ascii")}

    segmentation = []
    parts = polygon.geoms if isinstance(polygon, MultiPolygon) else [polygon]
    for part in parts:
        if not part.is_empty:
            points = np.asarray(part.exterior.coords)
            points = points[:-1]  # the last point repeats the first, and COCO leaves it out
            segmentation.append(points.ravel().tolist())
    return segmentation


def _to_pycocotools_rle(segmentation: dict) -> dict:
    """Return an RLE segmentation in the form pycocotools reads: "counts" compressed, as bytes.
    COCO files store it as a string, or, for some crowd annotations, as a list of run lengths."""
    counts = segmentation["counts"]
    if isinstance(counts, list):
        return coco_mask.frPyObjects(segmentation, *segmentation["size"])
    if isinstance(counts, str):
        return {**segmentation, "counts": counts.encode("ascii")}
    return segmentation


def _points_to_polygon(segmentation: list[list[float]]) -> Polygon | MultiPolygon:
    """Return the polygon of a segmentation in the polygons format, repaired if it isn't valid.
    Parts with fewer than 3 points are left out. Returns an empty Polygon if no part is left."""
    parts = []
    for coords in segmentation:
        has_3_points = len(coords) >= 6  # each point is an x and a y
        if has_3_points:
            parts.append(Polygon(np.reshape(coords, (-1, 2))))

    if not parts:
        return Polygon()
    polygon = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return repair_polygon(polygon)


def decode_segmentation(
    segmentation: list[list[float]] | dict,
    to: str = "polygon",
    *,
    height: int | None = None,
    width: int | None = None,
) -> Polygon | MultiPolygon | np.ndarray:
    """Return a COCO segmentation, in either format, as:

    - ``to="polygon"``: a Polygon or MultiPolygon in pixel coordinates. From RLE, it follows the
      pixel edges exactly, holes included (see ``mask_to_polygon``).
    - ``to="box"``: the smallest north-up rectangle around it, as a Polygon.
    - ``to="mask"``: a uint8 mask. A segmentation in the polygons format needs ``height`` and
      ``width``; an RLE segmentation holds its own size.

    An empty segmentation gives an empty Polygon, or a mask of zeros.
    """
    # check the output
    if to not in ("polygon", "box", "mask"):
        raise ValueError(f"to must be 'polygon', 'box' or 'mask', not {to!r}")

    # from the polygons format
    if not isinstance(segmentation, dict):
        polygon = _points_to_polygon(segmentation)
        if to == "mask":
            return polygon_to_mask(polygon, height, width)
        if to == "box" and not polygon.is_empty:
            return box(*polygon.bounds)
        return polygon

    # from the RLE format
    rle = _to_pycocotools_rle(segmentation)
    if to == "box":
        # from the run lengths, without tracing the outline
        x, y, box_width, box_height = coco_mask.toBbox(rle)
        if box_width == 0:
            return Polygon()
        return box(x, y, x + box_width, y + box_height)
    mask = coco_mask.decode(rle)
    if to == "mask":
        return mask
    return mask_to_polygon(mask, fill_holes=False)
