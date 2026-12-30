"""The aggregation: from the objects found on overlapping tiles, where most trees are found several
times, to one object per tree."""

import numpy as np
import shapely

from canopyrs1.core.aggregation.edges import drop_edge_objects
from canopyrs1.core.aggregation.nms import nms_ioa_disambiguate, nms_iou
from canopyrs1.core.aggregation.scores import GEOMETRIC_MEAN, combine_scores
from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.shapes import repair_polygon
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects

IOU = "iou"
IOA_DISAMBIGUATE = "ioa-disambiguate"
NMS_ALGORITHMS = (IOU, IOA_DISAMBIGUATE)


def _repair_geometries(objects: Objects) -> Objects:
    """Return ``objects`` with their invalid polygons repaired (see ``repair_polygon``)."""
    geometries = objects.df.geometry.to_numpy().copy()
    for row in np.flatnonzero(~shapely.is_valid(geometries)):
        geometries[row] = repair_polygon(geometries[row])
    return objects.select(range(len(objects)), columns={Col.GEOMETRY: geometries})


def aggregate(
    objects: Objects,
    tiles: Tiles,
    *,
    score_weights: dict[str, float],
    score_method: str = GEOMETRIC_MEAN,
    score_threshold: float = 0.2,
    edge_margin: float = 0.05,
    nms_algorithm: str = IOU,
    nms_threshold: float = 0.5,
    min_part_ratio: float = 0.5,
) -> Objects:
    """Return the best objects: when a tree is found several times, on overlapping tiles, only its
    best object is kept. Objects near the edge of their tile, or with a low score, are left out
    first. Objects of different dates are never compared.

    The objects left keep their order, ids and columns. Their combined score is in their
    ``aggregator_score`` column, and invalid polygons are repaired.

    - ``objects``: boxes or masks in a CRS, each with the ``tile_id`` of its tile in ``tiles``, and
      its ``timestamp`` if they have several dates (see ``Objects.check_dates``).
    - ``score_weights``, ``score_method``: how each object's scores are combined into one (see
      ``combine_scores``).
    - ``score_threshold``: objects with a combined score below it are left out.
    - ``edge_margin``: the width of the band left out along a tile's edges, as a share of the tile's
      size (see ``drop_edge_objects``).
    - ``nms_algorithm``: "iou" only removes objects (see ``nms_iou``). "ioa-disambiguate" also cuts
      them so that none overlap (see ``nms_ioa_disambiguate``).
    - ``nms_threshold``: how much of an overlap with a better object is too much.
    - ``min_part_ratio``: only for "ioa-disambiguate", when a cut splits an object.

    Raises a ValueError if ``nms_algorithm`` is unknown, and in the cases of the functions above."""
    if nms_algorithm not in NMS_ALGORITHMS:
        raise ValueError(f"Unknown algorithm {nms_algorithm!r}, expected one of {NMS_ALGORITHMS}")
    objects.check_dates(tiles)

    # repair the polygons and combine the scores
    objects = _repair_geometries(objects)
    scores = combine_scores(objects, score_weights, score_method)
    objects = objects.select(
        range(len(objects)),
        columns={Col.AGGREGATOR_SCORE: scores.to_numpy()},
    )

    # leave out the objects near an edge, and those with a low score
    objects = drop_edge_objects(objects, tiles, edge_margin)
    has_good_score = objects.df[Col.AGGREGATOR_SCORE] >= score_threshold
    objects = objects.select(np.flatnonzero(has_good_score))

    # keep the best object where several overlap
    if nms_algorithm == IOU:
        return nms_iou(objects, nms_threshold)
    return nms_ioa_disambiguate(objects, nms_threshold, min_part_ratio)
