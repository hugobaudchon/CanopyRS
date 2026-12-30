"""Non-maximum suppression (NMS): where objects overlap too much, only the one with the best score
is kept. ``nms_iou`` leaves smaller overlaps as they are, and ``nms_ioa_disambiguate`` cuts them out
of the worse object.

- The best object is the one with the highest ``aggregator_score``, or the smallest ``object_id``
  if several have the same.
- Two objects that may overlap are a pair: the one with the better score is the winner, the other
  the loser.
- Objects of different dates (``timestamp``) are never compared: they may be the same tree, seen
  twice. So either every object has a date, or none has (``ALL_DATES`` isn't one).
- The result is that of going through the objects one by one, from the best score to the worst.
  Many pairs are settled at once instead, which is much faster.
"""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

from canopyrs1.core.constants import ALL_DATES, Col, GeomKind
from canopyrs1.core.geometry.shapes import get_largest_part, infer_geom_kind
from canopyrs1.core.tables.objects import Objects

_WINNER = "winner"
_LOSER = "loser"

# How many objects are searched for overlaps at the same time, to limit the memory used.
_CHUNK_SIZE = 100_000


def _rank_objects(objects: Objects) -> gpd.GeoDataFrame:
    """Return the rows of ``objects`` from the best to the worst, without those that have no area.
    Their index is their row number in ``objects``."""
    ranking = objects.df.reset_index(drop=True).sort_values(
        [Col.AGGREGATOR_SCORE, Col.OBJECT_ID],
        ascending=[False, True],
    )
    has_area = shapely.area(ranking.geometry.to_numpy()) > 0
    return ranking[has_area]


def _number_dates(ranking: gpd.GeoDataFrame) -> np.ndarray:
    """Return one number per object, the same for the objects of the same date. If no object has a
    date, they all have the same number. Raises a ValueError if only some of them have one."""
    if Col.TIMESTAMP not in ranking.columns:
        return np.zeros(len(ranking), dtype=int)

    dates = ranking[Col.TIMESTAMP]
    has_date = dates.notna() & (dates != ALL_DATES)
    if not has_date.any():
        return np.zeros(len(ranking), dtype=int)
    if not has_date.all():
        raise ValueError(
            "Some objects have a date and others don't (ALL_DATES isn't one): a tree found in both "
            "groups would be kept twice"
        )
    numbers, _ = pd.factorize(dates)
    return numbers


def _find_pairs(ranking: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return the pairs of objects of the same date whose bounding boxes meet. Their shapes may not
    overlap, which is slower to check.

    A pair holds the positions of its winner and its loser in ``ranking``, the table of
    ``_rank_objects``. The pairs are sorted by loser, and those of a loser from its best winner to
    its worst."""
    geometries = ranking.geometry.to_numpy()
    dates = _number_dates(ranking)
    tree = shapely.STRtree(geometries)
    all_pairs = []
    for start in range(0, len(geometries), _CHUNK_SIZE):
        chunk = geometries[start : start + _CHUNK_SIZE]
        losers, winners = tree.query(chunk)
        losers = losers + start

        # keep each pair of the same date once, seen from its loser
        is_better = winners < losers
        has_same_date = dates[winners] == dates[losers]
        is_pair = is_better & has_same_date
        pairs = pd.DataFrame(
            {_WINNER: winners[is_pair], _LOSER: losers[is_pair]},
            dtype="int32",
        )
        all_pairs.append(pairs.sort_values([_LOSER, _WINNER]))
    return pd.concat(all_pairs, ignore_index=True)


def _settle_pairs(
    pairs: pd.DataFrame,
    n_objects: int,
    is_loser_removed: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Settle the ``pairs`` of ``_find_pairs``, and return whether each of the ``n_objects``
    objects is removed. ``is_loser_removed`` is the rule: given the winners and the losers of some
    pairs, it says which losers are removed.

    Each loser meets its winners one at a time, from the best to the worst. It only meets a winner
    that is final: one that has no better object left to meet, so that is sure to stay."""
    is_removed = np.zeros(n_objects, dtype=bool)
    while len(pairs):
        winners = pairs[_WINNER].to_numpy()
        losers = pairs[_LOSER].to_numpy()

        # find the pairs to settle now: each loser's first pair, if its winner is final. The pairs
        # are sorted by loser, so a loser's first pair is where the loser changes.
        is_first_of_loser = np.diff(losers, prepend=-1) != 0
        is_waiting = np.zeros(n_objects, dtype=bool)
        is_waiting[losers] = True
        is_ready = is_first_of_loser & ~is_waiting[winners]

        # settle them
        ready_losers = losers[is_ready]
        is_beaten = is_loser_removed(winners[is_ready], ready_losers)
        is_removed[ready_losers[is_beaten]] = True

        # drop them, and every pair of an object that was removed
        is_over = is_ready | is_removed[winners] | is_removed[losers]
        pairs = pairs[~is_over]
    return is_removed


def _count_cores() -> int:
    """Return how many cores this process may use: on a cluster, those given to the job."""
    if hasattr(os, "sched_getaffinity"):  # only on Linux
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _run_in_threads(
    operation: Callable[[np.ndarray, np.ndarray], np.ndarray],
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """Return ``operation(left, right)``, a shapely function applied to each polygon of ``left`` and
    the one of ``right`` at the same position. These are the slowest steps, so they use every core:
    shapely can run in several threads at once."""
    n_threads = _count_cores()
    left_parts = np.array_split(left, n_threads)
    right_parts = np.array_split(right, n_threads)
    with ThreadPoolExecutor(n_threads) as executor:
        results = list(executor.map(operation, left_parts, right_parts))
    return np.concatenate(results)


def _get_shared_areas(winners: np.ndarray, losers: np.ndarray) -> np.ndarray:
    """Return the area each polygon of ``winners`` shares with the one of ``losers`` at the same
    position."""
    return shapely.area(_run_in_threads(shapely.intersection, winners, losers))


def nms_iou(objects: Objects, threshold: float) -> Objects:
    """Return the objects left once those that overlap a better one too much are removed: those
    whose IoU with it (the area they share, over the area they cover together) is above
    ``threshold``. An object that was removed doesn't remove others.

    The objects left keep their order and geometry. Objects without an area, such as points, are
    removed. The geometries must be valid. Raises a ValueError if ``threshold`` isn't from 0 to 1,
    or if only some of the objects have a date."""
    if not 0 <= threshold <= 1:
        raise ValueError(f"The threshold must be from 0 to 1: got {threshold}")
    ranking = _rank_objects(objects)
    if ranking.empty:
        return objects.select([])
    geometries = ranking.geometry.to_numpy()
    areas = shapely.area(geometries)

    def has_high_iou(winners: np.ndarray, losers: np.ndarray) -> np.ndarray:
        shared = _get_shared_areas(geometries[winners], geometries[losers])
        covered = areas[winners] + areas[losers] - shared
        return shared / covered > threshold

    # remove the losers with a high IoU, and return the other objects in the order they had
    is_removed = _settle_pairs(_find_pairs(ranking), len(ranking), has_high_iou)
    kept_rows = ranking.index[~is_removed]
    return objects.select(sorted(kept_rows))


def _cut_out(
    losers: np.ndarray,
    winners: np.ndarray,
    min_part_ratio: float,
) -> np.ndarray:
    """Return each of the polygons ``losers`` without the area it shares with the polygon of
    ``winners`` at the same position. If this splits it, only its largest part is returned. The
    result is an empty Polygon if nothing is left, or if the largest part isn't more than
    ``min_part_ratio`` of what is left."""
    remains = _run_in_threads(shapely.difference, losers, winners)
    largest_parts = np.array([get_largest_part(shape) for shape in remains], dtype=object)

    part_areas = shapely.area(largest_parts)
    is_split = shapely.get_num_geometries(remains) > 1
    is_too_small = part_areas <= min_part_ratio * shapely.area(remains)
    is_lost = (part_areas == 0) | (is_split & is_too_small)
    largest_parts[is_lost] = Polygon()
    return largest_parts


def nms_ioa_disambiguate(
    objects: Objects,
    threshold: float,
    min_part_ratio: float = 0.5,
) -> Objects:
    """Return the objects left, without any overlap between those of the same date. An object that
    overlaps a better one is removed if the area they share is above ``threshold``, as a share of
    its own area (the IoA). Otherwise that area is cut out of it.

    If a cut splits an object, only its largest part is kept, or nothing if that part isn't more
    than ``min_part_ratio`` of what the cut left. A box that is no longer a rectangle becomes a
    mask.

    The objects left keep their order. Objects without an area, such as points, are removed. The
    geometries must be valid. Raises a ValueError if ``threshold`` or ``min_part_ratio`` isn't from
    0 to 1, or if only some of the objects have a date."""
    if not 0 <= threshold <= 1 or not 0 <= min_part_ratio <= 1:
        raise ValueError(
            f"The threshold and min_part_ratio must be from 0 to 1: got {threshold} and "
            f"{min_part_ratio}"
        )
    ranking = _rank_objects(objects)
    if ranking.empty:
        return objects.select([])
    first_areas = shapely.area(ranking.geometry.to_numpy())
    geometries = ranking.geometry.to_numpy().copy()  # the cuts are made in this array

    def has_high_ioa_or_is_cut_away(winners: np.ndarray, losers: np.ndarray) -> np.ndarray:
        shared = _get_shared_areas(geometries[winners], geometries[losers])
        is_loser_removed = shared / shapely.area(geometries[losers]) > threshold

        # cut the other losers, and remove those with nothing left
        to_cut = ~is_loser_removed & (shared > 0)
        cut_losers = losers[to_cut]
        pieces = _cut_out(geometries[cut_losers], geometries[winners[to_cut]], min_part_ratio)
        geometries[cut_losers] = pieces
        is_loser_removed[to_cut] = shapely.is_empty(pieces)
        return is_loser_removed

    pairs = _find_pairs(ranking)
    is_removed = _settle_pairs(pairs, len(ranking), has_high_ioa_or_is_cut_away)

    # find the kind of the boxes that were cut, as they may no longer be rectangles
    kinds = ranking[Col.GEOM_KIND].to_numpy().copy()
    is_cut = shapely.area(geometries) < (1 - 1e-9) * first_areas  # past rounding errors
    cut_boxes = (kinds == GeomKind.BOX) & is_cut & ~is_removed
    kinds[cut_boxes] = infer_geom_kind(geometries[cut_boxes])

    # return the objects left in the order they had, with their new geometry and kind
    settled = pd.DataFrame(
        {Col.GEOMETRY: geometries, Col.GEOM_KIND: kinds},
        index=ranking.index,
    )
    kept = settled[~is_removed].sort_index()
    return objects.select(
        kept.index,
        columns={
            Col.GEOMETRY: kept[Col.GEOMETRY].to_list(),
            Col.GEOM_KIND: kept[Col.GEOM_KIND].to_list(),
        },
    )
