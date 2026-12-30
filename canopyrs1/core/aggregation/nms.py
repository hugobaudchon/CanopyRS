"""Non-maximum suppression (NMS): where objects overlap too much, only the one with the best score
is kept.

- Two objects that overlap are a pair: the one with the better score is the winner, the other the
  loser.
- The result is that of going through the objects one by one, from the best score to the worst.
  Many pairs are settled at once instead, which is much faster.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import shapely

from canopyrs1.core.constants import Col
from canopyrs1.core.tables.objects import Objects

_WINNER = "winner"
_LOSER = "loser"

# How many objects are searched for overlaps at the same time, to limit the memory used.
_CHUNK_SIZE = 100_000


def _find_overlaps(geometries: np.ndarray) -> pd.DataFrame:
    """Return the pairs of ``geometries`` that overlap or touch. ``geometries`` must be sorted from
    the best score to the worst. A pair is the row numbers of its winner and its loser. The pairs
    are sorted by loser, and those of a loser from its best winner to its worst."""
    tree = shapely.STRtree(geometries)
    all_pairs = []
    for start in range(0, len(geometries), _CHUNK_SIZE):
        chunk = geometries[start : start + _CHUNK_SIZE]
        losers, winners = tree.query(chunk, predicate="intersects")
        losers = losers + start

        # keep each pair once, seen from its loser
        is_better = winners < losers
        pairs = pd.DataFrame(
            {_WINNER: winners[is_better], _LOSER: losers[is_better]},
            dtype="int32",
        )
        all_pairs.append(pairs.sort_values([_LOSER, _WINNER]))
    return pd.concat(all_pairs, ignore_index=True)


def _settle_pairs(
    pairs: pd.DataFrame,
    n_objects: int,
    is_loser_removed: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Settle the ``pairs`` of ``_find_overlaps``, and return whether each of the ``n_objects``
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


def nms_iou(objects: Objects, threshold: float) -> Objects:
    """Return the objects left once those that overlap a better one too much are removed: those
    whose IoU with it (the area they share, over the area they cover together) is above
    ``threshold``. An object that was removed doesn't remove others.

    The best object is the one with the highest ``aggregator_score``, or the smallest
    ``object_id`` if several have the same. The objects left keep their order and geometry.
    Objects without an area, such as points, are removed. The geometries must be valid.

    Raises a ValueError if ``threshold`` isn't from 0 to 1."""
    if not 0 <= threshold <= 1:
        raise ValueError(f"The threshold must be from 0 to 1: got {threshold}")

    # sort the objects from the best to the worst, without those that have no area
    ranking = objects.df.reset_index(drop=True).sort_values(
        [Col.AGGREGATOR_SCORE, Col.OBJECT_ID],
        ascending=[False, True],
    )
    ranking = ranking[shapely.area(ranking.geometry.to_numpy()) > 0]
    if ranking.empty:
        return objects.select([])
    geometries = ranking.geometry.to_numpy()
    areas = shapely.area(geometries)

    def has_high_iou(winners: np.ndarray, losers: np.ndarray) -> np.ndarray:
        shared = shapely.area(shapely.intersection(geometries[winners], geometries[losers]))
        covered = areas[winners] + areas[losers] - shared
        return shared / covered > threshold

    # remove the losers with a high IoU, and return the other objects in the order they had
    pairs = _find_overlaps(geometries)
    is_removed = _settle_pairs(pairs, len(ranking), has_high_iou)
    kept_rows = ranking.index[~is_removed]
    return objects.select(sorted(kept_rows))
