import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from canopyrs1.core.aggregation import nms
from canopyrs1.core.aggregation.nms import nms_iou
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.objects import Objects


def _objects(geometry, scores, **columns):
    return Objects.build(
        geometry=geometry,
        geom_kind=GeomKind.MASK,
        crs="EPSG:32618",
        columns={Col.AGGREGATOR_SCORE: scores, **columns},
    )


def _kept(objects, threshold):
    """Return the ids of the objects kept, which are their row numbers in ``objects``."""
    return list(nms_iou(objects, threshold).df[Col.OBJECT_ID])


def _strip(x):
    """Return a box of 10 x 10 starting at ``x``."""
    return box(x, 0, x + 10, 10)


# =============================================================================
# IoU
# =============================================================================


def test_the_worse_of_two_overlapping_objects_is_removed():
    # They share 80 of the 120 they cover: an IoU of 0.67.
    objects = _objects([_strip(0), _strip(2)], scores=[0.8, 0.9])
    assert _kept(objects, threshold=0.6) == [1]
    assert _kept(objects, threshold=0.7) == [0, 1]


def test_objects_apart_or_only_touching_are_kept():
    objects = _objects([_strip(0), _strip(10), _strip(50)], scores=[0.9, 0.8, 0.7])
    assert _kept(objects, threshold=0) == [0, 1, 2]


def test_a_removed_object_doesn_t_remove_others():
    # Each one has an IoU of 0.67 with the next, and 0.43 with the one after. The first removes the
    # second, which would have removed the third.
    objects = _objects([_strip(0), _strip(2), _strip(4)], scores=[0.9, 0.8, 0.7])
    assert _kept(objects, threshold=0.6) == [0, 2]


def test_the_smallest_id_is_the_best_of_equal_scores():
    objects = _objects([_strip(0), _strip(1)], scores=[0.9, 0.9], **{Col.OBJECT_ID: [7, 3]})
    assert _kept(objects, threshold=0.5) == [3]


def test_the_objects_left_keep_their_order_and_columns():
    geometry = [_strip(0), _strip(100), _strip(1), _strip(200)]
    objects = _objects(geometry, scores=[0.5, 0.6, 0.9, 0.7], **{Col.DETECTOR_SCORE: [1, 2, 3, 4]})
    left = nms_iou(objects, threshold=0.5)
    assert list(left.df[Col.OBJECT_ID]) == [1, 2, 3]
    assert list(left.df[Col.DETECTOR_SCORE]) == [2, 3, 4]
    assert list(left.df.geometry) == geometry[1:]


def test_objects_without_an_area_are_removed():
    objects = _objects([Point(5, 5), _strip(0)], scores=[0.9, 0.8])
    assert _kept(objects, threshold=0.5) == [1]
    assert _kept(_objects([Point(5, 5)], scores=[0.9]), threshold=0.5) == []


def test_no_objects():
    assert _kept(_objects([], scores=[]), threshold=0.5) == []


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_a_threshold_out_of_range_is_refused(threshold):
    with pytest.raises(ValueError, match="threshold must be from 0 to 1"):
        nms_iou(_objects([_strip(0)], scores=[0.9]), threshold)


# =============================================================================
# Many objects, compared with a plain NMS
# =============================================================================


def _random_objects(n=400):
    """Return ``n`` circles and boxes in a small area, each overlapping many others. Their scores
    have one decimal, so many are equal."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 60, (2, n))
    size = rng.uniform(4, 12, n)
    circles = shapely.buffer(shapely.points(x, y), size)
    boxes = shapely.box(x - size, y - size, x + size, y + size)
    geometry = np.where(rng.random(n) < 0.5, circles, boxes)
    return _objects(geometry, scores=rng.uniform(0, 1, n).round(1))


def _iou(a, b):
    shared = a.intersection(b).area
    return shared / (a.area + b.area - shared)


def _plain_nms(objects, threshold):
    """Return the ids kept by going through the objects one by one, from the best to the worst."""
    ranking = objects.df.sort_values(Col.AGGREGATOR_SCORE, ascending=False, kind="stable")
    kept = {}
    for object_id, geometry in zip(ranking[Col.OBJECT_ID], ranking.geometry):
        if all(_iou(geometry, better) <= threshold for better in kept.values()):
            kept[object_id] = geometry
    return sorted(kept)


@pytest.mark.parametrize("threshold", [0.0, 0.1, 0.3, 0.5, 0.8])
def test_same_result_as_a_plain_nms(threshold):
    objects = _random_objects()
    kept = _kept(objects, threshold)
    assert 0 < len(kept) < len(objects)
    assert kept == _plain_nms(objects, threshold)


def test_searching_in_small_chunks_changes_nothing(monkeypatch):
    objects = _random_objects()
    expected = _kept(objects, threshold=0.3)
    monkeypatch.setattr(nms, "_CHUNK_SIZE", 7)
    assert _kept(objects, threshold=0.3) == expected
