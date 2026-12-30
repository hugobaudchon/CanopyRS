import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from canopyrs1.core.aggregation import nms
from canopyrs1.core.aggregation.nms import nms_iou, nms_ioa_disambiguate
from canopyrs1.core.constants import ALL_DATES, Col, GeomKind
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
# IoA, with the smaller overlaps cut out
# =============================================================================


def test_a_small_overlap_is_cut_out_of_the_worse_object():
    # They share 40 of the 100 of the second.
    objects = _objects([_strip(0), _strip(6)], scores=[0.9, 0.8])
    left = nms_ioa_disambiguate(objects, threshold=0.5)
    assert list(left.df[Col.OBJECT_ID]) == [0, 1]
    assert left.df.geometry[0].equals(_strip(0))
    assert left.df.geometry[1].equals(box(10, 0, 16, 10))
    assert left.df.crs == objects.df.crs


def test_a_large_overlap_removes_the_worse_object():
    objects = _objects([_strip(0), _strip(6)], scores=[0.9, 0.8])
    assert list(nms_ioa_disambiguate(objects, threshold=0.3).df[Col.OBJECT_ID]) == [0]


def test_the_overlap_is_a_share_of_the_worse_object_only():
    small, large = box(4, 4, 6, 6), _strip(0)
    # The small one is wholly inside the large one, which is better.
    objects = _objects([small, large], scores=[0.8, 0.9])
    assert list(nms_ioa_disambiguate(objects, threshold=0.5).df[Col.OBJECT_ID]) == [1]
    # It is better: it only covers 4% of the large one, which gets a hole.
    objects = _objects([small, large], scores=[0.9, 0.8])
    left = nms_ioa_disambiguate(objects, threshold=0.5)
    assert left.df.geometry[1].area == pytest.approx(96)


def test_an_object_cut_before_is_compared_as_it_is_now():
    # The first cuts the second to x from 10 to 16, and the third to x from 10 to 18. The third then
    # shares 60 of its 80 with the second. Uncut, it would share 80 of its 100.
    objects = _objects([_strip(0), _strip(6), _strip(8)], scores=[0.9, 0.8, 0.7])
    assert list(nms_ioa_disambiguate(objects, threshold=0.74).df[Col.OBJECT_ID]) == [0, 1]
    left = nms_ioa_disambiguate(objects, threshold=0.76)
    assert list(left.df[Col.OBJECT_ID]) == [0, 1, 2]
    assert left.df.geometry[2].equals(box(16, 0, 18, 10))


def test_only_the_largest_part_of_a_split_object_is_kept():
    # The middle is cut out, leaving 100 on the left and 180 on the right: 64% of what is left.
    objects = _objects([box(10, -5, 12, 15), box(0, 0, 30, 10)], scores=[0.9, 0.8])
    left = nms_ioa_disambiguate(objects, threshold=0.5, min_part_ratio=0.6)
    assert left.df.geometry[1].equals(box(12, 0, 30, 10))
    left = nms_ioa_disambiguate(objects, threshold=0.5, min_part_ratio=0.7)
    assert list(left.df[Col.OBJECT_ID]) == [0]


def test_a_box_that_is_no_longer_a_rectangle_becomes_a_mask():
    # The second loses its left side, and the third a corner.
    objects = Objects.build(
        geometry=[_strip(0), _strip(6), box(-5, 5, 5, 15)],
        geom_kind=GeomKind.BOX,
        crs="EPSG:32618",
        columns={Col.AGGREGATOR_SCORE: [0.9, 0.8, 0.7]},
    )
    left = nms_ioa_disambiguate(objects, threshold=0.5)
    assert list(left.df[Col.GEOM_KIND]) == [GeomKind.BOX, GeomKind.BOX, GeomKind.MASK]


def test_the_objects_given_are_left_as_they_were():
    objects = _objects([_strip(0), _strip(6)], scores=[0.9, 0.8])
    nms_ioa_disambiguate(objects, threshold=0.5)
    assert list(objects.df.geometry) == [_strip(0), _strip(6)]


def test_no_objects_with_ioa():
    assert len(nms_ioa_disambiguate(_objects([], scores=[]), threshold=0.5)) == 0
    assert len(nms_ioa_disambiguate(_objects([Point(5, 5)], scores=[0.9]), threshold=0.5)) == 0


@pytest.mark.parametrize("options", [dict(threshold=1.1), dict(threshold=0.5, min_part_ratio=-1)])
def test_options_out_of_range_are_refused(options):
    with pytest.raises(ValueError, match="threshold and min_part_ratio must be from 0 to 1"):
        nms_ioa_disambiguate(_objects([_strip(0)], scores=[0.9]), **options)


# =============================================================================
# Dates
# =============================================================================


@pytest.mark.parametrize("nms_function", [nms_iou, nms_ioa_disambiguate])
def test_objects_of_different_dates_are_not_compared(nms_function):
    # The same object, twice at each date: the best of each date is kept.
    timestamps = [2024, 2024, 2025, 2025]
    objects = _objects([_strip(0)] * 4, [0.9, 0.8, 0.3, 0.4], **{Col.TIMESTAMP: timestamps})
    left = nms_function(objects, threshold=0.5)
    assert list(left.df[Col.OBJECT_ID]) == [0, 3]


@pytest.mark.parametrize("timestamps", [[None, None], [ALL_DATES, ALL_DATES], [None, ALL_DATES]])
def test_objects_without_a_date_are_all_compared(timestamps):
    objects = _objects([_strip(0)] * 2, [0.8, 0.9], **{Col.TIMESTAMP: timestamps})
    assert _kept(objects, threshold=0.5) == [1]


@pytest.mark.parametrize("timestamp", [None, ALL_DATES])
@pytest.mark.parametrize("nms_function", [nms_iou, nms_ioa_disambiguate])
def test_objects_with_and_without_a_date_are_refused(nms_function, timestamp):
    objects = _objects([_strip(0)] * 2, [0.8, 0.9], **{Col.TIMESTAMP: [2024, timestamp]})
    with pytest.raises(ValueError, match="Some objects have a date and others don't"):
        nms_function(objects, threshold=0.5)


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


def _cut_by_better_ones(geometry, better_ones, threshold, min_part_ratio):
    """Return what is left of ``geometry`` after meeting ``better_ones`` one at a time, or None if
    it is removed."""
    for better in better_ones:
        shared = geometry.intersection(better).area
        if shared / geometry.area > threshold:
            return None
        if shared > 0:
            remains = geometry.difference(better)
            parts = list(getattr(remains, "geoms", [remains]))
            geometry = max(parts, key=lambda part: part.area)
            if len(parts) > 1 and geometry.area <= min_part_ratio * remains.area:
                return None
            if geometry.area == 0:
                return None
    return geometry


@pytest.mark.parametrize("threshold, min_part_ratio", [(0.3, 0.5), (0.5, 0.9), (0.8, 0.5)])
def test_same_result_as_a_plain_nms_with_ioa(threshold, min_part_ratio):
    objects = _random_objects()
    left = nms_ioa_disambiguate(objects, threshold, min_part_ratio)

    ranking = objects.df.sort_values(Col.AGGREGATOR_SCORE, ascending=False, kind="stable")
    expected = {}
    for object_id, geometry in zip(ranking[Col.OBJECT_ID], ranking.geometry):
        geometry = _cut_by_better_ones(geometry, expected.values(), threshold, min_part_ratio)
        if geometry is not None:
            expected[object_id] = geometry

    assert 0 < len(left) < len(objects)
    assert list(left.df[Col.OBJECT_ID]) == sorted(expected)
    for object_id, geometry in zip(left.df[Col.OBJECT_ID], left.df.geometry):
        assert geometry.symmetric_difference(expected[object_id]).area < 1e-6


def test_searching_in_small_chunks_changes_nothing(monkeypatch):
    objects = _random_objects()
    expected = _kept(objects, threshold=0.3)
    monkeypatch.setattr(nms, "_CHUNK_SIZE", 7)
    assert _kept(objects, threshold=0.3) == expected
