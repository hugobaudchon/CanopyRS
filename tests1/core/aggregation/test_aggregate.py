import pytest
from shapely.geometry import Polygon, box

from canopyrs1.core.aggregation.aggregate import IOA_DISAMBIGUATE, IOU, aggregate
from canopyrs1.core.constants import ALL_DATES, Col, GeomKind
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects
from tests1.conftest import make_georef

# Two tiles of 100 x 100 m: tile 0 covers x from 0 to 100, and tile 1 from 50 to 150. With the
# default margin of 5%, objects must be 5 m away from the edges.
TILE = make_georef(width=100, height=100, x0=0, y0=100)
NEXT_TILE = make_georef(width=100, height=100, x0=50, y0=100)

DETECTOR_ONLY = {Col.DETECTOR_SCORE: 1}


def _tiles():
    return Tiles.build(georef=[TILE, NEXT_TILE])


def _objects(geometry, tile_id, detector_score, **columns):
    return Objects.build(
        geometry=geometry,
        geom_kind=GeomKind.MASK,
        crs="EPSG:32618",
        tile_id=tile_id,
        columns={Col.DETECTOR_SCORE: detector_score, **columns},
    )


def test_a_tree_found_on_two_tiles_is_kept_once():
    # The tree is whole on both tiles, with a better score on the second.
    objects = _objects([box(60, 40, 70, 50), box(61, 40, 71, 50)], [0, 1], [0.7, 0.9])
    left = aggregate(objects, _tiles(), score_weights=DETECTOR_ONLY)
    assert list(left.df[Col.OBJECT_ID]) == [1]
    assert list(left.df[Col.TILE_ID]) == [1]
    assert list(left.df[Col.AGGREGATOR_SCORE]) == pytest.approx([0.9])


def test_a_tree_cut_by_an_edge_doesn_t_remove_the_whole_one():
    # Cut by the right edge of tile 0, with a better score, and whole on tile 1.
    objects = _objects([box(92, 40, 100, 50), box(92, 40, 102, 50)], [0, 1], [0.9, 0.7])
    left = aggregate(objects, _tiles(), score_weights=DETECTOR_ONLY)
    assert list(left.df[Col.OBJECT_ID]) == [1]
    left = aggregate(objects, _tiles(), score_weights=DETECTOR_ONLY, edge_margin=0)
    assert list(left.df[Col.OBJECT_ID]) == [0]


def test_low_combined_scores_are_left_out():
    objects = _objects(
        [box(10, 40, 20, 50), box(30, 40, 40, 50), box(60, 40, 70, 50)],
        tile_id=0,
        detector_score=[0.9, 0.5, 0.9],
        **{Col.SEGMENTER_SCORE: [0.9, 0.5, 0.1]},
    )
    # The geometric means are 0.9, 0.5 and 0.3. A score equal to the threshold is kept.
    weights = {Col.DETECTOR_SCORE: 0.5, Col.SEGMENTER_SCORE: 0.5}
    left = aggregate(objects, _tiles(), score_weights=weights, score_threshold=0.5)
    assert list(left.df[Col.OBJECT_ID]) == [0, 1]


def test_the_objects_left_can_all_miss_a_score():
    # The only object with a segmenter score is too close to the edge: the other isn't refused.
    objects = _objects(
        [box(0, 40, 10, 50), box(30, 40, 40, 50)],
        tile_id=0,
        detector_score=[0.9, 0.9],
        **{Col.SEGMENTER_SCORE: [0.9, None]},
    )
    weights = {Col.DETECTOR_SCORE: 0.5, Col.SEGMENTER_SCORE: 0.5}
    left = aggregate(objects, _tiles(), score_weights=weights, score_threshold=0)
    assert list(left.df[Col.OBJECT_ID]) == [1]


def test_the_algorithm_chosen_is_used():
    # They share 40 of the 100 of the second: an IoU of 0.25.
    objects = _objects([box(20, 40, 30, 50), box(26, 40, 36, 50)], 0, [0.9, 0.8])
    options = dict(score_weights=DETECTOR_ONLY, nms_threshold=0.5)
    left = aggregate(objects, _tiles(), nms_algorithm=IOU, **options)
    assert left.df.geometry[1].equals(box(26, 40, 36, 50))
    left = aggregate(objects, _tiles(), nms_algorithm=IOA_DISAMBIGUATE, **options)
    assert left.df.geometry[1].equals(box(30, 40, 36, 50))


@pytest.mark.parametrize("nms_algorithm", [IOU, IOA_DISAMBIGUATE])
def test_invalid_polygons_are_repaired(nms_algorithm):
    # The outline crosses itself in the middle, making two triangles of 25 each.
    crossed = Polygon([(20, 40), (30, 50), (30, 40), (20, 50)])
    objects = _objects([crossed, box(60, 40, 70, 50)], 0, [0.9, 0.8])
    left = aggregate(
        objects, _tiles(), score_weights=DETECTOR_ONLY, nms_algorithm=nms_algorithm
    )
    assert len(left) == 2 and left.df.geometry.is_valid.all()
    assert left.df.geometry[0].area == pytest.approx(50)
    assert objects.df.geometry[0].equals_exact(crossed, 0)  # the objects given don't change


def test_a_tree_found_at_two_dates_is_kept_at_each():
    # One tile seen at two dates, and the same tree found at both.
    tiles = Tiles.build(
        georef=[TILE, TILE], timestamp=[2024, 2025], columns={Col.TILE_ID: [0, 0]}
    )
    tree = [box(20, 40, 30, 50)] * 2
    dated = _objects(tree, 0, [0.9, 0.8], **{Col.TIMESTAMP: [2024, 2025]})
    left = aggregate(dated, tiles, score_weights=DETECTOR_ONLY)
    assert list(left.df[Col.OBJECT_ID]) == [0, 1]

    # Valid on both dates, it is the same tree found twice.
    on_all_dates = _objects(tree, 0, [0.9, 0.8], **{Col.TIMESTAMP: ALL_DATES})
    left = aggregate(on_all_dates, tiles, score_weights=DETECTOR_ONLY)
    assert list(left.df[Col.OBJECT_ID]) == [0]

    # Without a date, nothing says which it is.
    with pytest.raises(ValueError, match="The tiles have several dates"):
        aggregate(_objects(tree, 0, [0.9, 0.8]), tiles, score_weights=DETECTOR_ONLY)


@pytest.mark.parametrize("nms_algorithm", [IOU, IOA_DISAMBIGUATE])
def test_nothing_left(nms_algorithm):
    options = dict(score_weights=DETECTOR_ONLY, nms_algorithm=nms_algorithm)
    assert len(aggregate(_objects([], 0, []), _tiles(), **options)) == 0
    low = _objects([box(20, 40, 30, 50)], 0, [0.1])
    left = aggregate(low, _tiles(), **options)
    assert len(left) == 0 and Col.AGGREGATOR_SCORE in left.df.columns


def test_an_unknown_algorithm_is_refused():
    objects = _objects([box(20, 40, 30, 50)], 0, [0.9])
    with pytest.raises(ValueError, match="Unknown algorithm 'soft'"):
        aggregate(objects, _tiles(), score_weights=DETECTOR_ONLY, nms_algorithm="soft")
