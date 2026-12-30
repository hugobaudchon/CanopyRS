import pytest
from shapely.geometry import box

from canopyrs1.core.aggregation.edges import drop_edge_objects
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects
from tests1.conftest import make_georef

UTM_18N = "EPSG:32618"

# Two tiles of 100 x 100 m: tile 0 covers x from 0 to 100, and tile 1 from 50 to 150.
TILE = make_georef(width=100, height=100, x0=0, y0=100)
NEXT_TILE = make_georef(width=100, height=100, x0=50, y0=100)


def _tiles():
    return Tiles.build(georef=[TILE, NEXT_TILE])


def _objects(geometry, tile_id=0, crs=UTM_18N):
    return Objects.build(geometry=geometry, geom_kind=GeomKind.BOX, crs=crs, tile_id=tile_id)


def _kept(objects, tiles, margin):
    """Return the ids of the objects kept, which are their row numbers in ``objects``."""
    return list(drop_edge_objects(objects, tiles, margin).df[Col.OBJECT_ID])


def test_objects_reaching_the_margin_are_dropped():
    # With a margin of 10%, objects must be between 10 and 90 m.
    boxes = [
        box(11, 11, 89, 89),
        box(9, 40, 20, 50),  # left
        box(80, 40, 91, 50),  # right
        box(40, 9, 50, 20),  # bottom
        box(40, 80, 50, 91),  # top
        box(1, 1, 5, 5),  # entirely in the margin
    ]
    assert _kept(_objects(boxes), _tiles(), margin=0.1) == [0]


def test_each_object_is_compared_with_its_own_tile():
    # The same box, 5 m from the right edge of tile 0 and in the middle of tile 1.
    objects = _objects([box(85, 40, 95, 50)] * 2, tile_id=[0, 1])
    assert _kept(objects, _tiles(), margin=0.1) == [1]


def test_a_margin_of_0_keeps_everything():
    boxes = [box(0, 0, 10, 10), box(-1, 40, 10, 50)]  # on the edge, and past it
    assert _kept(_objects(boxes), _tiles(), margin=0) == [0, 1]


def test_the_margin_follows_the_width_and_the_height():
    # A tile of 200 x 100 m: 20 m on the left and right, 10 m at the top and bottom.
    tiles = Tiles.build(georef=[make_georef(width=200, height=100, x0=0, y0=100)])
    boxes = [box(21, 11, 179, 89), box(15, 40, 30, 50), box(40, 5, 50, 20)]
    assert _kept(_objects(boxes), tiles, margin=0.1) == [0]


def test_a_tile_on_two_sources():
    tiles = Tiles.build(georef=[TILE, TILE], timestamp=[0, 1], columns={Col.TILE_ID: [7, 7]})
    objects = _objects([box(40, 40, 50, 50), box(1, 1, 5, 5)], tile_id=7)
    assert _kept(objects, tiles, margin=0.1) == [0]


def test_no_objects():
    assert len(drop_edge_objects(_objects([]), _tiles(), margin=0.1)) == 0


@pytest.mark.parametrize("margin", [-0.1, 0.5])
def test_a_margin_out_of_range_is_refused(margin):
    with pytest.raises(ValueError, match="margin must be from 0 to under 0.5"):
        drop_edge_objects(_objects([box(40, 40, 50, 50)]), _tiles(), margin)


def test_objects_without_a_crs_are_refused():
    objects = _objects([box(40, 40, 50, 50)], crs=None)
    with pytest.raises(ValueError, match="need a CRS"):
        drop_edge_objects(objects, _tiles(), margin=0.1)


def test_an_object_on_an_unknown_tile_is_refused():
    objects = _objects([box(40, 40, 50, 50)], tile_id=3)
    with pytest.raises(ValueError, match="needs a tile_id"):
        drop_edge_objects(objects, _tiles(), margin=0.1)
