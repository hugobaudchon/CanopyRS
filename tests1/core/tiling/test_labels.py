import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.geometry.georef import make_georef, window_georef
from canopyrs1.core.tables.imagery import Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.labels import labels_on_tiles

UTM_18N = "EPSG:32618"

# A 200 x 100 m raster in 1 m pixels, whose top-left corner is at (0, 100).
RASTER = make_georef(
    transform=[1, 0, 0, 0, -1, 100],
    crs=UTM_18N,
    width=200,
    height=100,
    count=3,
    dtype="uint8",
)


def _tiles(cols=(0, 100), **options):
    """Return the 100 m tiles of RASTER starting at the columns ``cols``."""
    georefs = [window_georef(RASTER, col_off=c, row_off=0, width=100, height=100) for c in cols]
    return Tiles.build(georef=georefs, source_path="ortho.tif", **options)


def _labels(geometry, kind=GeomKind.BOX, crs=UTM_18N, **columns):
    return Objects.build(geometry=geometry, geom_kind=kind, crs=crs, columns=columns)


def _with_aoi(tiles, area):
    aoi = gpd.GeoDataFrame(geometry=[area], crs=UTM_18N)
    return assign_to_aois(tiles, load_aois({"train": aoi}, UTM_18N))


# =============================================================================
# The pieces
# =============================================================================


def test_labels_go_on_the_tile_they_are_in():
    labels = _labels([box(110, 10, 130, 30), box(10, 10, 30, 30)], species=["pine", "birch"])
    on_tiles = labels_on_tiles(labels, _tiles())
    assert list(on_tiles.df[Col.TILE_ID]) == [1, 0]
    assert list(on_tiles.df["species"]) == ["pine", "birch"]
    assert on_tiles.df.crs == UTM_18N
    assert on_tiles.df.geometry[0].equals(box(110, 10, 130, 30))
    assert Col.TILE_ID in labels.df and labels.df[Col.TILE_ID].isna().all()  # left as they were


def test_a_label_on_two_tiles_gives_two_objects():
    label = _labels([box(90, 10, 110, 30)], **{Col.OBJECT_ID: [42]})
    on_tiles = labels_on_tiles(label, _tiles(), min_intersection_ratio=0.4)
    assert list(on_tiles.df[Col.TILE_ID]) == [0, 1]
    assert list(on_tiles.df[Col.OBJECT_ID]) == [0, 1]
    # Each is cut to its tile, and still a box.
    assert on_tiles.df.geometry[0].equals(box(90, 10, 100, 30))
    assert on_tiles.df.geometry[1].equals(box(100, 10, 110, 30))
    assert (on_tiles.df[Col.GEOM_KIND] == GeomKind.BOX).all()


def test_pieces_with_too_little_of_their_label_are_left_out():
    label = _labels([box(80, 10, 110, 30)])  # two thirds on tile 0, a third on tile 1
    assert list(labels_on_tiles(label, _tiles(), min_intersection_ratio=0.5).df[Col.TILE_ID]) == [0]
    assert len(labels_on_tiles(label, _tiles())) == 0  # 0.9 by default
    # Exactly the ratio isn't enough.
    half = _labels([box(90, 10, 110, 30)])
    assert len(labels_on_tiles(half, _tiles(), min_intersection_ratio=0.5)) == 0


def test_pieces_of_half_a_pixel_are_left_out():
    labels = _labels([box(10, 10, 10.5, 30), box(10, 10, 10.6, 30)])
    assert len(labels_on_tiles(labels, _tiles())) == 1


def test_labels_outside_the_tiles():
    assert len(labels_on_tiles(_labels([box(500, 10, 520, 30)]), _tiles())) == 0
    assert len(labels_on_tiles(_labels([]), _tiles())) == 0


def test_points():
    points = _labels([Point(10, 10), Point(500, 10)], GeomKind.POINT)
    on_tiles = labels_on_tiles(points, _tiles())
    assert list(on_tiles.df[Col.TILE_ID]) == [0]
    assert on_tiles.df.geometry[0].equals(Point(10, 10))


def test_a_label_that_isn_t_valid_is_repaired():
    bow_tie = Polygon([(10, 10), (30, 30), (30, 10), (10, 30)])
    on_tiles = labels_on_tiles(_labels([bow_tie], GeomKind.MASK), _tiles())
    assert on_tiles.df.geometry[0].is_valid
    assert on_tiles.df.geometry[0].area == pytest.approx(200)


def test_labels_in_another_crs():
    label = gpd.GeoSeries([Point(50, 50).buffer(10)], crs=UTM_18N)
    in_degrees = _labels(label.to_crs("EPSG:4326"), GeomKind.MASK, crs="EPSG:4326")
    on_tiles = labels_on_tiles(in_degrees, _tiles())
    assert on_tiles.df.crs == UTM_18N
    assert on_tiles.df.geometry[0].hausdorff_distance(label[0]) < 1e-3


# =============================================================================
# AOIs
# =============================================================================


def test_pieces_are_cut_to_their_tile_s_aoi():
    tiles = _with_aoi(_tiles(), box(0, 0, 50, 100))
    labels = _labels([box(10, 10, 30, 30), box(34, 10, 54, 30), box(60, 10, 80, 30)])
    on_tiles = labels_on_tiles(labels, tiles, min_intersection_ratio=0.5)
    # Inside; 80% inside, cut; and outside, though it is in the tile.
    assert len(on_tiles) == 2
    assert on_tiles.df.geometry[1].equals(box(34, 10, 50, 30))


def test_the_ratio_is_the_part_of_the_label_in_both_the_tile_and_the_aoi():
    # 80% of the label is in the tile, and 80% of that in the AOI: 64% of the label.
    tiles = _with_aoi(_tiles(cols=(0,)), box(0, 0, 100, 26))
    label = _labels([box(85, 10, 103.75, 30)])
    assert len(labels_on_tiles(label, tiles, min_intersection_ratio=0.6)) == 1
    assert len(labels_on_tiles(label, tiles, min_intersection_ratio=0.7)) == 0


def test_a_box_cut_by_a_slanted_aoi_becomes_a_mask():
    tiles = _with_aoi(_tiles(), Polygon([(0, 0), (100, 0), (0, 100)]))
    labels = _labels([box(10, 10, 30, 30), box(40, 40, 60, 60)])
    on_tiles = labels_on_tiles(labels, tiles, min_intersection_ratio=0.4)
    assert list(on_tiles.df[Col.GEOM_KIND]) == [GeomKind.BOX, GeomKind.MASK]


# =============================================================================
# Several dates
# =============================================================================


def test_a_tree_keeps_one_id_per_tile_across_its_dates():
    # The two tiles overlap by half, and both hold the tree.
    tree = _labels(
        [box(60, 10, 80, 30), box(60, 10, 82, 32)],
        **{Col.OBJECT_ID: [42, 42], Col.TIMESTAMP: [2024, 2025]},
    )
    on_tiles = labels_on_tiles(tree, _tiles(cols=(0, 50)))
    assert list(on_tiles.df[Col.TILE_ID]) == [0, 1, 0, 1]
    assert list(on_tiles.df[Col.TIMESTAMP]) == [2024, 2024, 2025, 2025]
    assert list(on_tiles.df[Col.OBJECT_ID]) == [0, 1, 0, 1]


def test_a_tile_seen_at_two_dates_gets_each_label_once():
    tiles = _tiles(cols=(0, 0), timestamp=[2024, 2025], columns={Col.TILE_ID: [7, 7]})
    on_tiles = labels_on_tiles(_labels([box(10, 10, 30, 30)]), tiles)
    assert list(on_tiles.df[Col.TILE_ID]) == [7]


# =============================================================================
# What can't be done
# =============================================================================


def test_labels_and_tiles_need_a_crs():
    plain = Tiles.build(georef=[{**RASTER, "crs": None}])
    for labels, tiles in ((_labels([box(0, 0, 9, 9)], crs=None), _tiles()), (_labels([]), plain)):
        with pytest.raises(ValueError, match="both need a CRS"):
            labels_on_tiles(labels, tiles)


@pytest.mark.parametrize("ratio", [-0.1, 1.0, np.nan])
def test_a_ratio_that_can_t_be(ratio):
    with pytest.raises(ValueError, match="min_intersection_ratio must be from 0 to under 1"):
        labels_on_tiles(_labels([]), _tiles(), min_intersection_ratio=ratio)
