import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from canopyrs1.core.constants import ALL_DATES, Col, GeomKind
from canopyrs1.core.geometry.georef import make_georef, resize_georef, window_georef
from canopyrs1.core.tables.contracts import Need
from canopyrs1.core.tables.imagery import Crops, Tiles
from canopyrs1.core.tables.objects import OBJECT_ROW, TILE_ROW, Objects


def _boxes():
    """Return three boxes found on two tiles, with their detector score."""
    return Objects.build(
        geometry=[box(0, 0, 10, 10), box(5, 5, 20, 20), box(30, 30, 40, 40)],
        geom_kind=GeomKind.BOX,
        tile_id=[0, 0, 1],
        columns={Col.DETECTOR_SCORE: [0.9, 0.8, 0.7]},
    )


def test_build():
    boxes = _boxes()
    assert list(boxes.df[Col.OBJECT_ID]) == [0, 1, 2]
    assert list(boxes.df[Col.TILE_ID]) == [0, 0, 1]
    assert (boxes.df[Col.GEOM_KIND] == GeomKind.BOX).all()
    assert not boxes.has_crs


def test_build_with_their_ids():
    # One tree at two dates, and another: the ids given are kept.
    columns = {Col.OBJECT_ID: [7, 7, 9], Col.TIMESTAMP: [2024, 2025, 2024]}
    trees = Objects.build(
        geometry=[box(0, 0, 1, 1)] * 3, geom_kind=GeomKind.BOX, columns=columns
    )
    assert list(trees.df[Col.OBJECT_ID]) == [7, 7, 9]


REPEATED_OBJECTS = [
    {Col.OBJECT_ID: [7, 7]},  # no date
    {Col.OBJECT_ID: [7, 7], Col.TIMESTAMP: [None, None]},
    {Col.OBJECT_ID: [7, 7], Col.TIMESTAMP: [2024, 2024]},
    {Col.OBJECT_ID: [7, 7], Col.TIMESTAMP: [2024, 2024], Col.MODALITY: ["rgb", "rgb"]},
]


@pytest.mark.parametrize("columns", REPEATED_OBJECTS)
def test_the_same_object_twice(columns):
    # Two pieces of a label on two tiles, for example: they are two objects.
    with pytest.raises(ValueError, match=r"several rows with the same object_id.*\[7\]"):
        Objects.build(
            geometry=[box(0, 0, 1, 1)] * 2,
            geom_kind=GeomKind.BOX,
            tile_id=[0, 1],
            columns=columns,
        )


def test_an_object_seen_in_two_modalities():
    columns = {Col.OBJECT_ID: [7, 7], Col.MODALITY: ["rgb", "lidar"]}
    tree = Objects.build(geometry=[box(0, 0, 1, 1)] * 2, geom_kind=GeomKind.BOX, columns=columns)
    assert len(tree) == 2


def test_build_nothing():
    empty = Objects.build(geometry=[], geom_kind=GeomKind.BOX)
    assert len(empty) == 0
    assert {Col.OBJECT_ID, Col.TILE_ID} <= set(empty.df.columns)


def test_an_unknown_geom_kind():
    with pytest.raises(ValueError, match="Unknown geom_kind \\['polygon'\\]"):
        Objects.build(geometry=[box(0, 0, 1, 1)], geom_kind="polygon")


# =============================================================================
# build_from_pixels and get_geometry_in_tile_coords
# =============================================================================


def _raster(crs, left):
    """A 2048 px raster at 0.1 m, its top-left corner at (``left``, 5040000) in ``crs``."""
    return make_georef(
        transform=[0.1, 0, left, 0, -0.1, 5040000],
        crs=crs,
        width=2048,
        height=2048,
        count=3,
        dtype="uint8",
    )


def _same(a, b):
    """Whether geometries ``a`` and ``b`` are the same, up to floating-point rounding."""
    return a.hausdorff_distance(b) < 1e-6


# Two orthos on either side of the UTM 18N / 19N line, near Montreal.
ZONE_18 = _raster("EPSG:32618", 700000)
ZONE_19 = _raster("EPSG:32619", 230000)


def _two_zones():
    """Return (orthos, tiles): the two orthos, on disk, and two 1024 px windows of each, none on
    disk. Tiles 0 and 1 are the top-left and top-right windows of ZONE_18, 2 and 3 of ZONE_19. The
    orthos are two places, so a Tiles table rather than Sources."""
    sources = Tiles.build(georef=[ZONE_18, ZONE_19], path=["zone_18.tif", "zone_19.tif"])
    georefs = [
        window_georef(raster, col_off=col, row_off=0, width=1024, height=1024)
        for raster in (ZONE_18, ZONE_19)
        for col in (0, 1024)
    ]
    tiles = Tiles.build(georef=georefs, source_path=["zone_18.tif"] * 2 + ["zone_19.tif"] * 2)
    return sources, tiles


def _detections(tiles):
    """One 10 px box at pixel (100, 100) of each tile, listed with the tiles of both orthos
    interleaved."""
    return Objects.build_from_pixels(
        tiles,
        geometry=[box(100, 100, 110, 110)] * 4,
        geom_kind=GeomKind.BOX,
        tile_id=[0, 2, 1, 3],
        columns={Col.DETECTOR_SCORE: [0.9, 0.8, 0.7, 0.6]},
    )


def test_pixel_objects_are_moved_to_the_tiles_crs():
    _, tiles = _two_zones()
    boxes = _detections(tiles)
    assert boxes.df.crs == tiles.df.crs == "EPSG:32618"
    assert _same(boxes.df.geometry[0], box(700010, 5039989, 700011, 5039990))
    assert list(boxes.df[Col.TILE_ID]) == [0, 2, 1, 3]
    assert list(boxes.df[Col.DETECTOR_SCORE]) == [0.9, 0.8, 0.7, 0.6]


def test_objects_in_their_tile_s_crs():
    _, tiles = _two_zones()
    geometry = _detections(tiles).get_geometry_in_tile_coords(tiles)
    assert geometry.crs is None  # the tiles are in two CRSs
    # Pixel (100, 100) is 10 m right of and below each tile's top-left corner; tile 1 (row 2)
    # starts 102.4 m right of its ortho's.
    assert _same(geometry[0], box(700010, 5039989, 700011, 5039990))
    assert _same(geometry[1], box(230010, 5039989, 230011, 5039990))
    assert _same(geometry[2], box(700112.4, 5039989, 700113.4, 5039990))


def test_objects_in_their_tile_s_pixels():
    _, tiles = _two_zones()
    geometry = _detections(tiles).get_geometry_in_tile_coords(tiles, pixels=True)
    assert all(_same(g, box(100, 100, 110, 110)) for g in geometry)


def test_objects_without_their_tile():
    _, tiles = _two_zones()
    for tile_id in (None, [0, None], [0, 99]):
        objects = Objects.build(
            geometry=[Point(0, 0)] * 2,
            geom_kind=GeomKind.POINT,
            crs="EPSG:32618",
            tile_id=tile_id,
        )
        with pytest.raises(ValueError, match="needs a tile_id that is in the Tiles"):
            objects.get_geometry_in_tile_coords(tiles)


def test_objects_find_their_tile_by_its_id():
    # Tile 7 has a row at each of two dates, and comes before tile 3 in the table.
    georefs = _two_zones()[1].df[Col.GEOREF]
    tiles = Tiles.build(
        georef=[georefs[0], georefs[0], georefs[2]],
        timestamp=[0, 1, 0],
        columns={Col.TILE_ID: [7, 7, 3]},
    )
    objects = Objects.build_from_pixels(
        tiles,
        geometry=[box(100, 100, 110, 110)] * 2,
        geom_kind=GeomKind.BOX,
        tile_id=[3, 7],
    )
    geometry = objects.get_geometry_in_tile_coords(tiles)
    assert _same(geometry[0], box(230010, 5039989, 230011, 5039990))  # tile 3, in zone 19
    assert _same(geometry[1], box(700010, 5039989, 700011, 5039990))  # tile 7, in zone 18


def test_a_tile_with_two_pixel_grids_has_no_pixels():
    # The same ground at two dates, at 0.1 m and at 0.2 m.
    tiles = Tiles.build(
        georef=[ZONE_18, resize_georef(ZONE_18, 1024, 1024)],
        timestamp=[0, 1],
        columns={Col.TILE_ID: [0, 0]},
    )
    kwargs = dict(geometry=[box(700010, 5039989, 700011, 5039990)], geom_kind=GeomKind.BOX)
    objects = Objects.build(**kwargs, crs="EPSG:32618", tile_id=0)
    # Its rows share their CRS: no pixel is needed.
    assert _same(objects.get_geometry_in_tile_coords(tiles)[0], objects.df.geometry[0])
    with pytest.raises(ValueError, match="The rows of tile 0 have different pixel grids"):
        objects.get_geometry_in_tile_coords(tiles, pixels=True)
    with pytest.raises(ValueError, match="The rows of tile 0 have different pixel grids"):
        Objects.build_from_pixels(tiles, **kwargs, tile_id=0)
    # With one of its rows, its pixels are those of that row.
    in_pixels = objects.get_geometry_in_tile_coords(tiles.select([1]), pixels=True)
    assert _same(in_pixels[0], box(50, 50, 55, 55))


def test_objects_and_tiles_both_have_a_crs_or_neither():
    _, tiles = _two_zones()
    in_pixels = Objects.build(geometry=[box(0, 0, 1, 1)], geom_kind=GeomKind.BOX, tile_id=0)
    in_crs = Objects.build(
        geometry=[box(0, 0, 1, 1)], geom_kind=GeomKind.BOX, crs="EPSG:32618", tile_id=0
    )
    plain = Tiles.build(georef=[{**ZONE_18, "crs": None}])
    for objects, on in ((in_pixels, tiles), (in_crs, plain)):
        with pytest.raises(ValueError, match="need their geometry in a CRS"):
            objects.get_geometry_in_tile_coords(on)


def test_tiles_of_a_raster_without_a_crs():
    # Without a CRS, an image's coordinates are its raster's own frame: here, its pixels.
    raster = make_georef(
        transform=[1, 0, 0, 0, 1, 0],
        crs=None,
        width=2048,
        height=2048,
        count=3,
        dtype="uint8",
    )
    tile = window_georef(raster, col_off=1024, row_off=512, width=1024, height=1024)
    tiles = Tiles.build(georef=[tile], source_path="no_crs.tif")
    objects = Objects.build_from_pixels(
        tiles,
        geometry=[box(100, 100, 110, 110)],
        geom_kind=GeomKind.BOX,
        tile_id=0,
    )
    assert not objects.has_crs and _same(objects.df.geometry[0], box(100, 100, 110, 110))
    in_raster = box(1124, 612, 1134, 622)
    assert _same(objects.get_geometry_in_tile_coords(tiles)[0], in_raster)


# =============================================================================
# The tile rows of each object
# =============================================================================


def _on_dated_tiles(timestamp):
    """Return (objects, tiles): objects with ``timestamp`` on tile 7, and tile 3, seen only in
    2024, then tile 7, seen in 2024 and 2025."""
    tiles = Tiles.build(
        georef=[ZONE_18] * 3,
        timestamp=[2024, 2024, 2025],
        columns={Col.TILE_ID: [3, 7, 7]},
    )
    objects = Objects.build(
        geometry=[box(700010, 5039989, 700011, 5039990)] * len(timestamp),
        geom_kind=GeomKind.BOX,
        crs="EPSG:32618",
        tile_id=7,
        columns={Col.TIMESTAMP: timestamp},
    )
    return objects, tiles


@pytest.mark.parametrize("timestamp", [[2025, ALL_DATES, 2024], ["2025", ALL_DATES, "2024"]])
def test_objects_are_on_the_rows_of_their_date(timestamp):
    # The tiles have numbers as dates: their text is the same date.
    objects, tiles = _on_dated_tiles(timestamp)
    matches = objects.match_tile_rows(tiles)
    assert list(matches[OBJECT_ROW]) == [0, 1, 1, 2]
    assert list(matches[TILE_ROW]) == [2, 1, 2, 1]


@pytest.mark.parametrize("timestamp", [None, 2024, ALL_DATES])
def test_a_date_can_be_missing_when_the_tiles_have_only_one(timestamp):
    objects, tiles = _on_dated_tiles([timestamp])
    matches = objects.match_tile_rows(tiles.select([0, 1]))
    assert list(matches[TILE_ROW]) == [1]


def test_a_missing_date_is_refused_when_the_tiles_have_several():
    objects, tiles = _on_dated_tiles([2024, None])
    with pytest.raises(ValueError, match="The tiles have several dates"):
        objects.check_dates(tiles)


def test_a_date_that_the_tile_doesn_t_have_is_refused():
    objects, tiles = _on_dated_tiles([2024, 1999])
    with pytest.raises(ValueError, match="a timestamp that none of their tile's rows has"):
        objects.check_dates(tiles)


# =============================================================================
# from_file
# =============================================================================


def test_boxes_from_a_geopackage(box_labels):
    boxes = Objects.from_file(box_labels)
    assert list(boxes.df[Col.OBJECT_ID]) == [0, 1, 2, 3]
    assert (boxes.df[Col.GEOM_KIND] == GeomKind.BOX).all()
    assert list(boxes.df["class"]) == [0, 0, 0, 0]  # every column of the file is kept
    assert boxes.df.crs == "EPSG:32618"
    assert boxes.df[Col.TILE_ID].isna().all()


def test_masks_from_a_geopackage(polygon_labels):
    masks = Objects.from_file(polygon_labels)
    assert (masks.df[Col.GEOM_KIND] == GeomKind.MASK).all()


def test_from_a_geojson(box_labels, tmp_path):
    path = tmp_path / "labels.geojson"
    gpd.read_file(box_labels).to_file(path, driver="GeoJSON")
    assert len(Objects.from_file(path)) == 4


def test_from_a_geodataframe():
    gdf = gpd.GeoDataFrame(
        {"geom": [box(0, 0, 10, 10), Point(5, 5)]},
        geometry="geom",
        crs="EPSG:32618",
    )
    objects = Objects.from_file(gdf)
    assert list(objects.df[Col.GEOM_KIND]) == [GeomKind.BOX, GeomKind.POINT]
    assert objects.df.geometry.name == Col.GEOMETRY
    assert list(gdf.columns) == ["geom"]  # the GeoDataFrame given is left as it was


def test_the_file_s_own_kinds_are_kept():
    gdf = gpd.GeoDataFrame({Col.GEOM_KIND: [GeomKind.MASK]}, geometry=[box(0, 0, 10, 10)])
    assert Objects.from_file(gdf).df[Col.GEOM_KIND][0] == GeomKind.MASK


def test_objects_on_a_single_raster(rgb_raster, box_labels):
    tiles = Tiles.from_paths(rgb_raster)  # the whole raster as one tile
    boxes = Objects.from_file(box_labels, tiles=tiles)
    assert list(boxes.df[Col.TILE_ID]) == [0, 0, 0, 0]
    # The first box, 10 to 30 m from the raster's bottom-left corner, in its 1 m pixels.
    in_pixels = boxes.get_geometry_in_tile_coords(tiles, pixels=True)
    assert _same(in_pixels[0], box(10, 226, 30, 246))


def test_objects_on_a_single_tile_with_two_rows(box_labels):
    # One tile seen at two dates: every object is on it, whatever its id.
    tiles = Tiles.build(
        georef=[ZONE_18, ZONE_18],
        timestamp=[0, 1],
        columns={Col.TILE_ID: [5, 5]},
    )
    boxes = Objects.from_file(box_labels, tiles=tiles)
    assert list(boxes.df[Col.TILE_ID]) == [5, 5, 5, 5]


def test_objects_on_several_rasters(rgb_raster, box_labels):
    tiles = Tiles.from_paths([rgb_raster, rgb_raster])  # two tiles
    with pytest.raises(ValueError, match="need a tile_id column to say which of the 2 tiles"):
        Objects.from_file(box_labels, tiles=tiles)
    gdf = gpd.read_file(box_labels)
    gdf[Col.TILE_ID] = [0, 1, 1, 0]
    boxes = Objects.from_file(gdf, tiles=tiles)
    assert list(boxes.df[Col.TILE_ID]) == [0, 1, 1, 0]
    gdf[Col.TILE_ID] = [0, 1, 2, 0]
    with pytest.raises(ValueError, match="needs a tile_id that is in the Tiles"):
        Objects.from_file(gdf, tiles=tiles)


UNSUPPORTED_GEOMETRIES = [LineString([(0, 0), (1, 1)]), None]


@pytest.mark.parametrize("geometry", UNSUPPORTED_GEOMETRIES)
def test_geometries_that_aren_t_objects(geometry):
    gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1), geometry])
    with pytest.raises(ValueError, match="Expected points or polygons"):
        Objects.from_file(gdf)


def test_an_empty_file(tmp_path):
    path = tmp_path / "empty.gpkg"
    gpd.GeoDataFrame({"class": []}, geometry=[], crs="EPSG:32618").to_file(path)
    assert len(Objects.from_file(path)) == 0


# =============================================================================
# from_imagery
# =============================================================================


def test_one_object_per_crop(tiles_dir):
    crops = Crops.from_image_dir(tiles_dir)
    objects = Objects.from_imagery(crops)
    assert (objects.df[Col.GEOM_KIND] == GeomKind.BOX).all()
    # Each is its crop's footprint, and has its crop but no tile.
    assert objects.df.crs == crops.df.crs
    assert all(_same(a, b) for a, b in zip(objects.df.geometry, crops.df.geometry))
    assert list(objects.df[Col.CROP_ID]) == [0, 1]
    assert objects.df[Col.TILE_ID].isna().all()
    # What the classifier needs.
    assert Need(Objects, columns=(Col.CROP_ID,)).check(objects.schema()) == []


def test_one_object_per_tile(tiles_dir):
    tiles = Tiles.from_image_dir(tiles_dir)
    objects = Objects.from_imagery(tiles)
    assert list(objects.df[Col.TILE_ID]) == [0, 1]
    assert Col.CROP_ID not in objects.df.columns
    in_pixels = objects.get_geometry_in_tile_coords(tiles, pixels=True)
    assert all(_same(g, box(0, 0, 128, 128)) for g in in_pixels)


def test_one_object_per_tile_of_a_raster_without_a_crs():
    # Each box is in its own tile's pixels, not in the raster's frame the tile's footprint is in.
    raster = make_georef(
        transform=[1, 0, 0, 0, 1, 0],
        crs=None,
        width=2048,
        height=2048,
        count=3,
        dtype="uint8",
    )
    tile = window_georef(raster, col_off=1024, row_off=512, width=256, height=128)
    tiles = Tiles.build(georef=[tile])
    objects = Objects.from_imagery(tiles)
    assert _same(objects.df.geometry[0], box(0, 0, 256, 128))
    assert _same(objects.get_geometry_in_tile_coords(tiles)[0], box(1024, 512, 1280, 640))


def test_one_object_per_image_of_nothing():
    assert len(Objects.from_imagery(Crops.build(georef=[]))) == 0


# =============================================================================
# select
# =============================================================================


def test_select_objects():
    boxes = _boxes()
    kept = boxes.select([2, 0])
    # The same objects, on the same tiles.
    assert list(kept.df[Col.OBJECT_ID]) == [2, 0]
    assert list(kept.df[Col.TILE_ID]) == [1, 0]
    assert list(kept.df[Col.DETECTOR_SCORE]) == [0.7, 0.9]
    assert kept.df.geometry[0].equals(boxes.df.geometry[2])


def test_selected_objects_keep_their_columns_step_after_step():
    kept = _boxes().select([2, 0], columns={Col.CROP_ID: [5, 6]}).select([1])
    # The same thing two steps later, with the score it was found with and its crop.
    assert list(kept.df[Col.OBJECT_ID]) == [0]
    assert list(kept.df[Col.DETECTOR_SCORE]) == [0.9]
    assert list(kept.df[Col.CROP_ID]) == [6]


def test_select_objects_with_new_columns():
    boxes = _boxes()
    trimmed = [box(0, 0, 5, 5), box(30, 30, 35, 35)]
    kept = boxes.select(
        [0, 2],
        columns={Col.AGGREGATOR_SCORE: [0.95, 0.6], Col.GEOMETRY: trimmed},
    )
    assert list(kept.df[Col.AGGREGATOR_SCORE]) == [0.95, 0.6]
    assert kept.df.geometry[1].equals(box(30, 30, 35, 35))
    assert Col.AGGREGATOR_SCORE not in boxes.df.columns  # left as they were
    assert boxes.df.geometry[0].equals(box(0, 0, 10, 10))


def test_select_objects_checks_them_like_build():
    boxes = _boxes()
    with pytest.raises(ValueError, match="Unknown geom_kind"):
        boxes.select([0], columns={Col.GEOM_KIND: "polygon"})
    with pytest.raises(ValueError, match="has 2 values for 1 rows"):
        boxes.select([0], columns={Col.SCORE: [0.1, 0.2]})
