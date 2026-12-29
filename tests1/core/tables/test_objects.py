import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.geometry.georef import make_georef, window_georef
from canopyrs1.core.tables.contracts import Need
from canopyrs1.core.tables.imagery import Crops, Sources, Tiles
from canopyrs1.core.tables.objects import Objects


def _tiles(n=2):
    return Tiles.build(georef=[ZONE_18] * n)


def _crops(n=3):
    return Crops.build(georef=[ZONE_18] * n)


def _boxes_on_tiles():
    """Return (tiles, boxes): three boxes found on two tiles, with their detector score."""
    tiles = _tiles()
    boxes = Objects.build(
        geometry=[box(0, 0, 10, 10), box(5, 5, 20, 20), box(30, 30, 40, 40)],
        geom_kind=GeomKind.BOX,
        tile_id=[0, 0, 1],
        tiles=tiles,
        columns={Col.DETECTOR_SCORE: [0.9, 0.8, 0.7]},
    )
    return tiles, boxes


def test_build():
    tiles, boxes = _boxes_on_tiles()
    assert list(boxes.df[Col.OBJECT_ID]) == [0, 1, 2]
    assert list(boxes.df[Col.TILE_ID]) == [0, 0, 1]
    assert (boxes.df[Col.GEOM_KIND] == GeomKind.BOX).all()
    assert boxes.tiles is tiles
    assert not boxes.has_crs


def test_build_nothing():
    empty = Objects.build(geometry=[], geom_kind=GeomKind.BOX)
    assert len(empty) == 0
    assert {Col.OBJECT_ID, Col.TILE_ID} <= set(empty.df.columns)


def test_an_unknown_geom_kind():
    with pytest.raises(ValueError, match="Unknown geom_kind \\['polygon'\\]"):
        Objects.build(geometry=[box(0, 0, 1, 1)], geom_kind="polygon")


# =============================================================================
# get_geometry_in_tile_coords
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
    """One 10 px box at pixel (100, 100) of each tile, in the tile's pixel coordinates, listed
    with the tiles of both orthos interleaved."""
    return Objects.build(
        geometry=[box(100, 100, 110, 110)] * 4,
        geom_kind=GeomKind.BOX,
        tile_id=[0, 2, 1, 3],
        tiles=tiles,
    )


def test_pixel_objects_into_their_image_s_crs():
    _, tiles = _two_zones()
    geometry = _detections(tiles).get_geometry_in_tile_coords()
    assert geometry.crs is None  # the images are in two CRSs
    # Pixel (100, 100) is 10 m right of and below each tile's top-left corner; tile 1 (row 2)
    # starts 102.4 m right of its ortho's.
    assert _same(geometry[0], box(700010, 5039989, 700011, 5039990))
    assert _same(geometry[1], box(230010, 5039989, 230011, 5039990))
    assert _same(geometry[2], box(700112.4, 5039989, 700113.4, 5039990))


def test_pixel_objects_in_pixels_are_unchanged():
    _, tiles = _two_zones()
    geometry = _detections(tiles).get_geometry_in_tile_coords(pixels=True)
    assert all(_same(g, box(100, 100, 110, 110)) for g in geometry)


def test_crs_objects_into_their_image_s_crs_and_pixels():
    _, tiles = _two_zones()
    in_images = _detections(tiles).get_geometry_in_tile_coords()
    # The same boxes in one CRS for the whole table, zone 18N: the zone 19N ones are reprojected.
    zone_19 = gpd.GeoSeries(in_images[[1, 3]].to_list(), crs="EPSG:32619").to_crs("EPSG:32618")
    moved = [*in_images[[0, 2]], *zone_19]
    in_zone_18 = Objects.build(
        geometry=moved,
        geom_kind=GeomKind.BOX,
        crs="EPSG:32618",
        tile_id=[0, 1, 2, 3],
        tiles=tiles,
    )
    back = in_zone_18.get_geometry_in_tile_coords()
    for got, expected in zip(back, in_images[[0, 2, 1, 3]]):
        assert _same(got, expected)
    for got in in_zone_18.get_geometry_in_tile_coords(pixels=True):
        assert _same(got, box(100, 100, 110, 110))


def test_objects_without_an_image():
    _, tiles = _two_zones()
    lone = Objects.build(geometry=[Point(0, 0)], geom_kind=GeomKind.POINT)
    missing = Objects.build(
        geometry=[Point(0, 0)] * 2,
        geom_kind=GeomKind.POINT,
        tile_id=[0, None],
        tiles=tiles,
    )
    for objects in (lone, missing):
        with pytest.raises(ValueError, match="Every object needs its tile"):
            objects.get_geometry_in_tile_coords()


def test_objects_find_their_tile_by_its_id():
    # Tile 7 has a row on each of two sources, and comes before tile 3 in the table.
    georefs = _two_zones()[1].df[Col.GEOREF]
    tiles = Tiles.build(
        georef=[georefs[0], georefs[0], georefs[2]],
        columns={Col.TILE_ID: [7, 7, 3]},
    )
    objects = Objects.build(
        geometry=[box(100, 100, 110, 110)] * 2,
        geom_kind=GeomKind.BOX,
        tile_id=[3, 7],
        tiles=tiles,
    )
    geometry = objects.get_geometry_in_tile_coords()
    assert _same(geometry[0], box(230010, 5039989, 230011, 5039990))  # tile 3, in zone 19
    assert _same(geometry[1], box(700010, 5039989, 700011, 5039990))  # tile 7, in zone 18
    # Row 0 exists, tile 0 doesn't.
    with pytest.raises(ValueError, match="Objects.tile_id has ids outside its parent Tiles"):
        Objects.build(geometry=[box(0, 0, 1, 1)], geom_kind=GeomKind.BOX, tile_id=0, tiles=tiles)


def test_objects_are_on_tiles_only(rgb_raster, box_labels):
    with pytest.raises(ValueError, match="Objects are on tiles: got a Sources table"):
        Objects.from_file(box_labels, tiles=Sources.from_paths(rgb_raster))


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
    objects = Objects.build(
        geometry=[box(100, 100, 110, 110)],
        geom_kind=GeomKind.BOX,
        tile_id=0,
        tiles=tiles,
    )
    in_raster = box(1124, 612, 1134, 622)
    assert _same(objects.get_geometry_in_tile_coords()[0], in_raster)


# =============================================================================
# from_file
# =============================================================================


def test_boxes_from_a_geopackage(box_labels):
    boxes = Objects.from_file(box_labels)
    assert list(boxes.df[Col.OBJECT_ID]) == [0, 1, 2, 3]
    assert (boxes.df[Col.GEOM_KIND] == GeomKind.BOX).all()
    assert list(boxes.df["class"]) == [0, 0, 0, 0]  # every column of the file is kept
    assert boxes.df.crs == "EPSG:32618"
    assert boxes.tiles is None and boxes.df[Col.TILE_ID].isna().all()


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
    assert boxes.tiles is tiles
    assert list(boxes.df[Col.TILE_ID]) == [0, 0, 0, 0]
    # The first box, 10 to 30 m from the raster's bottom-left corner, in its 1 m pixels.
    in_pixels = boxes.get_geometry_in_tile_coords(pixels=True)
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
    with pytest.raises(ValueError, match="ids outside its parent Tiles"):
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
    assert not objects.has_crs
    assert all(_same(g, box(0, 0, 128, 128)) for g in objects.df.geometry)
    # Each has its crop, and no tile.
    assert objects.crops is crops and list(objects.df[Col.CROP_ID]) == [0, 1]
    assert objects.tiles is None and objects.df[Col.TILE_ID].isna().all()
    # What the classifier needs.
    assert Need(Objects, columns=(Col.CROP_ID,)).check(objects.schema()) == []


def test_one_object_per_tile(tiles_dir):
    tiles = Tiles.from_image_dir(tiles_dir)
    objects = Objects.from_imagery(tiles)
    assert objects.tiles is tiles and list(objects.df[Col.TILE_ID]) == [0, 1]
    assert objects.crops is None and Col.CROP_ID not in objects.df.columns
    # In their tiles' CRS, each object is its tile's footprint.
    for got, footprint in zip(objects.get_geometry_in_tile_coords(), tiles.df.geometry):
        assert _same(got, footprint)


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
    assert _same(objects.get_geometry_in_tile_coords()[0], box(1024, 512, 1280, 640))


def test_one_object_per_image_of_nothing():
    assert len(Objects.from_imagery(Crops.build(georef=[]))) == 0


# =============================================================================
# select
# =============================================================================


def test_select_objects():
    tiles, boxes = _boxes_on_tiles()
    kept = boxes.select([2, 0])
    assert list(kept.df[Col.OBJECT_ID]) == [0, 1]
    # On the same images.
    assert kept.tiles is tiles and list(kept.df[Col.TILE_ID]) == [1, 0]
    assert list(kept.df[Col.DETECTOR_SCORE]) == [0.7, 0.9]
    assert kept.df.geometry[0].equals(boxes.df.geometry[2])


def test_selected_objects_keep_their_columns_step_after_step():
    _, boxes = _boxes_on_tiles()
    detections = boxes.select([0, 1, 2], columns={Col.INSTANCE_ID: [7, 8, 9]})
    kept = detections.select([2, 0]).select([1])
    # The same thing two steps later, with the score it was found with.
    assert list(kept.df[Col.INSTANCE_ID]) == [7]
    assert list(kept.df[Col.DETECTOR_SCORE]) == [0.9]


def test_select_objects_with_new_columns():
    _, boxes = _boxes_on_tiles()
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
    _, boxes = _boxes_on_tiles()
    with pytest.raises(ValueError, match="Unknown geom_kind"):
        boxes.select([0], columns={Col.GEOM_KIND: "polygon"})
    with pytest.raises(ValueError, match="has 2 values for 1 rows"):
        boxes.select([0], columns={Col.SCORE: [0.1, 0.2]})


def test_select_objects_onto_other_tiles():
    tiles, boxes = _boxes_on_tiles()
    others = _tiles(3)
    moved = boxes.select([0, 1, 2], tile_id=[2, 0, 1], tiles=others)
    assert moved.tiles is others
    assert list(moved.df[Col.TILE_ID]) == [2, 0, 1]
    assert list(moved.df[Col.DETECTOR_SCORE]) == [0.9, 0.8, 0.7]
    # The new ids are checked against the new tiles.
    with pytest.raises(ValueError, match="tile_id has ids outside its parent Tiles"):
        boxes.select([0], tile_id=[5], tiles=others)
    # Onto another tile of the same table.
    assert boxes.select([0], tile_id=1).tiles is tiles


def test_select_objects_found_in_a_part_of_their_tiles():
    tiles, boxes = _boxes_on_tiles()
    last = tiles.select([1])  # tile 1 alone
    kept = boxes.select([2], tiles=last)
    assert kept.tiles is last and list(kept.df[Col.TILE_ID]) == [1]  # the same tile
    with pytest.raises(ValueError, match="tile_id has ids outside its parent Tiles"):
        boxes.select([0], tiles=last)  # its tile isn't there


def test_select_pixel_objects_onto_images_with_another_georef():
    # Objects in pixel coordinates are relative to their image: moved as they are onto a window
    # 50 px to the right, they land 50 px further right on the ground. The caller has to give their
    # geometry in the new images' pixels, or keep them in a CRS.
    tile = _raster("EPSG:32618", 700000)
    window = window_georef(tile, col_off=500, row_off=0, width=1000, height=1000)
    tiles = Tiles.build(georef=[tile])
    windows = Tiles.build(georef=[window])
    boxes = Objects.build(
        geometry=[box(600, 10, 610, 20)],
        geom_kind=GeomKind.BOX,
        tile_id=0,
        tiles=tiles,
    )
    moved_as_is = boxes.select([0], tile_id=0, tiles=windows)
    before = boxes.get_geometry_in_tile_coords()[0]
    after = moved_as_is.get_geometry_in_tile_coords()[0]
    assert after.bounds[0] - before.bounds[0] == pytest.approx(50)  # 500 px of 0.1 m
    # Given in the window's pixels, it stays where it was.
    in_window = boxes.select(
        [0],
        columns={Col.GEOMETRY: [box(100, 10, 110, 20)]},
        tile_id=0,
        tiles=windows,
    )
    assert _same(in_window.get_geometry_in_tile_coords()[0], before)


# =============================================================================
# crops
# =============================================================================


def _boxes_with_crops():
    """Return (tiles, crops, boxes): three boxes found on two tiles, each with its own crop."""
    tiles, crops = _tiles(), _crops()
    boxes = Objects.build(
        geometry=[box(0, 0, 10, 10), box(5, 5, 20, 20), box(30, 30, 40, 40)],
        geom_kind=GeomKind.BOX,
        tile_id=[0, 0, 1],
        tiles=tiles,
        crop_id=[2, 0, 1],
        crops=crops,
    )
    return tiles, crops, boxes


def test_objects_with_crops_stay_on_their_images():
    tiles, crops, boxes = _boxes_with_crops()
    assert boxes.crops is crops and list(boxes.df[Col.CROP_ID]) == [2, 0, 1]
    assert boxes.tiles is tiles and list(boxes.df[Col.TILE_ID]) == [0, 0, 1]


def test_objects_have_no_crops_until_some_are_cut():
    _, boxes = _boxes_on_tiles()
    assert boxes.crops is None and not boxes.has_column(Col.CROP_ID)


def test_a_crop_id_outside_the_crops():
    with pytest.raises(ValueError, match="Objects.crop_id has ids outside its parent Crops"):
        Objects.build(
            geometry=[box(0, 0, 1, 1)],
            geom_kind=GeomKind.BOX,
            crop_id=[3],
            crops=_crops(),
        )


def test_crops_need_both_their_ids_and_their_table():
    _, boxes = _boxes_on_tiles()
    for given in ({"crop_id": [0]}, {"crops": _crops()}):
        with pytest.raises(ValueError, match="Give both crop_id and crops, or neither"):
            Objects.build(geometry=[box(0, 0, 1, 1)], geom_kind=GeomKind.BOX, **given)
        with pytest.raises(ValueError, match="Give both crop_id and crops, or neither"):
            boxes.select([0], **given)


def test_selected_objects_keep_their_crops():
    tiles, crops, boxes = _boxes_with_crops()
    kept = boxes.select([2, 0])
    assert kept.crops is crops and list(kept.df[Col.CROP_ID]) == [1, 2]
    assert kept.tiles is tiles and list(kept.df[Col.TILE_ID]) == [1, 0]


def test_select_objects_with_their_crops():
    tiles, boxes = _boxes_on_tiles()
    crops = _crops()
    cropped = boxes.select([0, 1, 2], crop_id=[2, 0, 1], crops=crops)
    assert cropped.crops is crops and list(cropped.df[Col.CROP_ID]) == [2, 0, 1]
    # Still on the tiles they were found on.
    assert cropped.tiles is tiles and list(cropped.df[Col.TILE_ID]) == [0, 0, 1]
    assert Col.CROP_ID not in boxes.df.columns  # left as they were
    # The new ids are checked against the crops.
    with pytest.raises(ValueError, match="crop_id has ids outside its parent Crops"):
        boxes.select([0], crop_id=[5], crops=crops)
