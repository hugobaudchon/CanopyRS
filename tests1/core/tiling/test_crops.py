import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Point, Polygon, box

from canopyrs1.core.constants import Col, GeomKind, Modality
from canopyrs1.core.geometry.georef import window_georef
from canopyrs1.core.tables.imagery import Crops, Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.core.tiling.crops import object_crops
from canopyrs1.core.tiling.grid import grid_tiles

# rgb_raster: 256 x 256 pixels of 1 m, covering x and y from 0 to 256 in UTM 18N. Its top-left
# corner is at (0, 256), so the point (x, y) is at column x and row 256 - y.


# A box whose middle is at column 100.5 and row 155.5, away from whole pixels so that rounding
# can't move a crop by one.
BOX = box(90, 90, 111, 111)


def _on_source(raster, geometries, kind=GeomKind.BOX, **columns):
    """Return objects in CRS coordinates, found on ``raster`` as a source."""
    return Objects.build(
        geometry=geometries,
        geom_kind=kind,
        crs="EPSG:32618",
        parent_image_id=0,
        parent_imagery=Sources.from_paths(raster),
        columns=columns,
    )


def _squares(crops):
    """Return each crop's (left, top, size), in CRS coordinates and pixels."""
    return [(g["transform"][2], g["transform"][5], g["width"]) for g in crops.df[Col.GEOREF]]


# =============================================================================
# Where the crops are
# =============================================================================


def test_a_crop_of_a_fixed_size_is_centred_on_its_object(rgb_raster):
    objects = _on_source(rgb_raster, [BOX])
    crops, _ = object_crops(objects, tile_size=64)
    assert type(crops) is Crops and len(crops) == 1
    georef = crops.df[Col.GEOREF][0]
    # 64 pixels from column 68 and row 123: x from 68, y down from 133.
    assert georef["transform"] == [1.0, 0.0, 68.0, 0.0, -1.0, 133.0]
    assert (georef["width"], georef["height"]) == (64, 64)
    assert georef["crs"] == "EPSG:32618" and georef["count"] == 3
    assert crops.df.geometry[0].equals(box(68, 69, 132, 133))


def test_a_crop_starts_on_a_whole_pixel(rgb_raster):
    # 65 pixels around column 100.5 would start at column 68.0: 67.75 here, so at column 67.
    objects = _on_source(rgb_raster, [box(90, 90, 110.5, 110.5)])  # column 100.25, row 155.75
    crops, _ = object_crops(objects, tile_size=65)
    assert _squares(crops) == [(67, 133, 65)]


def test_a_crop_can_reach_past_the_edges_of_its_file(rgb_raster):
    objects = _on_source(rgb_raster, [box(0, 245, 11, 256)])  # in the top-left corner
    crops, _ = object_crops(objects, tile_size=64)
    assert _squares(crops) == [(-27, 283, 64)]


def test_a_crop_of_a_variable_size_fits_its_object(rgb_raster):
    objects = _on_source(rgb_raster, [box(90, 90, 110.5, 110.5), box(40, 40, 100.5, 80.5)])
    crops, _ = object_crops(objects, tile_size=None, variable_size=True, pixel_buffer=5)
    # 20.5 pixels wide and 5 on each side, in whole pixels: 30. Then 60.5 pixels wide, its
    # longest side, and 5 on each side: 70.
    assert _squares(crops) == [(85, 116, 30), (35, 96, 70)]


def test_a_variable_size_stays_between_its_limits(rgb_raster):
    objects = _on_source(rgb_raster, [box(90, 90, 110.5, 110.5)])  # 30 pixels with its buffer
    capped, _ = object_crops(objects, tile_size=24, variable_size=True)
    raised, _ = object_crops(objects, tile_size=None, variable_size=True, min_tile_size=50)
    assert _squares(capped) == [(88, 113, 24)]
    assert _squares(raised) == [(75, 126, 50)]


def test_a_crop_is_centred_on_its_object_s_largest_part(rgb_raster):
    two_parts = MultiPolygon([box(10, 10, 12, 12), BOX])
    crops, _ = object_crops(_on_source(rgb_raster, [two_parts], GeomKind.MASK), tile_size=64)
    assert _squares(crops) == [(68, 133, 64)]


def test_crops_around_points(rgb_raster):
    points = _on_source(rgb_raster, [Point(100.5, 100.5)], GeomKind.POINT)
    fixed, _ = object_crops(points, tile_size=64)
    fitted, _ = object_crops(points, tile_size=None, variable_size=True, pixel_buffer=8)
    assert _squares(fixed) == [(68, 133, 64)]
    assert _squares(fitted) == [(92, 109, 16)]  # only the buffer, on each side


def test_a_ground_resolution(rgb_raster):
    # At 2 m, the middle of the object is at column 50.25 and row 77.75: 32 pixels from column
    # 34 and row 61.
    objects = _on_source(rgb_raster, [BOX])
    crops, _ = object_crops(objects, tile_size=32, ground_resolution=2.0)
    georef = crops.df[Col.GEOREF][0]
    assert georef["transform"] == pytest.approx([2.0, 0.0, 68.0, 0.0, -2.0, 134.0])
    assert (georef["width"], georef["height"]) == (32, 32)


def test_a_scale_factor(rgb_raster):
    objects = _on_source(rgb_raster, [BOX])
    crops, _ = object_crops(objects, tile_size=32, scale_factor=0.5)
    assert crops.df[Col.GEOREF][0]["transform"] == pytest.approx([2.0, 0.0, 68.0, 0.0, -2.0, 134.0])


def test_objects_in_lat_lon_on_a_source_in_lat_lon(unprojected_raster):
    # The raster's top-left corner is at 73.6 W, 45.5 N, with pixels of 1e-5 degrees.
    sources = Sources.from_paths(unprojected_raster)
    lon, lat = -73.6 + 100.5e-5, 45.5 - 100.5e-5  # column 100.5, row 100.5
    objects = Objects.build(
        geometry=[box(lon - 1e-4, lat - 1e-4, lon + 1e-4, lat + 1e-4)],
        geom_kind=GeomKind.BOX,
        crs="EPSG:4326",
        parent_image_id=0,
        parent_imagery=sources,
    )
    crops, _ = object_crops(objects, tile_size=64)
    georef = crops.df[Col.GEOREF][0]
    assert georef["crs"] == "EPSG:4326"
    assert georef["transform"][2] == pytest.approx(-73.6 + 68e-5)
    assert georef["transform"][5] == pytest.approx(45.5 - 68e-5)
    # At a ground resolution, the crops are in the UTM zone the raster is moved to.
    in_metres, _ = object_crops(objects, tile_size=64, ground_resolution=1.0)
    assert in_metres.df[Col.GEOREF][0]["crs"] == "EPSG:32618"
    middle = objects.df.geometry.to_crs("EPSG:32618").centroid[0]
    assert in_metres.df.geometry[0].contains(middle)


# =============================================================================
# The links of the crops and of the objects
# =============================================================================


def test_crops_of_objects_on_a_source(rgb_raster):
    objects = _on_source(rgb_raster, [box(90, 90, 110, 110), box(150, 150, 170, 170)])
    crops, cropped_objects = object_crops(objects, tile_size=64)
    # Each crop is a window of the source the object is on.
    assert crops.parent_imagery is objects.parent_imagery
    assert list(crops.df[Col.PARENT_IMAGE_ID]) == [0, 0]
    assert crops.df[Col.PATH].isna().all()
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster)] * 2
    assert list(crops.get_disk_paths()) == [str(rgb_raster)] * 2
    assert list(crops.df[Col.MODALITY]) == [Modality.RGB] * 2
    assert list(crops.df[Col.BANDS]) == [[1, 2, 3]] * 2
    # The objects are still on their source, each with its crop and the object it came from.
    assert cropped_objects.parent_imagery is objects.parent_imagery
    assert list(cropped_objects.df[Col.PARENT_IMAGE_ID]) == [0, 0]
    assert cropped_objects.crops is crops and list(cropped_objects.df[Col.CROP_ID]) == [0, 1]
    assert cropped_objects.parent_objects is objects
    assert list(cropped_objects.df[Col.PARENT_OBJECT_ID]) == [0, 1]
    # They keep their geometry.
    assert cropped_objects.has_crs
    assert cropped_objects.df.geometry[0].equals(box(90, 90, 110, 110))


def test_crops_of_objects_on_lazy_tiles(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    tiles = grid_tiles(sources, tile_size=128)  # tile 3: x from 128, y down from 128
    detections = Objects.build(
        geometry=[box(10, 10, 31, 31)],  # in tile 3's pixels: columns and rows 138 to 159
        geom_kind=GeomKind.BOX,
        parent_image_id=3,
        parent_imagery=tiles,
        columns={Col.DETECTOR_SCORE: [0.9]},
    )
    crops, cropped_objects = object_crops(detections, tile_size=32)
    # The crop is around the object, in the source's pixels: 32 from column and row 132.
    assert _squares(crops) == [(132, 124, 32)]
    # Its parent is the tile, and it is read from the source.
    assert crops.parent_imagery is tiles and list(crops.df[Col.PARENT_IMAGE_ID]) == [3]
    assert list(crops.get_ancestor_ids([0], Tiles)) == [3]
    assert list(crops.get_ancestor_ids([0], Sources)) == [0]
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster)]
    assert list(crops.get_disk_paths()) == [str(rgb_raster)]
    # The object stays on its tile, in the tile's pixels, with its score and its crop.
    assert cropped_objects.parent_imagery is tiles
    assert list(cropped_objects.df[Col.PARENT_IMAGE_ID]) == [3]
    assert not cropped_objects.has_crs
    assert cropped_objects.df.geometry[0].equals(box(10, 10, 31, 31))
    assert list(cropped_objects.df[Col.CROP_ID]) == [0]
    assert list(cropped_objects.get_column(Col.DETECTOR_SCORE)) == [0.9]


def test_a_crop_of_an_object_on_a_tile_saved_to_disk_is_read_from_the_source(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    source = sources.df[Col.GEOREF][0]
    tiles = Tiles.build(
        georef=[window_georef(source, col_off=128, row_off=128, width=128, height=128)],
        path="tile_3.tif",  # never opened
        source_path=str(rgb_raster),
        parent_image_id=0,
        parent_imagery=sources,
    )
    detections = Objects.build(
        geometry=[box(110, 110, 127, 127)],  # near the tile's bottom-right corner
        geom_kind=GeomKind.BOX,
        parent_image_id=0,
        parent_imagery=tiles,
    )
    crops, _ = object_crops(detections, tile_size=64)
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster)]  # not tile_3.tif
    assert list(crops.get_disk_paths()) == [str(rgb_raster)]
    assert _squares(crops) == [(214, 42, 64)]  # reaches past the tile, and past the source


def test_crops_of_objects_on_tiles_without_a_source(tiles_dir):
    # tile_1.tif is the top-right quarter: x from 128, y down from 256.
    tiles = Tiles.from_image_dir(tiles_dir)
    detections = Objects.build(
        geometry=[box(100, 100, 121, 121), box(10, 10, 21, 21)],
        geom_kind=GeomKind.BOX,
        parent_image_id=[1, 0],
        parent_imagery=tiles,
    )
    crops, cropped_objects = object_crops(detections, tile_size=64)
    # Each crop is read from its object's tile, past the tile's edges where it reaches them.
    assert list(crops.df[Col.SOURCE_PATH]) == list(tiles.df[Col.PATH][[1, 0]])
    assert [path.rsplit("/", 1)[-1] for path in crops.get_disk_paths()] == [
        "tile_1.tif",
        "tile_0.tif",
    ]
    assert _squares(crops) == [(206, 178, 64), (-17, 273, 64)]
    assert list(crops.df[Col.PARENT_IMAGE_ID]) == [1, 0]
    # The objects stay on their tiles, in the tiles' pixels.
    assert list(cropped_objects.df[Col.PARENT_IMAGE_ID]) == [1, 0]
    assert cropped_objects.df.geometry[0].equals(box(100, 100, 121, 121))
    assert cropped_objects.df.geometry[1].equals(box(10, 10, 21, 21))


def test_crops_of_objects_at_two_dates_keep_the_objects_order(rgb_raster, tmp_path):
    later = tmp_path / "later.tif"
    with rasterio.open(
        later,
        "w",
        driver="GTiff",
        width=256,
        height=256,
        count=3,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(0, 256, 1, 1),
    ) as dst:
        dst.write(np.ones((3, 256, 256), dtype=np.uint8))
    sources = Sources.from_paths([rgb_raster, later], timestamp=[2024, 2025])
    crowns = Objects.build(
        geometry=[box(90, 90, 110, 110), box(150, 150, 170, 170), box(92, 92, 112, 112)],
        geom_kind=GeomKind.BOX,
        crs="EPSG:32618",
        parent_image_id=[1, 0, 0],
        parent_imagery=sources,
        columns={Col.INSTANCE_ID: [7, 9, 7]},  # the first and last are the same crown
    )
    crops, cropped_objects = object_crops(crowns, tile_size=64)
    assert list(crops.df[Col.PARENT_IMAGE_ID]) == [1, 0, 0]
    assert list(crops.df[Col.TIMESTAMP]) == [2025, 2024, 2024]
    assert list(crops.get_disk_paths()) == [str(later), str(rgb_raster), str(rgb_raster)]
    # The crops of one crown share its instance_id.
    assert list(crops.df[Col.INSTANCE_ID]) == [7, 9, 7]
    # Each crown stays on the source of its date, with its crop.
    assert list(cropped_objects.df[Col.PARENT_IMAGE_ID]) == [1, 0, 0]
    assert list(cropped_objects.df[Col.CROP_ID]) == [0, 1, 2]


def test_crops_get_their_object_s_number_without_an_instance_id(rgb_raster):
    objects = _on_source(rgb_raster, [box(90, 90, 110, 110), box(150, 150, 170, 170)])
    crops, _ = object_crops(objects, tile_size=64)
    assert list(crops.df[Col.INSTANCE_ID]) == [0, 1]


# =============================================================================
# Objects outside their file
# =============================================================================

OUTSIDE = [
    box(90, 90, 110, 110),  # fully inside
    box(-15, 100, 5, 120),  # a quarter inside
    box(-10, 100, 10, 120),  # half inside
]


def test_no_object_is_left_out_by_default(rgb_raster):
    crops, cropped_objects = object_crops(_on_source(rgb_raster, OUTSIDE), tile_size=64)
    assert len(crops) == len(cropped_objects) == 3


def test_objects_too_far_outside_their_file_are_left_out(rgb_raster):
    objects = _on_source(rgb_raster, OUTSIDE)
    crops, cropped_objects = object_crops(objects, tile_size=64, min_intersection_ratio=0.5)
    assert len(crops) == len(cropped_objects) == 2
    # The objects kept point to their crops, and to the objects they came from.
    assert list(cropped_objects.df[Col.PARENT_OBJECT_ID]) == [0, 2]
    assert list(cropped_objects.df[Col.CROP_ID]) == [0, 1]
    assert list(crops.df[Col.INSTANCE_ID]) == [0, 2]


def test_a_point_is_never_left_out(rgb_raster):
    points = _on_source(rgb_raster, [Point(-50, 100)], GeomKind.POINT)
    crops, _ = object_crops(points, tile_size=64, min_intersection_ratio=1.0)
    assert len(crops) == 1


# =============================================================================
# Nothing to crop, and what can't be cropped
# =============================================================================


def test_no_objects(rgb_raster):
    crops, cropped_objects = object_crops(_on_source(rgb_raster, []), tile_size=64)
    assert type(crops) is Crops and len(crops) == 0 and len(cropped_objects) == 0
    assert cropped_objects.crops is crops


BAD_SIZES = [
    dict(tile_size=None),
    dict(tile_size=0),
    dict(tile_size=0, variable_size=True),
    dict(tile_size=None, variable_size=True, min_tile_size=0),
    dict(tile_size=None, variable_size=True, pixel_buffer=-1),
]


@pytest.mark.parametrize("sizes", BAD_SIZES)
def test_sizes_that_can_t_be(sizes, rgb_raster):
    with pytest.raises(ValueError, match="need a tile_size"):
        object_crops(_on_source(rgb_raster, [box(90, 90, 110, 110)]), **sizes)


def test_objects_without_an_image():
    objects = Objects.build(geometry=[box(0, 0, 1, 1)], geom_kind=GeomKind.BOX)
    with pytest.raises(ValueError, match="Every object needs its image"):
        object_crops(objects, tile_size=64)


def test_objects_on_images_without_a_file_or_a_source_file(rgb_raster):
    source = Sources.from_paths(rgb_raster).df[Col.GEOREF][0]
    windows = Tiles.build(georef=[source])  # no path, no source_path
    objects = Objects.build(
        geometry=[box(0, 0, 1, 1)],
        geom_kind=GeomKind.BOX,
        parent_image_id=0,
        parent_imagery=windows,
    )
    with pytest.raises(ValueError, match="neither a file nor a source file"):
        object_crops(objects, tile_size=64)


def test_an_object_with_an_empty_geometry(rgb_raster):
    with pytest.raises(ValueError, match="empty geometry"):
        object_crops(_on_source(rgb_raster, [Polygon()], GeomKind.MASK), tile_size=64)


def test_a_ground_resolution_and_a_scale_factor(rgb_raster):
    objects = _on_source(rgb_raster, [box(90, 90, 110, 110)])
    with pytest.raises(ValueError, match="not both"):
        object_crops(objects, tile_size=64, ground_resolution=2.0, scale_factor=0.5)
