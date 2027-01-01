import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Point, Polygon, box

from canopyrs1.core.constants import ALL_DATES, Col, GeomKind, Modality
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
    """Return (objects, tiles): objects in CRS coordinates, on ``raster`` as one tile."""
    objects = Objects.build(
        geometry=geometries,
        geom_kind=kind,
        crs="EPSG:32618",
        tile_id=0,
        columns=columns,
    )
    return objects, Tiles.from_paths(raster)


def _raster(path, gsd):
    """Write a raster over the same ground as rgb_raster, in pixels of ``gsd`` metres, and return
    its path."""
    size = int(256 / gsd)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=3,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(0, 256, gsd, gsd),
    ) as dst:
        dst.write(np.ones((3, size, size), dtype=np.uint8))
    return path


def _squares(crops):
    """Return each crop's (left, top, size), in CRS coordinates and pixels."""
    return [(g["transform"][2], g["transform"][5], g["width"]) for g in crops.df[Col.GEOREF]]


# =============================================================================
# Where the crops are
# =============================================================================


def test_a_crop_of_a_fixed_size_is_centred_on_its_object(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [BOX])
    crops, _ = object_crops(objects, tiles, tile_size=64)
    assert type(crops) is Crops and len(crops) == 1
    georef = crops.df[Col.GEOREF][0]
    # 64 pixels from column 68 and row 123: x from 68, y down from 133.
    assert georef["transform"] == [1.0, 0.0, 68.0, 0.0, -1.0, 133.0]
    assert (georef["width"], georef["height"]) == (64, 64)
    assert georef["crs"] == "EPSG:32618" and georef["count"] == 3
    assert crops.df.geometry[0].equals(box(68, 69, 132, 133))


def test_a_crop_starts_on_a_whole_pixel(rgb_raster):
    # 65 pixels around column 100.5 would start at column 68.0: 67.75 here, so at column 67.
    objects, tiles = _on_source(rgb_raster, [box(90, 90, 110.5, 110.5)])  # at 100.25, 155.75
    crops, _ = object_crops(objects, tiles, tile_size=65)
    assert _squares(crops) == [(67, 133, 65)]


def test_a_crop_can_reach_past_the_edges_of_its_file(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [box(0, 245, 11, 256)])  # in the top-left corner
    crops, _ = object_crops(objects, tiles, tile_size=64)
    assert _squares(crops) == [(-27, 283, 64)]


def test_a_crop_of_a_variable_size_fits_its_object(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [box(90, 90, 110.5, 110.5), box(40, 40, 100.5, 80.5)])
    crops, _ = object_crops(objects, tiles, tile_size=None, variable_size=True, pixel_buffer=5)
    # 20.5 pixels wide and 5 on each side, in whole pixels: 30. Then 60.5 pixels wide, its
    # longest side, and 5 on each side: 70.
    assert _squares(crops) == [(85, 116, 30), (35, 96, 70)]


def test_a_variable_size_stays_between_its_limits(rgb_raster):
    # 30 pixels with its buffer.
    objects, tiles = _on_source(rgb_raster, [box(90, 90, 110.5, 110.5)])
    capped, _ = object_crops(objects, tiles, tile_size=24, variable_size=True)
    raised, _ = object_crops(objects, tiles, tile_size=None, variable_size=True, min_tile_size=50)
    assert _squares(capped) == [(88, 113, 24)]
    assert _squares(raised) == [(75, 126, 50)]


def test_a_crop_is_centred_on_its_object_s_largest_part(rgb_raster):
    two_parts = MultiPolygon([box(10, 10, 12, 12), BOX])
    crops, _ = object_crops(*_on_source(rgb_raster, [two_parts], GeomKind.MASK), tile_size=64)
    assert _squares(crops) == [(68, 133, 64)]


def test_crops_around_points(rgb_raster):
    points, tiles = _on_source(rgb_raster, [Point(100.5, 100.5)], GeomKind.POINT)
    fixed, _ = object_crops(points, tiles, tile_size=64)
    fitted, _ = object_crops(points, tiles, tile_size=None, variable_size=True, pixel_buffer=8)
    assert _squares(fixed) == [(68, 133, 64)]
    assert _squares(fitted) == [(92, 109, 16)]  # only the buffer, on each side


def test_a_ground_resolution(rgb_raster):
    # At 2 m, the middle of the object is at column 50.25 and row 77.75: 32 pixels from column
    # 34 and row 61.
    objects, tiles = _on_source(rgb_raster, [BOX])
    crops, _ = object_crops(objects, tiles, tile_size=32, ground_resolution=2.0)
    georef = crops.df[Col.GEOREF][0]
    assert georef["transform"] == pytest.approx([2.0, 0.0, 68.0, 0.0, -2.0, 134.0])
    assert (georef["width"], georef["height"]) == (32, 32)


def test_a_scale_factor(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [BOX])
    crops, _ = object_crops(objects, tiles, tile_size=32, scale_factor=0.5)
    assert crops.df[Col.GEOREF][0]["transform"] == pytest.approx([2.0, 0.0, 68.0, 0.0, -2.0, 134.0])


@pytest.mark.parametrize(
    "settings",
    [{}, {"ground_resolution": 2.0}, {"scale_factor": 0.5}],
)
def test_crops_keep_the_resolution_they_were_cut_at_as_tiles_do(rgb_raster, settings):
    sources = Sources.from_paths(rgb_raster)
    objects, _ = _on_source(rgb_raster, [BOX, BOX])
    tiles = grid_tiles(sources, tile_size=256, **settings)
    # The tiles the objects were found on have another resolution: the crops don't keep that one.
    other_tiles = grid_tiles(sources, tile_size=64, ground_resolution=4.0)
    crops, _ = object_crops(objects, other_tiles, sources, tile_size=32, **settings)
    for column in (Col.GROUND_RESOLUTION, Col.SCALE_FACTOR):
        expected = settings.get(column, np.nan)
        np.testing.assert_array_equal(tiles.df[column], [expected] * len(tiles))
        np.testing.assert_array_equal(crops.df[column], [expected] * 2)


def test_objects_in_lat_lon_on_a_source_in_lat_lon(unprojected_raster):
    # The raster's top-left corner is at 73.6 W, 45.5 N, with pixels of 1e-5 degrees.
    tiles = Tiles.from_paths(unprojected_raster)
    lon, lat = -73.6 + 100.5e-5, 45.5 - 100.5e-5  # column 100.5, row 100.5
    objects = Objects.build(
        geometry=[box(lon - 1e-4, lat - 1e-4, lon + 1e-4, lat + 1e-4)],
        geom_kind=GeomKind.BOX,
        crs="EPSG:4326",
        tile_id=0,
    )
    crops, _ = object_crops(objects, tiles, tile_size=64)
    georef = crops.df[Col.GEOREF][0]
    assert georef["crs"] == "EPSG:4326"
    assert georef["transform"][2] == pytest.approx(-73.6 + 68e-5)
    assert georef["transform"][5] == pytest.approx(45.5 - 68e-5)
    # At a ground resolution, the crops are in the UTM zone the raster is moved to.
    in_metres, _ = object_crops(objects, tiles, tile_size=64, ground_resolution=1.0)
    assert in_metres.df[Col.GEOREF][0]["crs"] == "EPSG:32618"
    middle = objects.df.geometry.to_crs("EPSG:32618").centroid[0]
    assert in_metres.df.geometry[0].contains(middle)


# =============================================================================
# The links of the crops and of the objects
# =============================================================================


def test_crops_of_objects_on_a_source(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [box(90, 90, 110, 110), box(150, 150, 170, 170)])
    crops, cropped_objects = object_crops(objects, tiles, tile_size=64)
    # Each crop is a window of the source the object is on.
    assert crops.df[Col.PATH].isna().all()
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster)] * 2
    assert list(crops.get_disk_paths()) == [str(rgb_raster)] * 2
    assert list(crops.df[Col.MODALITY]) == [Modality.RGB] * 2
    assert list(crops.df[Col.BANDS]) == [[1, 2, 3]] * 2
    # The objects are still on their source, each with its crop.
    assert list(cropped_objects.df[Col.TILE_ID]) == [0, 0]
    assert list(cropped_objects.df[Col.CROP_ID]) == [0, 1]
    cropped_objects.check_ids(crops)
    # They keep their geometry.
    assert cropped_objects.has_crs
    assert cropped_objects.df.geometry[0].equals(box(90, 90, 110, 110))


def test_crops_of_objects_on_lazy_tiles(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    tiles = grid_tiles(sources, tile_size=128)  # tile 3: x from 128, y down from 128
    detections = Objects.build_from_pixels(
        tiles,
        geometry=[box(10, 10, 31, 31)],  # in tile 3's pixels: columns and rows 138 to 159
        geom_kind=GeomKind.BOX,
        tile_id=3,
        columns={Col.DETECTOR_SCORE: [0.9]},
    )
    crops, cropped_objects = object_crops(detections, tiles, sources, tile_size=32)
    # The crop is around the object, in the source's pixels: 32 from column and row 132.
    assert _squares(crops) == [(132, 124, 32)]
    # It is read from the source, not from the tile, and has the source's id like its tile.
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster)]
    assert list(crops.df[Col.SOURCE_ID]) == [0]
    assert list(crops.get_disk_paths()) == [str(rgb_raster)]
    # The object stays on its tile, where it was, with its score and its crop.
    assert list(cropped_objects.df[Col.TILE_ID]) == [3]
    assert cropped_objects.df.geometry[0].equals(detections.df.geometry[0])
    assert list(cropped_objects.df[Col.CROP_ID]) == [0]
    assert list(cropped_objects.df[Col.DETECTOR_SCORE]) == [0.9]


def test_a_crop_of_an_object_on_a_tile_saved_to_disk_is_read_from_the_source(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    source = sources.df[Col.GEOREF][0]
    tiles = Tiles.build(
        georef=[window_georef(source, col_off=128, row_off=128, width=128, height=128)],
        path="tile_3.tif",  # never opened
        source_path=str(rgb_raster),
    )
    detections = Objects.build_from_pixels(
        tiles,
        geometry=[box(110, 110, 127, 127)],  # near the tile's bottom-right corner
        geom_kind=GeomKind.BOX,
        tile_id=0,
    )
    crops, _ = object_crops(detections, tiles, tile_size=64)
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster)]  # not tile_3.tif
    assert list(crops.get_disk_paths()) == [str(rgb_raster)]
    assert _squares(crops) == [(214, 42, 64)]  # reaches past the tile, and past the source


def test_crops_of_objects_on_tiles_without_a_source(tiles_dir):
    # tile_1.tif is the top-right quarter: x from 128, y down from 256.
    tiles = Tiles.from_image_dir(tiles_dir)
    detections = Objects.build_from_pixels(
        tiles,
        geometry=[box(100, 100, 121, 121), box(10, 10, 21, 21)],
        geom_kind=GeomKind.BOX,
        tile_id=[1, 0],
    )
    crops, cropped_objects = object_crops(detections, tiles, tile_size=64)
    # Each crop is read from its object's tile, past the tile's edges where it reaches them.
    assert list(crops.df[Col.SOURCE_PATH]) == list(tiles.df[Col.PATH][[1, 0]])
    assert Col.SOURCE_ID not in crops.df.columns  # tiles from a folder have no source
    assert crops.df[Col.GROUND_RESOLUTION].isna().all()
    assert [path.rsplit("/", 1)[-1] for path in crops.get_disk_paths()] == [
        "tile_1.tif",
        "tile_0.tif",
    ]
    assert _squares(crops) == [(206, 178, 64), (-17, 273, 64)]
    # The objects stay on their tiles, where they were.
    assert list(cropped_objects.df[Col.TILE_ID]) == [1, 0]
    assert cropped_objects.df.geometry.equals(detections.df.geometry)


def test_crops_of_objects_at_two_dates_keep_the_objects_order(rgb_raster, tmp_path):
    later = _raster(tmp_path / "later.tif", gsd=1.0)
    tiles = Tiles.from_paths([rgb_raster, later], timestamp=[2024, 2025])
    crowns = Objects.build(
        geometry=[box(90, 90, 110, 110), box(150, 150, 170, 170), box(92, 92, 112, 112)],
        geom_kind=GeomKind.BOX,
        crs="EPSG:32618",
        tile_id=[1, 0, 0],
        # the first and last are the same crown, at two dates
        columns={Col.OBJECT_ID: [7, 9, 7], Col.TIMESTAMP: [2025, 2024, 2024]},
    )
    crops, cropped_objects = object_crops(crowns, tiles, tile_size=64)
    assert list(crops.df[Col.SOURCE_PATH]) == [str(later), str(rgb_raster), str(rgb_raster)]
    assert list(crops.df[Col.TIMESTAMP]) == [2025, 2024, 2024]
    assert list(crops.get_disk_paths()) == [str(later), str(rgb_raster), str(rgb_raster)]
    # Each crop has its own id, whatever its crown.
    assert list(crops.df[Col.CROP_ID]) == [0, 1, 2]
    # Each crown stays on the tile of its date, with its crop.
    assert list(cropped_objects.df[Col.TILE_ID]) == [1, 0, 0]
    assert list(cropped_objects.df[Col.CROP_ID]) == [0, 1, 2]
    assert list(cropped_objects.df[Col.OBJECT_ID]) == [7, 9, 7]


# =============================================================================
# Tiles on several sources
# =============================================================================


def _on_two_dates(rgb_raster, tmp_path, **columns):
    """Return (objects, tiles, sources): rgb_raster (2024, 1 m pixels) and a raster of 2025 in 2 m
    pixels as the sources, their one tile, and two objects on it, on every date by default."""
    later = _raster(tmp_path / "later.tif", gsd=2.0)
    sources = Sources.from_paths([rgb_raster, later], timestamp=[2024, 2025])
    tiles = grid_tiles(sources, tile_size=256)
    objects = Objects.build(
        geometry=[BOX, box(150, 150, 170, 170)],
        geom_kind=GeomKind.BOX,
        crs="EPSG:32618",
        tile_id=0,
        columns={Col.TIMESTAMP: ALL_DATES, **columns},
    )
    return objects, tiles, sources


def test_a_crop_has_a_row_per_source_of_its_tile(rgb_raster, tmp_path):
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path)
    crops, cropped_objects = object_crops(objects, tiles, sources, tile_size=64)
    assert list(crops.df[Col.CROP_ID]) == [0, 0, 1, 1]
    assert list(crops.df[Col.SOURCE_ID]) == [0, 1, 0, 1]
    assert list(crops.df[Col.TIMESTAMP]) == [2024, 2025, 2024, 2025]
    later = str(tmp_path / "later.tif")
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster), later] * 2
    # The same ground, in whole pixels of each source.
    assert [g["width"] for g in crops.df[Col.GEOREF]] == [64, 32, 64, 32]
    assert [g["transform"][0] for g in crops.df[Col.GEOREF]] == pytest.approx([1, 2, 1, 2])
    assert crops.df.geometry[0].equals(box(68, 69, 132, 133))
    # Its top, at y = 133, is in the middle of a 2 m pixel of the later source: it moves to 132.
    assert crops.df.geometry[1].equals(box(68, 68, 132, 132))
    # One crop per object.
    assert list(cropped_objects.df[Col.CROP_ID]) == [0, 1]


def test_crops_keep_the_resolution_of_each_source(rgb_raster, tmp_path):
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path)
    crops, _ = object_crops(objects, tiles, sources, tile_size=64, ground_resolution=[1.0, 2.0])
    assert list(crops.df[Col.GROUND_RESOLUTION]) == [1.0, 2.0, 1.0, 2.0]
    assert crops.df[Col.SCALE_FACTOR].isna().all()


def test_an_object_with_a_timestamp_is_cropped_at_its_date(rgb_raster, tmp_path):
    dates = {Col.TIMESTAMP: [2025, ALL_DATES]}
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path, **dates)
    crops, _ = object_crops(objects, tiles, sources, tile_size=64)
    # The second object is cropped at every date.
    assert list(crops.df[Col.CROP_ID]) == [0, 1, 1]
    assert list(crops.df[Col.TIMESTAMP]) == [2025, 2024, 2025]
    # The squares are laid over the main source's pixels, even for a crop without a row on it.
    assert [g["width"] for g in crops.df[Col.GEOREF]] == [32, 64, 32]


def test_a_timestamp_the_tile_doesn_t_have(rgb_raster, tmp_path):
    dates = {Col.TIMESTAMP: [2025, 1999]}
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path, **dates)
    with pytest.raises(ValueError, match="a timestamp that none of their tile's rows has"):
        object_crops(objects, tiles, sources, tile_size=64)


def test_an_object_without_a_timestamp_on_two_dates_is_refused(rgb_raster, tmp_path):
    dates = {Col.TIMESTAMP: [2025, None]}
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path, **dates)
    with pytest.raises(ValueError, match="The tiles have several dates"):
        object_crops(objects, tiles, sources, tile_size=64)


def test_another_main_source(rgb_raster, tmp_path):
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path)
    crops, _ = object_crops(objects, tiles, sources, tile_size=32, main_source=1)
    # 32 pixels of 2 m are 64 of 1 m.
    assert [g["width"] for g in crops.df[Col.GEOREF]] == [64, 32, 64, 32]
    with pytest.raises(ValueError, match="main_source 2 isn't one of the 2 sources"):
        object_crops(objects, tiles, sources, tile_size=32, main_source=2)


def test_a_tile_that_isn_t_on_the_main_source(rgb_raster, tmp_path):
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path)
    tiles = tiles.select([1])  # its 2025 row alone
    crops, _ = object_crops(objects, tiles, sources, tile_size=64)
    assert list(crops.df[Col.SOURCE_ID]) == [1, 1]
    # 64 pixels of the main source are 32 of the 2025 one.
    assert [g["width"] for g in crops.df[Col.GEOREF]] == [32, 32]


def test_sources_are_found_by_their_id(rgb_raster, tmp_path):
    # Source 1 is the first row of these sources.
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path)
    crops, _ = object_crops(objects, tiles, sources.select([1, 0]), tile_size=32)
    assert list(crops.df[Col.SOURCE_ID]) == [0, 1, 0, 1]
    later = str(tmp_path / "later.tif")
    assert list(crops.df[Col.SOURCE_PATH]) == [str(rgb_raster), later] * 2
    assert [g["width"] for g in crops.df[Col.GEOREF]] == [64, 32, 64, 32]


def test_sources_that_aren_t_those_of_the_tiles(rgb_raster, tmp_path):
    objects, tiles, sources = _on_two_dates(rgb_raster, tmp_path)
    with pytest.raises(ValueError, match="needs a source_id that is in the Sources"):
        object_crops(objects, tiles, sources.select([0]), tile_size=64)
    with pytest.raises(ValueError, match="need the sources they were cut from"):
        object_crops(objects, tiles, tile_size=64)


def test_several_rows_without_a_source_id(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [BOX], **{Col.TIMESTAMP: ALL_DATES})
    tiles = tiles.select([0, 0], columns={Col.TIMESTAMP: [0, 1]})
    with pytest.raises(ValueError, match="need the sources they were cut from"):
        object_crops(objects, tiles, tile_size=64)


def test_crops_are_numbered_in_the_objects_order(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [box(90, 90, 110, 110), box(150, 150, 170, 170)])
    crops, _ = object_crops(objects, tiles, tile_size=64)
    assert list(crops.df[Col.CROP_ID]) == [0, 1]


# =============================================================================
# Objects outside their file
# =============================================================================

OUTSIDE = [
    box(90, 90, 110, 110),  # fully inside
    box(-15, 100, 5, 120),  # a quarter inside
    box(-10, 100, 10, 120),  # half inside
]


def test_no_object_is_left_out_by_default(rgb_raster):
    crops, cropped_objects = object_crops(*_on_source(rgb_raster, OUTSIDE), tile_size=64)
    assert len(crops) == len(cropped_objects) == 3


def test_objects_too_far_outside_their_file_are_left_out(rgb_raster):
    objects, tiles = _on_source(rgb_raster, OUTSIDE)
    crops, cropped_objects = object_crops(objects, tiles, tile_size=64, min_intersection_ratio=0.5)
    assert len(crops) == len(cropped_objects) == 2
    # The objects kept, the first and the third, point to their crops.
    assert list(cropped_objects.df[Col.CROP_ID]) == [0, 1]
    assert list(crops.df[Col.CROP_ID]) == [0, 1]
    assert cropped_objects.df.geometry[0].equals(OUTSIDE[0])
    assert cropped_objects.df.geometry[1].equals(OUTSIDE[2])


def test_a_point_is_never_left_out(rgb_raster):
    points, tiles = _on_source(rgb_raster, [Point(-50, 100)], GeomKind.POINT)
    crops, _ = object_crops(points, tiles, tile_size=64, min_intersection_ratio=1.0)
    assert len(crops) == 1


# =============================================================================
# Nothing to crop, and what can't be cropped
# =============================================================================


def test_no_objects(rgb_raster):
    crops, cropped_objects = object_crops(*_on_source(rgb_raster, []), tile_size=64)
    assert type(crops) is Crops and len(crops) == 0 and len(cropped_objects) == 0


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
        object_crops(*_on_source(rgb_raster, [box(90, 90, 110, 110)]), **sizes)


def test_objects_without_a_tile(rgb_raster):
    tiles = Tiles.from_paths(rgb_raster)
    objects = Objects.build(geometry=[BOX], geom_kind=GeomKind.BOX, crs="EPSG:32618")
    with pytest.raises(ValueError, match="needs a tile_id that is in the Tiles"):
        object_crops(objects, tiles, tile_size=64)


def test_objects_on_images_without_a_file_or_a_source_file(rgb_raster):
    source = Sources.from_paths(rgb_raster).df[Col.GEOREF][0]
    windows = Tiles.build(georef=[source])  # no path, no source_path
    with pytest.raises(ValueError, match="neither a file nor a source file"):
        object_crops(Objects.from_imagery(windows), windows, tile_size=64)


def test_an_object_with_an_empty_geometry(rgb_raster):
    with pytest.raises(ValueError, match="empty geometry"):
        object_crops(*_on_source(rgb_raster, [Polygon()], GeomKind.MASK), tile_size=64)


def test_a_ground_resolution_and_a_scale_factor(rgb_raster):
    objects, tiles = _on_source(rgb_raster, [box(90, 90, 110, 110)])
    with pytest.raises(ValueError, match="not both"):
        object_crops(objects, tiles, tile_size=64, ground_resolution=2.0, scale_factor=0.5)
