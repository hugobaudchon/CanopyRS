from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.errors import RasterioIOError
from shapely.geometry import box

from canopyrs1.core.constants import RGB_BANDS, Col, Modality
from canopyrs1.core.geometry.georef import (
    get_footprint,
    make_georef,
    read_georef,
    window_georef,
)
from canopyrs1.core.tables.imagery import Crops, Imagery, Sources, Tiles

RASTER = make_georef(
    transform=[0.1, 0, 600000, 0, -0.1, 5040000],
    crs="EPSG:32618",
    width=2048,
    height=2048,
    count=3,
    dtype="uint8",
)


def _sources():
    return Sources.build(georef=[RASTER], path="ortho.tif")


def _tiles():
    """Four 1024 px windows of the source ortho.tif, none on disk."""
    georefs = [
        window_georef(RASTER, col_off=col, row_off=row, width=1024, height=1024)
        for row in (0, 1024)
        for col in (0, 1024)
    ]
    return Tiles.build(georef=georefs, source_path="ortho.tif")


def test_a_source():
    sources = _sources()
    row = sources.df.iloc[0]
    assert row[Col.SOURCE_ID] == 0 and row[Col.PATH] == "ortho.tif"
    assert row[Col.GEOREF] == RASTER
    assert row[Col.BANDS] == RGB_BANDS
    assert row[Col.MODALITY] == Modality.RGB
    assert row[Col.SOURCE_PATH] is None and row[Col.TIMESTAMP] is None


def test_tiles_are_windows_of_their_source():
    tiles = _tiles()
    assert list(tiles.df[Col.TILE_ID]) == [0, 1, 2, 3]
    assert tiles.df[Col.PATH].isna().all()
    assert list(tiles.df[Col.SOURCE_PATH]) == ["ortho.tif"] * 4


def test_one_value_or_one_per_image():
    tiles = Tiles.build(
        georef=[RASTER, RASTER],
        path=["a.tif", "b.tif"],
        modality=[Modality.RGB, Modality.THERMAL],
        timestamp="2024-06-13",
        columns={Col.TILE_ID: [7, 7]},  # one tile, seen on two modalities
    )
    assert list(tiles.df[Col.PATH]) == ["a.tif", "b.tif"]
    assert list(tiles.df[Col.MODALITY]) == [Modality.RGB, Modality.THERMAL]
    assert list(tiles.df[Col.TIMESTAMP]) == ["2024-06-13"] * 2
    assert list(tiles.df[Col.TILE_ID]) == [7, 7]


def test_source_path_is_the_raster_an_image_was_cut_from():
    windows = Tiles.build(georef=[RASTER, RASTER], source_path="ortho.tif")
    assert list(windows.df[Col.SOURCE_PATH]) == ["ortho.tif"] * 2
    assert windows.df[Col.PATH].isna().all()

    # one per image: tiles saved to disk, cut from the raster of their own date
    saved = Tiles.build(
        georef=[RASTER, RASTER],
        path=["a.tif", "b.tif"],
        source_path=["2023.tif", "2024.tif"],
    )
    assert list(saved.df[Col.SOURCE_PATH]) == ["2023.tif", "2024.tif"]
    assert list(saved.df[Col.PATH]) == ["a.tif", "b.tif"]


def test_no_source_path_by_default():
    assert _sources().df[Col.SOURCE_PATH].isna().all()
    assert Col.SOURCE_PATH in Tiles.build(georef=[]).df.columns


def test_bands():
    tiles = Tiles.build(georef=[RASTER, RASTER], bands=(4, 5, 6))
    assert list(tiles.df[Col.BANDS]) == [[4, 5, 6], [4, 5, 6]]


def test_build_nothing():
    empty = Tiles.build(georef=[])
    assert len(empty) == 0
    assert {Col.TILE_ID, Col.GEOREF, Col.PATH, Col.SOURCE_PATH} <= set(empty.df.columns)


def test_the_roles_are_separate_types_sharing_imagery():
    sources = _sources()
    tiles = _tiles()
    assert isinstance(sources, Imagery) and isinstance(tiles, Imagery)
    assert not isinstance(tiles, Sources) and not isinstance(sources, Tiles)


@pytest.mark.parametrize("images", [Tiles, Crops])
def test_the_same_image_twice(images):
    id_column = images.id_column
    ids = {id_column: [7, 7]}
    with pytest.raises(ValueError, match=f"several rows with the same {id_column}"):
        images.build(georef=[RASTER, RASTER], columns={**ids, Col.SOURCE_ID: [0, 0]})
    assert len(images.build(georef=[RASTER, RASTER], columns={**ids, Col.SOURCE_ID: [0, 1]})) == 2


def test_the_same_source_twice():
    with pytest.raises(ValueError, match="several rows with the same source_id"):
        Sources.build(
            georef=[RASTER, RASTER], timestamp=[0, 1], columns={Col.SOURCE_ID: [3, 3]}
        )


# =============================================================================
# get_disk_paths
# =============================================================================


def test_a_window_is_read_from_the_raster_it_was_cut_from():
    assert list(_sources().get_disk_paths()) == ["ortho.tif"]
    assert list(_tiles().get_disk_paths()) == ["ortho.tif"] * 4


def test_an_image_on_disk_is_read_from_its_own_file():
    tiles = Tiles.build(
        georef=[RASTER] * 3,
        path=["tile_0.tif", None, "tile_2.tif"],
        source_path="ortho.tif",
    )
    assert list(tiles.get_disk_paths()) == ["tile_0.tif", "ortho.tif", "tile_2.tif"]


def test_images_cut_from_several_rasters_are_each_read_from_their_own():
    tiles = Tiles.build(georef=[RASTER] * 2, source_path=["2023.tif", "2024.tif"])
    assert list(tiles.get_disk_paths()) == ["2023.tif", "2024.tif"]


def test_an_image_without_a_file_or_a_source_file_has_no_path():
    windows = Tiles.build(georef=[RASTER])
    assert windows.get_disk_paths().isna().all()
    assert windows.select([0]).get_disk_paths().isna().all()


# =============================================================================
# Footprints
# =============================================================================


def test_each_image_s_geometry_is_its_footprint():
    sources = _sources()
    tiles = _tiles()
    assert sources.df.crs == "EPSG:32618" and tiles.has_crs
    assert sources.df.geometry[0].equals(get_footprint(RASTER))
    for geometry, georef in zip(tiles.df.geometry, tiles.df[Col.GEOREF]):
        assert geometry.equals(get_footprint(georef))
    # The four tiles cover the source exactly (up to floating-point rounding along their seams).
    uncovered = tiles.df.geometry.union_all().symmetric_difference(sources.df.geometry[0])
    assert uncovered.area < 1e-6


def test_footprints_in_another_crs_are_moved_into_the_first_image_s():
    # Two rasters on either side of the UTM 18N / 19N line, near Montreal.
    zone_18 = make_georef(
        transform=[1, 0, 700000, 0, -1, 5040000],
        crs="EPSG:32618",
        width=100,
        height=100,
        count=3,
        dtype="uint8",
    )
    zone_19 = make_georef(
        transform=[1, 0, 230000, 0, -1, 5040000],
        crs="EPSG:32619",
        width=100,
        height=100,
        count=3,
        dtype="uint8",
    )
    sources = Tiles.build(georef=[zone_18, zone_19], path=["a.tif", "b.tif"])  # two places
    assert sources.df.crs == "EPSG:32618"
    expected = gpd.GeoSeries([get_footprint(zone_19)], crs="EPSG:32619").to_crs("EPSG:32618")[0]
    assert sources.df.geometry[1].equals_exact(expected, 1e-6)
    assert sources.df[Col.GEOREF][1]["crs"] == "EPSG:32619"  # the georef itself is unchanged


def test_images_without_a_crs():
    photo = make_georef(
        transform=[1, 0, 0, 0, 1, 0],
        crs=None,
        width=64,
        height=32,
        count=3,
        dtype="uint8",
    )
    photos = Tiles.build(georef=[photo, photo], path=["a.jpg", "b.jpg"])
    assert not photos.has_crs
    assert photos.df.geometry[0].equals(box(0, 0, 64, 32))  # in pixel coordinates
    with pytest.raises(ValueError, match="with and without a CRS"):
        Tiles.build(georef=[RASTER, photo])


def test_which_tiles_cover_an_area():
    tiles = _tiles()
    # A 10 m box around the centre of the source touches all four tiles; one near a corner, one.
    centre = box(600102.4 - 5, 5039897.6 - 5, 600102.4 + 5, 5039897.6 + 5)
    corner = box(600001, 5039990, 600005, 5039995)
    assert sorted(tiles.df.sindex.query(centre, predicate="intersects")) == [0, 1, 2, 3]
    assert list(tiles.df.sindex.query(corner, predicate="intersects")) == [0]


# =============================================================================
# from_paths
# =============================================================================


def test_sources_from_one_path(rgb_raster):
    sources = Sources.from_paths(rgb_raster)
    assert isinstance(sources, Sources) and len(sources) == 1
    row = sources.df.iloc[0]
    assert row[Col.PATH] == str(rgb_raster)
    with rasterio.open(rgb_raster) as src:
        assert row[Col.GEOREF] == read_georef(src)
    assert row[Col.MODALITY] == Modality.RGB and row[Col.BANDS] == RGB_BANDS
    assert sources.df.geometry[0].equals(box(0, 0, 256, 256))  # its footprint, in its CRS


def test_images_from_several_paths(rgb_raster, unprojected_raster):
    sources = Tiles.from_paths(
        [Path(rgb_raster), str(unprojected_raster)],
        modality=[Modality.RGB, Modality.RGB],
        timestamp=[0, 1],
    )
    assert list(sources.df[Col.PATH]) == [str(rgb_raster), str(unprojected_raster)]
    assert list(sources.df[Col.TIMESTAMP]) == [0, 1]
    # Each georef stays in its file's own CRS; the footprints are all in the first one's.
    assert sources.df[Col.GEOREF][1]["crs"] == "EPSG:4326"
    assert sources.df.crs == "EPSG:32618"


def test_from_paths_with_the_real_crop(real_raster):
    sources = Sources.from_paths(real_raster)
    with rasterio.open(real_raster) as src:
        assert sources.df[Col.GEOREF][0] == read_georef(src)
        assert sources.df.crs == src.crs.to_string()


def test_from_paths_of_a_raster_without_a_crs(tmp_path):
    path = tmp_path / "photo.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=64,
        height=32,
        count=3,
        dtype="uint8",
        transform=Affine.identity(),
    ) as dst:
        dst.write(np.zeros((3, 32, 64), dtype=np.uint8))
    tiles = Tiles.from_paths(path)
    assert isinstance(tiles, Tiles) and not tiles.has_crs
    assert tiles.df.geometry[0].equals(box(0, 0, 64, 32))


def test_from_paths_of_nothing():
    assert len(Sources.from_paths([])) == 0


def test_from_paths_of_a_missing_file(tmp_path):
    with pytest.raises(RasterioIOError):
        Sources.from_paths(tmp_path / "missing.tif")


# =============================================================================
# from_image_dir
# =============================================================================


def test_tiles_from_a_folder(tiles_dir):
    tiles = Tiles.from_image_dir(tiles_dir)
    assert isinstance(tiles, Tiles)
    assert list(tiles.df[Col.PATH]) == [
        str(tiles_dir / "tile_0.tif"),
        str(tiles_dir / "tile_1.tif"),
    ]
    for path, georef in zip(tiles.df[Col.PATH], tiles.df[Col.GEOREF]):
        with rasterio.open(path) as src:
            assert georef == read_georef(src)
    # The two tiles are the top-left and top-right quarters of their raster.
    assert tiles.df.geometry[0].equals(box(0, 128, 128, 256))
    assert tiles.df.geometry[1].equals(box(128, 128, 256, 256))


def test_crops_from_a_folder(tiles_dir):
    crops = Crops.from_image_dir(tiles_dir, timestamp=3)
    assert isinstance(crops, Crops) and len(crops) == 2
    assert list(crops.df[Col.TIMESTAMP]) == [3, 3]


def test_only_geotiffs_directly_inside_the_folder(tiles_dir):
    (tiles_dir / "tile_1.tif").rename(tiles_dir / "tile_1.TIFF")
    (tiles_dir / "coco.json").write_text("{}")
    (tiles_dir / "nested").mkdir()
    (tiles_dir / "folder.tif").mkdir()
    names = [Path(p).name for p in Tiles.from_image_dir(tiles_dir).df[Col.PATH]]
    assert names == ["tile_0.tif", "tile_1.TIFF"]


def test_sorted_by_file_name(tiles_dir):
    (tiles_dir / "tile_1.tif").rename(tiles_dir / "a.tif")
    names = [Path(p).name for p in Tiles.from_image_dir(tiles_dir).df[Col.PATH]]
    assert names == ["a.tif", "tile_0.tif"]


def test_a_folder_without_images(tmp_path):
    (tmp_path / "notes.txt").write_text("")
    with pytest.raises(ValueError, match="No .tif or .tiff images in"):
        Tiles.from_image_dir(tmp_path)


# =============================================================================
# select
# =============================================================================


def test_select_images():
    tiles = _tiles()
    kept = tiles.select([3, 1])
    assert type(kept) is Tiles and len(kept) == 2
    assert list(kept.df[Col.TILE_ID]) == [3, 1]  # each keeps its id
    # The same tiles, in the order asked: still windows of their source.
    assert list(kept.df[Col.GEOREF]) == [tiles.df[Col.GEOREF][3], tiles.df[Col.GEOREF][1]]
    assert kept.df[Col.PATH].isna().all()
    assert list(kept.get_disk_paths()) == ["ortho.tif"] * 2
    assert kept.df.geometry[0].equals(tiles.df.geometry[3]) and kept.df.crs == tiles.df.crs


def test_selected_images_keep_their_file_and_their_source_file():
    tiles = Tiles.build(
        georef=[RASTER] * 2,
        path=["tile_0.tif", "tile_1.tif"],
        source_path="ortho.tif",
    )
    kept = tiles.select([1])
    assert list(kept.df[Col.PATH]) == ["tile_1.tif"]
    assert list(kept.df[Col.SOURCE_PATH]) == ["ortho.tif"]
    assert list(kept.get_disk_paths()) == ["tile_1.tif"]


def test_select_the_same_image_twice():
    with pytest.raises(ValueError, match="several rows with the same tile_id"):
        _tiles().select([2, 2])
    # With a new id each, they are two tiles.
    assert len(_tiles().select([2, 2], columns={Col.TILE_ID: [0, 1]})) == 2


def test_select_with_new_columns():
    tiles = _tiles()
    kept = tiles.select(
        [0, 1],
        columns={
            Col.AOI: ["train", "valid"],
            Col.TIMESTAMP: 5,
            Col.GEOMETRY: [box(0, 0, 1, 1)] * 2,
        },
    )
    assert list(kept.df[Col.AOI]) == ["train", "valid"]
    assert list(kept.df[Col.TIMESTAMP]) == [5, 5]
    assert kept.df.geometry[1].equals(box(0, 0, 1, 1)) and kept.df.crs == tiles.df.crs
    # The tiles it came from are left as they were.
    assert Col.AOI not in tiles.df.columns and tiles.df[Col.TIMESTAMP].isna().all()


def test_select_with_a_column_of_the_wrong_length():
    with pytest.raises(ValueError, match="The column 'aoi' has 3 values for 2 rows"):
        _tiles().select([0, 1], columns={Col.AOI: ["a", "b", "c"]})


def test_select_nothing():
    assert len(_tiles().select([])) == 0


def test_select_an_image_that_isn_t_there():
    for image_id in (-1, 4):
        with pytest.raises(ValueError, match="rows outside this Tiles table, which has 4 rows"):
            _tiles().select([image_id])


# =============================================================================
# Several tables in one
# =============================================================================


def test_concat_gives_new_ids():
    # The first table has two tiles, with the ids 3 and 1. The second has one tile with two dates.
    first = _tiles().select([3, 1])
    second = _tiles().select([0, 2], columns={Col.TILE_ID: 1, Col.TIMESTAMP: [2024, 2025]})
    tiles = Tiles.concat([first, second])
    assert type(tiles) is Tiles
    assert list(tiles.df[Col.TILE_ID]) == [0, 1, 2, 2]
    georefs = _tiles().df[Col.GEOREF]
    assert list(tiles.df[Col.GEOREF]) == [georefs[3], georefs[1], georefs[0], georefs[2]]
    # The tables given are left as they were.
    assert list(first.df[Col.TILE_ID]) == [3, 1] and list(second.df[Col.TILE_ID]) == [1, 1]


def test_concat_crops():
    crops = Crops.build(georef=[RASTER, RASTER])
    assert list(Crops.concat([crops, crops]).df[Col.CROP_ID]) == [0, 1, 2, 3]


def test_concat_moves_the_geometries_to_the_first_crs():
    tiles = _tiles()
    other = {**RASTER, "crs": "EPSG:32619", "transform": [0.1, 0, 200000, 0, -0.1, 5040000]}
    both = Tiles.concat([tiles, Tiles.build(georef=[other])])
    assert both.df.crs == tiles.df.crs
    expected = gpd.GeoSeries([get_footprint(other)], crs="EPSG:32619").to_crs(tiles.df.crs)[0]
    assert both.df.geometry[4].equals_exact(expected, tolerance=1e-6)
    assert both.df[Col.GEOREF][4] == other  # an image stays in its own CRS


def test_concat_with_columns_that_one_table_does_not_have():
    with_aoi = _tiles().select([0], columns={Col.AOI: "train"})
    tiles = Tiles.concat([_tiles(), with_aoi])
    assert tiles.df[Col.AOI].isna().tolist() == [True] * 4 + [False]


def test_concat_with_empty_tables():
    empty = Tiles.build(georef=[])
    assert len(Tiles.concat([empty, _tiles(), empty])) == 4
    assert len(Tiles.concat([empty, empty])) == 0
    with pytest.raises(ValueError, match="at least one table"):
        Tiles.concat([])


def test_concat_refuses_images_with_and_without_a_crs():
    without_crs = Tiles.build(georef=[{**RASTER, "crs": None}])
    with pytest.raises(ValueError, match="with and without a CRS"):
        Tiles.concat([_tiles(), without_crs])


# =============================================================================
# Sources are one place
# =============================================================================


def test_sources_of_one_place():
    # Two dates, and a second modality of the first date.
    sources = Sources.build(
        georef=[RASTER] * 3,
        path=["2023.tif", "2024.tif", "2024_chm.tif"],
        modality=[Modality.RGB, Modality.RGB, "chm"],  # any modality name works
        timestamp=[0, 1, 1],
    )
    assert len(sources) == 3


def test_sources_are_numbered_once():
    sources = Sources.build(
        georef=[RASTER] * 3,
        path=["2023.tif", "2024.tif", "2024_chm.tif"],
        modality=[Modality.RGB, Modality.RGB, "chm"],
        timestamp=[0, 1, 1],
    )
    assert list(sources.df[Col.SOURCE_ID]) == [0, 1, 2]
    # A source keeps its id when some are selected.
    assert list(sources.select([2, 0]).df[Col.SOURCE_ID]) == [2, 0]
    # Ids given are kept.
    given = Sources.build(georef=[RASTER], path="ortho.tif", columns={Col.SOURCE_ID: [5]})
    assert list(given.df[Col.SOURCE_ID]) == [5]


def test_only_sources_are_given_a_source_id():
    assert Col.SOURCE_ID not in _tiles().df.columns


def test_sources_with_the_same_date_and_modality():
    with pytest.raises(ValueError, match="two of them have the same timestamp and modality"):
        Sources.build(georef=[RASTER] * 2, path=["a.tif", "b.tif"])


def test_sources_of_two_places():
    elsewhere = make_georef(
        transform=[0.1, 0, 900000, 0, -0.1, 5040000],
        crs="EPSG:32618",
        width=2048,
        height=2048,
        count=3,
        dtype="uint8",
    )
    with pytest.raises(ValueError, match="one of them doesn't overlap the first"):
        Sources.build(georef=[RASTER, elsewhere], path=["a.tif", "b.tif"], timestamp=[0, 1])
