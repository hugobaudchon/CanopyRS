import pytest
from shapely.geometry import box

from canopyrs1.core.constants import Col, GeomKind
from canopyrs1.core.geometry.georef import make_georef, window_georef
from canopyrs1.core.tables.contracts import Need
from canopyrs1.core.tables.imagery import Crops, Imagery, Sources, Tiles
from canopyrs1.core.tables.objects import Objects
from canopyrs1.pipeline.simulate import simulate

# =============================================================================
# Fake components, declared like the pipeline's
# =============================================================================


class GridTilerizer:
    requires = (Need(Sources),)
    produces = (Need(Tiles),)


class Detector:
    requires = (Need(Tiles),)
    produces = (Need(Objects, columns=(Col.DETECTOR_SCORE,), has_crs=False, on=Tiles),)


class Aggregator:
    requires = (Need(Objects, columns=(Col.DETECTOR_SCORE,), on=Tiles), Need(Tiles))
    produces = (Need(Objects, columns=(Col.AGGREGATOR_SCORE,), has_crs=True),)


class CropTilerizer:
    requires = (Need(Objects, on=Imagery),)
    produces = (Need(Crops), Need(Objects, columns=(Col.CROP_ID,)))


class Classifier:
    requires = (Need(Objects, columns=(Col.CROP_ID,)), Need(Crops))
    produces = (Need(Objects, columns=(Col.CLASSIFIER_SCORE,)),)


FULL_PIPELINE = [GridTilerizer(), Detector(), Aggregator(), CropTilerizer(), Classifier()]


def _sources():
    raster = make_georef(
        transform=[0.1, 0, 600000, 0, -0.1, 5040000],
        crs="EPSG:32618",
        width=2048,
        height=2048,
        count=3,
        dtype="uint8",
    )
    return Sources.build(georef=[raster], path="ortho.tif")


# =============================================================================
# simulate
# =============================================================================


def test_a_full_pipeline():
    simulated = simulate([_sources()], FULL_PIPELINE)
    assert [s.component for s in simulated] == FULL_PIPELINE
    objects = simulated[-1].after[Objects]
    # The classified objects have the score of every step, and are still on their tiles.
    assert {Col.DETECTOR_SCORE, Col.AGGREGATOR_SCORE, Col.CLASSIFIER_SCORE} <= objects.columns
    assert Col.CROP_ID in objects.columns
    assert objects.on is Tiles


def test_what_each_step_finds_before_it():
    tiling, detection, aggregation = simulate([_sources()], FULL_PIPELINE[:3])
    assert set(tiling.before) == {Sources}
    assert set(tiling.after) == {Sources, Tiles}
    assert set(detection.before) == {Sources, Tiles}
    # The aggregator reads the detector's objects, and replaces them as the newest.
    assert aggregation.before[Objects].has_crs is False
    assert aggregation.after[Objects].has_crs is True
    assert Col.DETECTOR_SCORE in aggregation.after[Objects].columns  # kept from the detections


def test_cropped_objects_stay_on_their_tiles():
    # The crop tilerizer gives each object its crop, and leaves it on its tile.
    simulated = simulate([_sources()], FULL_PIPELINE[:4])
    objects = simulated[-1].after[Objects]
    assert objects.on is Tiles and Col.CROP_ID in objects.columns


def test_objects_made_from_images_keep_nothing_of_the_objects_before():
    # A second detector reads the tiles only: its objects aren't made from the aggregated ones.
    simulated = simulate([_sources()], [*FULL_PIPELINE[:3], Detector()])
    assert simulated[-1].after[Objects].columns == {Col.DETECTOR_SCORE}


def test_starting_from_other_tables():
    # A pipeline can start from any tables, here the objects found by an earlier run.
    sources = _sources()
    tile = window_georef(sources.df[Col.GEOREF][0], col_off=0, row_off=0, width=1024, height=1024)
    tiles = Tiles.build(georef=[tile], source_path="ortho.tif")
    boxes = Objects.build(
        geometry=[box(0, 0, 10, 10)],
        geom_kind=GeomKind.BOX,
        parent_image_id=0,
        parent_imagery=tiles,
        columns={Col.DETECTOR_SCORE: [0.9]},
    )
    simulated = simulate([tiles, boxes], [Aggregator(), CropTilerizer(), Classifier()])
    assert simulated[0].before[Objects].columns >= {Col.DETECTOR_SCORE}


def test_a_tuple_in_produces():
    class Wrong:
        requires = ()
        produces = (Need(Objects, on=(Tiles, Crops)),)

    with pytest.raises(ValueError, match="a tuple in on= is only for requires"):
        simulate([], [Wrong()])


# =============================================================================
# Bad wiring
# =============================================================================


def test_a_step_without_its_tables():
    with pytest.raises(ValueError) as error:
        simulate([_sources()], [Detector()])
    assert (
        str(error.value) == "Step 1, Detector, can't run:\n  - There are no Tiles before this step"
    )


def test_a_classifier_right_after_a_detector():
    components = [GridTilerizer(), Detector(), Classifier()]
    with pytest.raises(ValueError) as error:
        simulate([_sources()], components)
    assert str(error.value) == (
        "Step 3, Classifier, can't run:\n"
        "  - Objects must have the column crop_id\n"
        "  - There are no Crops before this step"
    )


def test_every_problem_of_the_step_is_listed():
    with pytest.raises(ValueError) as error:
        simulate([_sources()], [Aggregator()])
    assert str(error.value) == (
        "Step 1, Aggregator, can't run:\n"
        "  - There are no Objects before this step\n"
        "  - There are no Tiles before this step"
    )


def test_only_the_first_failing_step_is_reported():
    # Without a tilerizer, the detector fails, and so would the aggregator after it.
    with pytest.raises(ValueError) as error:
        simulate([_sources()], FULL_PIPELINE[1:])
    assert str(error.value).startswith("Step 1, Detector, can't run:")
    assert "Aggregator" not in str(error.value)
