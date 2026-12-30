"""The column names and values are saved in run files and GeoPackages: they must not change."""

from canopyrs1.core.constants import ALL_DATES, Col, GeomKind, Modality, RGB_BANDS


def _names(cls):
    """Return the public attributes of ``cls`` as a dict, e.g. {"TILE_ID": "tile_id", ...}."""
    return {name: value for name, value in vars(cls).items() if name.isupper()}


def test_column_names():
    assert _names(Col) == {
        "TILE_ID": "tile_id",
        "OBJECT_ID": "object_id",
        "CROP_ID": "crop_id",
        "MODALITY": "modality",
        "TIMESTAMP": "timestamp",
        "PATH": "path",
        "SOURCE_PATH": "source_path",
        "SOURCE_ID": "source_id",
        "GEOREF": "georef",
        "BANDS": "bands",
        "GROUND_RESOLUTION": "ground_resolution",
        "SCALE_FACTOR": "scale_factor",
        "SKIP_CONDITIONS": "skip_conditions",
        "AOI": "aoi",
        "GEOMETRY": "geometry",
        "GEOM_KIND": "geom_kind",
        "DETECTOR_SCORE": "detector_score",
        "DETECTOR_CLASS": "detector_class",
        "SEGMENTER_SCORE": "segmenter_score",
        "CLASSIFIER_SCORE": "classifier_score",
        "CLASSIFIER_CLASS": "classifier_class",
        "CLASSIFIER_CLASS_NAME": "classifier_class_name",
        "CLASSIFIER_SCORES": "classifier_scores",
        "AGGREGATOR_SCORE": "aggregator_score",
        "CATEGORY_ID": "category_id",
        "CATEGORY_NAME": "category_name",
        "SCORE": "score",
    }


def test_geom_kinds():
    assert (GeomKind.BOX, GeomKind.MASK, GeomKind.POINT) == ("box", "mask", "point")
    assert GeomKind.ALL == {"box", "mask", "point"}


def test_modalities():
    assert _names(Modality) == {
        "RGB": "rgb",
        "MSI": "msi",
        "HSI": "hsi",
        "THERMAL": "thermal",
        "POINTCLOUD": "pointcloud",
    }


def test_all_dates():
    assert ALL_DATES == "all"


def test_rgb_bands():
    assert RGB_BANDS == [1, 2, 3]
