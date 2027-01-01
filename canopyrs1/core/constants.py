"""Names of the table columns (``Col``) and of the values some columns take (``GeomKind``,
``Modality``).

These names are saved in run files and in exported GeoPackages. Changing one breaks the runs and
files saved before the change.
"""


class Col:
    """The names of the table columns."""

    # Ids: each table has one column that says which thing a row is.
    SOURCE_ID = "source_id"  # also on the tiles and crops cut from the source
    TILE_ID = "tile_id"  # shared by a tile's rows on several sources
    CROP_ID = "crop_id"
    OBJECT_ID = "object_id"  # shared by a tree's rows at several dates
    # An object also has the TILE_ID of the tile it is on, and the CROP_ID of the crop cut around
    # it, once crops are made.

    # Dates and modalities.
    MODALITY = "modality"  # see Modality
    TIMESTAMP = "timestamp"  # the acquisition date; an object can also have ALL_DATES

    # Images.
    PATH = "path"  # the image's own file; empty for a window of its source file
    SOURCE_PATH = "source_path"  # the raster the image was cut from, if any
    GEOREF = "georef"  # the image's georef (see core/geometry/georef.py)
    BANDS = "bands"  # the band numbers to read, starting at 1 (see RGB_BANDS)
    GROUND_RESOLUTION = "ground_resolution"  # the one an image was cut at, if one was asked for
    SCALE_FACTOR = "scale_factor"  # the same, for a scale factor
    SKIP_CONDITIONS = "skip_conditions"  # when to skip an image, once read (see should_skip)
    AOI = "aoi"  # the name of the AOI an image is in, cut to (see core/aoi/assign.py)

    # Objects.
    GEOMETRY = "geometry"
    GEOM_KIND = "geom_kind"  # see GeomKind

    # What each model adds to the objects.
    DETECTOR_SCORE = "detector_score"
    DETECTOR_CLASS = "detector_class"
    SEGMENTER_SCORE = "segmenter_score"
    CLASSIFIER_SCORE = "classifier_score"  # the score of the predicted class
    CLASSIFIER_CLASS = "classifier_class"  # the index of the predicted class
    CLASSIFIER_CLASS_NAME = "classifier_class_name"  # the name of the predicted class
    CLASSIFIER_SCORES = "classifier_scores"  # the scores of every class
    AGGREGATOR_SCORE = "aggregator_score"

    # What objects read from a COCO file hold.
    CATEGORY_ID = "category_id"
    CATEGORY_NAME = "category_name"
    SCORE = "score"


# The Col.TIMESTAMP of an object that is valid on every date of its tile, such as a crown drawn once
# for images taken on several dates.
ALL_DATES = "all"

# The band numbers of an RGB raster: the default value of Col.BANDS.
RGB_BANDS = [1, 2, 3]


class GeomKind:
    """The values of Col.GEOM_KIND. The code handles each kind differently (a mask is saved as a
    COCO RLE, a box as its bounds), so no other value is allowed."""

    BOX = "box"
    MASK = "mask"
    POINT = "point"
    ALL = {BOX, MASK, POINT}


class Modality:
    """The spellings of the common values of Col.MODALITY. Other values are allowed, since no code
    depends on the modality yet."""

    RGB = "rgb"
    MSI = "msi"  # multispectral
    HSI = "hsi"  # hyperspectral
    THERMAL = "thermal"
    POINTCLOUD = "pointcloud"
