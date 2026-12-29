"""Names of the table columns (``Col``) and of the values some columns take (``GeomKind``,
``Modality``).

These names are saved in run files and in exported GeoPackages. Changing one breaks the runs and
files saved before the change.
"""


class Col:
    """The names of the table columns."""

    # Ids: each table has one column that says which thing a row is (see also SOURCE_ID).
    TILE_ID = "tile_id"  # shared by a tile's rows on several sources
    CROP_ID = "crop_id"  # also in objects: the crop cut around the object, once crops are made
    OBJECT_ID = "object_id"

    # Links to rows of other tables.
    PARENT_IMAGE_ID = "parent_image_id"  # in objects: the image the object was found on

    # Dates and modalities.
    MODALITY = "modality"  # see Modality
    TIMESTAMP = "timestamp"  # the acquisition date
    INSTANCE_ID = "instance_id"  # in objects: which tree an object is, from step to step

    # Images.
    PATH = "path"  # the image's own file; empty for a window of its source file
    SOURCE_PATH = "source_path"  # the raster the image was cut from, if any
    SOURCE_ID = "source_id"  # a source's id, also on the tiles and crops cut from it
    GEOREF = "georef"  # the image's georef (see core/geometry/georef.py)
    BANDS = "bands"  # the band numbers to read, starting at 1 (see RGB_BANDS)
    LAZY_CONDITIONS = "lazy_conditions"  # when to skip a window, once read (see should_skip)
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
