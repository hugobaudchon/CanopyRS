"""The configs of the segmenters, which draw a mask around each tree."""

from typing import Literal

from pydantic import Field, PositiveInt

from canopyrs1.config_definitions.model import BoxSettings, ImageSizeSettings, ModelConfig


class SegmenterConfig(ModelConfig):
    """What the configs of the segmenters share: mostly how masks are turned into polygons.
    ``SegmenterConfig.load`` returns the config of the model named in the file."""

    batch_size: PositiveInt = 1
    """How many images the model takes at once."""

    pp_n_workers: PositiveInt = 8
    """How many processes turn the masks into polygons."""

    pp_down_scale_masks_px: PositiveInt | None = 512
    """The width and height that larger masks are reduced to first, in pixels, to use less memory.
    With None, they keep their size."""

    pp_simplify_tolerance: float = Field(0.0, ge=0)
    """How far the outline of a polygon can move to have fewer points, in pixels of the reduced
    mask. With 0, every point is kept."""

    pp_remove_rings: bool = True
    """Whether to fill the holes of the polygons."""

    pp_remove_small_geoms: float = Field(50, ge=0)
    """Leave out the parts of a mask smaller than this area, in pixels of the reduced mask."""


class PromptedSegmenterConfig(SegmenterConfig):
    """What the configs of the segmenters that need boxes share. They draw the mask of the object in
    each box they are given. The other segmenters find the objects themselves."""

    batch_size: PositiveInt = 1
    """How many images are loaded at once. The model takes them one by one, so more isn't faster:
    see ``box_batch_size``."""

    box_batch_size: PositiveInt = 250
    """How many boxes of an image the model takes at once. More is faster, with more memory."""


class SamConfig(PromptedSegmenterConfig):
    """SAM."""

    model: Literal["sam"] = "sam"

    architecture: Literal["b", "l", "h"] = "l"
    """The size of the model: base, large or huge."""


class Sam2Config(PromptedSegmenterConfig):
    """SAM 2."""

    model: Literal["sam2"] = "sam2"

    architecture: Literal["t", "s", "b", "l"] = "l"
    """The size of the model: tiny, small, base or large."""


class Sam3Config(PromptedSegmenterConfig):
    """SAM 3."""

    model: Literal["sam3"] = "sam3"

    architecture: Literal["l"] = "l"
    """The size of the model. There is only one for now."""


class MaskRCNNDetectron2Config(ImageSizeSettings, BoxSettings, SegmenterConfig):
    """Mask R-CNN, from detectron2."""

    model: Literal["mask_rcnn_detectron2"] = "mask_rcnn_detectron2"

    architecture: str
    """The config of the model in detectron2's model zoo, such as
    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"."""


class Mask2FormerDetrexConfig(ImageSizeSettings, SegmenterConfig):
    """Mask2Former, from detrex."""

    model: Literal["mask2former_detrex"] = "mask2former_detrex"

    architecture: str
    """The detrex config of the model, in its ``projects`` folder, such as
    "mask2former/configs/maskformer2_swin_large_IN21k_384_bs16_100ep.py"."""

    num_classes: PositiveInt = 1
    """How many kinds of objects the model finds."""


class Detectree2SegmenterConfig(SegmenterConfig):
    """Detectree2."""

    model: Literal["detectree2"] = "detectree2"

    architecture: str
    """The config of the model in detectron2's model zoo."""


class RSPrompterConfig(SegmenterConfig):
    """What the configs of the two versions of RSPrompter share."""

    architecture: str
    """The mmdet config of the model: a full path, or a file in RSPrompter's ``configs/rsprompter``
    folder."""


class RSPrompterAnchorConfig(RSPrompterConfig):
    """RSPrompter, which finds the objects from anchors."""

    model: Literal["rsprompter_anchor"] = "rsprompter_anchor"


class RSPrompterQueryConfig(RSPrompterConfig):
    """RSPrompter, which finds the objects from queries."""

    model: Literal["rsprompter_query"] = "rsprompter_query"
