"""The configs of the detectors, which find a box around each tree."""

from typing import Literal

from pydantic import PositiveFloat, PositiveInt

from canopyrs1.config_definitions.model import BoxSettings, ImageSizeSettings, ModelConfig


class DetectorConfig(ModelConfig):
    """What the configs of the detectors share. ``DetectorConfig.load`` returns the config of the
    model named in the file."""


class DinoDetrexConfig(ImageSizeSettings, DetectorConfig):
    """DINO, from detrex."""

    model: Literal["dino_detrex"] = "dino_detrex"

    architecture: str
    """The detrex config of the model, in its ``projects`` folder, such as
    "dino/configs/dino-swin/dino_swin_large_384_5scale_36ep.py"."""

    num_classes: PositiveInt = 1
    """How many kinds of objects the model finds."""


class FasterRCNNDetectron2Config(ImageSizeSettings, BoxSettings, DetectorConfig):
    """Faster R-CNN, from detectron2."""

    model: Literal["faster_rcnn_detectron2"] = "faster_rcnn_detectron2"

    architecture: str = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    """The config of the model in detectron2's model zoo."""


class RetinaNetDetectron2Config(ImageSizeSettings, BoxSettings, DetectorConfig):
    """RetinaNet, from detectron2."""

    model: Literal["retinanet_detectron2"] = "retinanet_detectron2"

    architecture: str
    """The config of the model in detectron2's model zoo, such as
    "COCO-Detection/retinanet_R_50_FPN_3x.yaml"."""


class TorchvisionDetectorConfig(BoxSettings, DetectorConfig):
    """What the configs of the detectors from torchvision share."""

    architecture: str
    """The name of the backbone."""

    aspect_ratios: list[list[PositiveFloat]] = [[0.5, 1.0, 2.0]] * 5
    """The height of the anchors over their width, for each level of the model."""


class FasterRCNNTorchvisionConfig(TorchvisionDetectorConfig):
    """Faster R-CNN, from torchvision."""

    model: Literal["faster_rcnn_torchvision"] = "faster_rcnn_torchvision"


class RetinaNetTorchvisionConfig(TorchvisionDetectorConfig):
    """RetinaNet, from torchvision."""

    model: Literal["retinanet_torchvision"] = "retinanet_torchvision"


class Detectree2DetectorConfig(DetectorConfig):
    """Detectree2, used for its boxes."""

    model: Literal["detectree2"] = "detectree2"

    architecture: str
    """The config of the model in detectron2's model zoo."""


class DeepForestConfig(DetectorConfig):
    """DeepForest."""

    model: Literal["deepforest"] = "deepforest"

    checkpoint_path: str = "weecology/deepforest-tree"
    """The name of the model on Hugging Face."""
