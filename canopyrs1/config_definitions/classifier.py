"""The configs of the classifiers, which find the class of each tree, such as its species."""

from typing import Literal

from pydantic import PositiveInt

from canopyrs1.config_definitions.model import ModelConfig


class ClassifierConfig(ModelConfig):
    """What the configs of the classifiers share. ``ClassifierConfig.load`` returns the config of
    the model named in the file."""

    num_classes: PositiveInt
    """How many classes the model was trained on."""

    class_names: list[str] | None = None
    """The names of the classes, in the order of the model's outputs."""


class ResNetTorchvisionConfig(ClassifierConfig):
    """ResNet, from torchvision."""

    model: Literal["resnet_torchvision"] = "resnet_torchvision"

    architecture: str
    """The size of the model, such as "resnet50"."""


class SwinTorchvisionConfig(ClassifierConfig):
    """Swin, from torchvision."""

    model: Literal["swin_torchvision"] = "swin_torchvision"

    architecture: str
    """The size of the model, such as "swin-v2-base"."""


class ViTTimmConfig(ClassifierConfig):
    """Vision transformers, from timm."""

    model: Literal["vit_timm"] = "vit_timm"

    architecture: str
    """The name of the backbone in timm, such as "vit_small_patch16_dinov3.lvd1689m"."""

    n_cls_layers: PositiveInt = 1
    """How many of the last transformer blocks give their CLS token to the classification head. It
    must be the one the model was trained with."""

    norm_mean: list[float] = [0.485, 0.456, 0.406]
    """The mean of each band in the training images, with values from 0 to 1. By default, it is that
    of ImageNet."""

    norm_std: list[float] = [0.229, 0.224, 0.225]
    """The standard deviation of each band, as for ``norm_mean``."""
