"""What the configs of the models share. Each task (detector, segmenter, classifier) has a base
config, and each model has its own, such as ``DinoDetrexConfig``."""

from typing import get_args

from pydantic import Field, PositiveInt, field_validator, model_validator
from typing_extensions import Self

from canopyrs1.config_definitions.base import BaseConfig, did_you_mean
from canopyrs1.core.constants import Modality


def _check_same_config(model: str, first: type, second: type) -> None:
    """Raise a ValueError if ``first`` and ``second``, the configs of the same ``model``, are two
    different classes. A notebook cell that runs again defines the same class again, which is
    fine."""
    first_name = f"{first.__module__}.{first.__qualname__}"
    second_name = f"{second.__module__}.{second.__qualname__}"
    if first_name != second_name:
        raise ValueError(
            f"Two configs have the model {model!r}: {first_name} and {second_name}. Give one of "
            "them another name"
        )


class ModelConfig(BaseConfig):
    """The settings that every model has: what the model is, and how to run it. How to train it is
    in a config of its own.

    To add a model, write a config with its settings, based on the config of its task, with the name
    of the model as its ``model``::

        class DinoDetrexConfig(DetectorConfig):
            model: Literal["dino_detrex"] = "dino_detrex"

    ``DetectorConfig.load`` then returns a ``DinoDetrexConfig`` for the files that have
    ``model: dino_detrex``. The name is the model's and its library's, as here, or only the model's
    if it is a project of its own, such as "sam2"."""

    model: str
    """The name of the model. It decides which other settings there are."""

    checkpoint_path: str | None = None
    """The trained weights: a file or a URL."""

    batch_size: PositiveInt = 8
    """How many images the model takes at once (or crops, for a classifier)."""

    modalities: list[str] = Field([Modality.RGB], min_length=1)
    """The kinds of images the model takes, in the order it takes them: "rgb", or for example
    "rgb" and "msi" (see ``Modality``)."""

    @classmethod
    def get_model_name(cls) -> str | None:
        """Return the name of the model this config is for, or None if it is only what several
        configs share, such as the config of a task."""
        names = get_args(cls.model_fields["model"].annotation)
        return names[0] if names else None

    @classmethod
    def get_config_classes(cls) -> dict[str, type[Self]]:
        """Return the config class of each model, by the name of the model. For the config of a
        task, these are all the models of the task. Raises a ValueError if two of them have the same
        name."""
        classes = {}
        if cls.get_model_name() is not None:
            classes[cls.get_model_name()] = cls

        for subclass in cls.__subclasses__():
            for model, config_class in subclass.get_config_classes().items():
                if model in classes:
                    _check_same_config(model, classes[model], config_class)
                classes[model] = config_class
        return classes

    @classmethod
    def from_settings(cls, settings: dict) -> Self:
        """Return the config with these ``settings``. For the config of a task, their ``model`` says
        which config it is. Raises a ValueError if there is no such model, or if one of the settings
        is unknown or has a wrong value."""
        if cls.get_model_name() is not None:
            return super().from_settings(settings)

        classes = cls.get_config_classes()
        model = settings.get("model")
        if model not in classes:
            raise ValueError(
                f"The model of a {cls.__name__} can't be {model!r}"
                f"{did_you_mean(str(model), classes)}. It is one of: {', '.join(sorted(classes))}"
            )
        return classes[model].model_validate(settings)

    @model_validator(mode="before")
    @classmethod
    def _refuse_config_without_a_model(cls, settings: object) -> object:
        if cls.get_model_name() is None:
            class_names = [config.__name__ for config in cls.get_config_classes().values()]
            raise ValueError(
                f"{cls.__name__} is only what several configs share. Use {cls.__name__}.load, or "
                f"one of: {', '.join(sorted(class_names))}"
            )
        return settings


class ImageSizeSettings(BaseConfig):
    """The settings of the models whose images are resized first."""

    image_size: PositiveInt | tuple[PositiveInt, PositiveInt] = (1024, 1777)
    """The size of the images the model sees, in pixels. With one number, every image is resized to
    have it as its longest side. With two, only the images smaller than the first or larger than the
    second are resized."""

    simulated_image_size: PositiveInt | None = None
    """Only to test a model on coarser images: they are first resized to this size, in pixels, and
    then to ``image_size``."""

    @field_validator("image_size")
    @classmethod
    def _check_image_size(cls, size: int | tuple[int, int]) -> int | tuple[int, int]:
        if isinstance(size, tuple) and size[0] > size[1]:
            raise ValueError(f"the smallest size comes first: got {size}")
        return size


class BoxSettings(BaseConfig):
    """The settings of the models that find boxes from anchors, such as Faster R-CNN. The
    ``num_classes`` and ``anchor_sizes`` must be those the model was trained with."""

    num_classes: PositiveInt = 1
    """How many kinds of objects the model finds."""

    anchor_sizes: list[list[PositiveInt]] | None = [[32], [64], [128], [256], [512]]
    """The sizes of the anchors, in pixels, for each level of the model. With None, they are those
    of the ``architecture`` (only for detectron2)."""

    box_predictions_per_image: PositiveInt | None = 500
    """The most boxes to keep in an image, the best ones. None means no limit."""

    box_score_thresh: float | None = Field(0.05, ge=0, le=1)
    """Leave out the boxes with a score below it. With None, it is that of the ``architecture``
    (only for detectron2)."""

    box_nms_thresh: float | None = Field(0.5, ge=0, le=1)
    """In an image, leave out the boxes whose IoU with a better one is above it. With None, it is
    that of the ``architecture`` (only for detectron2)."""
