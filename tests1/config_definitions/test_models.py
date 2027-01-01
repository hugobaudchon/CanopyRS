from typing import Literal

import pytest
from pydantic import ValidationError

from canopyrs1.config_definitions.classifier import (
    ClassifierConfig,
    ResNetTorchvisionConfig,
    SwinTorchvisionConfig,
    ViTTimmConfig,
)
from canopyrs1.config_definitions.detector import (
    DeepForestConfig,
    Detectree2DetectorConfig,
    DetectorConfig,
    DinoDetrexConfig,
    FasterRCNNDetectron2Config,
    FasterRCNNTorchvisionConfig,
    RetinaNetDetectron2Config,
    RetinaNetTorchvisionConfig,
)
from canopyrs1.config_definitions.model import ModelConfig
from canopyrs1.config_definitions.segmenter import (
    Detectree2SegmenterConfig,
    Mask2FormerDetrexConfig,
    MaskRCNNDetectron2Config,
    RSPrompterAnchorConfig,
    RSPrompterQueryConfig,
    Sam2Config,
    Sam3Config,
    SamConfig,
    SegmenterConfig,
)

DINO = "dino/configs/dino-swin/dino_swin_large_384_5scale_36ep.py"


# A task made up for the tests, with three models. Two of them share a setting.


class CounterConfig(ModelConfig):
    """A model that counts trees."""

    max_trees: int = 100


class TinyCounterConfig(CounterConfig):
    model: Literal["tiny"] = "tiny"


class DeepCounterConfig(CounterConfig):
    n_layers: int = 12


class BigCounterConfig(DeepCounterConfig):
    model: Literal["big"] = "big"


class HugeCounterConfig(DeepCounterConfig):
    model: Literal["huge"] = "huge"


# =============================================================================
# Finding the config of a model
# =============================================================================


def test_the_model_decides_which_config_it_is():
    config = CounterConfig.from_settings({"model": "huge", "n_layers": 24})
    assert type(config) is HugeCounterConfig
    assert (config.model, config.n_layers, config.max_trees) == ("huge", 24, 100)
    assert type(CounterConfig.from_settings({"model": "tiny"})) is TinyCounterConfig


def test_the_models_of_a_config():
    assert HugeCounterConfig.get_model_name() == "huge"
    assert HugeCounterConfig.get_config_classes() == {"huge": HugeCounterConfig}
    assert DeepCounterConfig.get_model_name() is None
    assert DeepCounterConfig.get_config_classes() == {
        "big": BigCounterConfig,
        "huge": HugeCounterConfig,
    }


def test_the_config_of_a_model_can_be_used_directly():
    assert TinyCounterConfig().model == "tiny"
    assert TinyCounterConfig.from_settings({}) == TinyCounterConfig()
    with pytest.raises(ValidationError, match="model"):
        TinyCounterConfig.from_settings({"model": "huge"})


def test_what_several_configs_share_cannot_be_used_directly():
    names = "BigCounterConfig, HugeCounterConfig, TinyCounterConfig"
    with pytest.raises(ValidationError, match=f"Use CounterConfig.load, or one of: {names}"):
        CounterConfig(model="tiny")
    with pytest.raises(ValidationError, match="DeepCounterConfig is only what several configs"):
        DeepCounterConfig(model="big")


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"model": "hugee"}, r"can't be 'hugee' \(did you mean huge\?\). It is one of: big, huge"),
        ({"max_trees": 5}, "can't be None"),
        ({"model": "tiny", "n_layers": 3}, "unknown settings: n_layers"),
    ],
)
def test_a_model_or_a_setting_that_does_not_exist(settings, message):
    with pytest.raises(ValueError, match=message):
        CounterConfig.from_settings(settings)


def test_two_configs_with_the_same_model_name():
    class FlowerConfig(ModelConfig):
        pass

    class RoseConfig(FlowerConfig):
        model: Literal["rose"] = "rose"

    class WildRoseConfig(FlowerConfig):
        model: Literal["rose"] = "rose"

    expected = "Two configs have the model 'rose': .*RoseConfig and .*WildRoseConfig"
    with pytest.raises(ValueError, match=expected):
        FlowerConfig.from_settings({"model": "rose"})


def test_a_config_defined_again_replaces_the_first_one():
    class FlowerConfig(ModelConfig):
        pass

    def define_rose(default_petals):
        """Define the config, as a notebook cell does each time it runs."""

        class RoseConfig(FlowerConfig):
            model: Literal["rose"] = "rose"
            n_petals: int = default_petals

        return RoseConfig

    first, second = define_rose(5), define_rose(40)
    assert first is not second
    assert FlowerConfig.from_settings({"model": "rose"}).n_petals == 40


def test_loading_a_file(tmp_path):
    (tmp_path / "counter.yaml").write_text("model: big\nbatch_size: 2\n")
    config = CounterConfig.load(tmp_path / "counter.yaml")
    assert config == BigCounterConfig(batch_size=2)
    (tmp_path / "counter.yaml").write_text("model: bigg\n")
    with pytest.raises(ValueError, match=r"counter\.yaml.*did you mean big"):
        CounterConfig.load(tmp_path / "counter.yaml")


# =============================================================================
# The models
# =============================================================================


def test_every_model_has_a_config():
    assert DetectorConfig.get_config_classes() == {
        "dino_detrex": DinoDetrexConfig,
        "faster_rcnn_detectron2": FasterRCNNDetectron2Config,
        "retinanet_detectron2": RetinaNetDetectron2Config,
        "faster_rcnn_torchvision": FasterRCNNTorchvisionConfig,
        "retinanet_torchvision": RetinaNetTorchvisionConfig,
        "detectree2": Detectree2DetectorConfig,
        "deepforest": DeepForestConfig,
    }
    assert SegmenterConfig.get_config_classes() == {
        "sam": SamConfig,
        "sam2": Sam2Config,
        "sam3": Sam3Config,
        "mask_rcnn_detectron2": MaskRCNNDetectron2Config,
        "mask2former_detrex": Mask2FormerDetrexConfig,
        "detectree2": Detectree2SegmenterConfig,
        "rsprompter_anchor": RSPrompterAnchorConfig,
        "rsprompter_query": RSPrompterQueryConfig,
    }
    assert ClassifierConfig.get_config_classes() == {
        "resnet_torchvision": ResNetTorchvisionConfig,
        "swin_torchvision": SwinTorchvisionConfig,
        "vit_timm": ViTTimmConfig,
    }


def test_an_unknown_model_gives_the_names_of_all_the_models():
    expected = "can't be 'resnet'. It is one of: resnet_torchvision, swin_torchvision, vit_timm"
    with pytest.raises(ValueError, match=expected):
        ClassifierConfig.from_settings({"model": "resnet", "num_classes": 2})


# The settings of the public presets that are about the model, and one example of each other model.
EXAMPLES = [
    (
        DetectorConfig,
        {
            "model": "dino_detrex",
            "architecture": DINO,
            "checkpoint_path": "https://huggingface.co/CanopyRS/dino/model_best.pth",
            "image_size": [1024, 1777],
            "batch_size": 1,
            "num_classes": 1,
        },
    ),
    (
        DetectorConfig,
        {
            "model": "faster_rcnn_detectron2",
            "architecture": "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml",
            "image_size": 1333,
            "box_nms_thresh": 0.5,
            "box_score_thresh": 0.05,
            "box_predictions_per_image": 500,
        },
    ),
    (DetectorConfig, {"model": "deepforest", "checkpoint_path": "weecology/deepforest-tree"}),
    (DetectorConfig, {"model": "detectree2", "architecture": "mask_rcnn_R_101_FPN_3x.yaml"}),
    (DetectorConfig, {"model": "retinanet_torchvision", "architecture": "resnet50"}),
    (SegmenterConfig, {"model": "sam2", "architecture": "l", "box_batch_size": 50}),
    (SegmenterConfig, {"model": "sam3", "architecture": "l", "pp_down_scale_masks_px": None}),
    (SegmenterConfig, {"model": "mask_rcnn_detectron2", "architecture": "mask_rcnn_R_50.yaml"}),
    (SegmenterConfig, {"model": "mask2former_detrex", "architecture": "maskformer2_swin.py"}),
    (SegmenterConfig, {"model": "detectree2", "architecture": "mask_rcnn_R_101_FPN_3x.yaml"}),
    (SegmenterConfig, {"model": "rsprompter_query", "architecture": "rsprompter_query-whu.py"}),
    (
        ClassifierConfig,
        {"model": "resnet_torchvision", "architecture": "resnet50", "num_classes": 3},
    ),
    (
        ClassifierConfig,
        {
            "model": "vit_timm",
            "architecture": "vit_small_patch16_dinov3.lvd1689m",
            "num_classes": 2,
            "class_names": ["Abies", "Betula"],
            "n_cls_layers": 2,
        },
    ),
]


@pytest.mark.parametrize("task, settings", EXAMPLES)
def test_a_config_keeps_its_settings_when_saved_and_loaded(tmp_path, task, settings):
    config = task.from_settings(settings)
    saved = config.model_dump(mode="json")
    assert {name: saved[name] for name in settings} == settings
    config.save(tmp_path / "model.yaml")
    assert task.load(tmp_path / "model.yaml") == config


def test_detectree2_has_a_config_in_each_task():
    settings = {"model": "detectree2", "architecture": "mask_rcnn_R_101_FPN_3x.yaml"}
    assert type(DetectorConfig.from_settings(settings)) is Detectree2DetectorConfig
    assert type(SegmenterConfig.from_settings(settings)) is Detectree2SegmenterConfig


def test_segmenters_take_one_image_at_once_by_default():
    assert DinoDetrexConfig(architecture=DINO).batch_size == 8
    assert Sam2Config().batch_size == 1
    assert Mask2FormerDetrexConfig(architecture="maskformer2_swin.py").batch_size == 1


def test_models_take_rgb_images_by_default():
    assert Sam2Config().modalities == ["rgb"]
    config = DinoDetrexConfig(architecture=DINO, modalities=["rgb", "msi"])
    assert config.modalities == ["rgb", "msi"]


@pytest.mark.parametrize(
    "task, settings, message",
    [
        # settings of other models, and of the training
        (DetectorConfig, {"model": "deepforest", "image_size": 1024}, "unknown settings: image"),
        (SegmenterConfig, {"model": "sam3", "box_score_thresh": 0.5}, "unknown settings: box_sc"),
        (SegmenterConfig, {"model": "sam3", "lr": 0.1}, "unknown settings: lr"),
        # missing settings
        (DetectorConfig, {"model": "dino_detrex"}, "architecture"),
        (ClassifierConfig, {"model": "vit_timm", "architecture": "vit"}, "num_classes"),
        # wrong values
        (DetectorConfig, {"model": "deepforest", "batch_size": 0}, "batch_size"),
        (DetectorConfig, {"model": "deepforest", "modalities": []}, "modalities"),
        (
            DetectorConfig,
            {"model": "dino_detrex", "architecture": DINO, "image_size": [1777, 1024]},
            "the smallest size comes first",
        ),
        (DetectorConfig, {"model": "faster_rcnn_detectron2", "box_nms_thresh": 2}, "box_nms"),
        (SegmenterConfig, {"model": "sam", "architecture": "t"}, "architecture"),
        (SegmenterConfig, {"model": "sam2", "architecture": "h"}, "architecture"),
        (SegmenterConfig, {"model": "sam3", "architecture": "t"}, "architecture"),
        (SegmenterConfig, {"model": "sam2", "pp_simplify_tolerance": -1}, "pp_simplify"),
    ],
)
def test_wrong_settings(task, settings, message):
    with pytest.raises(ValueError, match=message):
        task.from_settings(settings)
