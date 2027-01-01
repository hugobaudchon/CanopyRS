from dataclasses import fields

import pytest
from pydantic import ValidationError

from canopyrs1.config_definitions import tilerizer
from canopyrs1.config_definitions.tilerizer import CropTilerizerConfig, TilerizerConfig
from canopyrs1.core.constants import Col
from canopyrs1.core.tables.imagery import Sources
from canopyrs1.core.tiling.levels import TileLevel, grid_levels

# =============================================================================
# The tiles of one level
# =============================================================================


def test_the_settings_of_a_preset():
    config = TilerizerConfig(
        tile_type="tile", tile_size=1777, tile_overlap=0.75, ground_resolution=0.045
    )
    assert config.get_levels() == [TileLevel(1777, 0.75, 0.045, None)]


def test_the_default_level():
    assert TilerizerConfig().get_levels() == [TileLevel(1024, 0.5, None, None)]


def test_a_scale_factor():
    config = TilerizerConfig(tile_size=512, scale_factor=0.5)
    assert config.get_levels() == [TileLevel(512, 0.5, None, 0.5)]


# =============================================================================
# The tiles of several levels
# =============================================================================


def test_every_setting_of_a_level_is_in_the_config():
    assert tilerizer._LEVEL_SETTINGS == tuple(field.name for field in fields(TileLevel))


def test_a_single_value_is_for_every_level():
    config = TilerizerConfig(
        tile_size=1024, tile_overlap=0.25, ground_resolution=[0.03, 0.06, 0.12]
    )
    assert config.get_levels() == [
        TileLevel(1024, 0.25, 0.03, None),
        TileLevel(1024, 0.25, 0.06, None),
        TileLevel(1024, 0.25, 0.12, None),
    ]


def test_a_list_has_a_value_per_level():
    config = TilerizerConfig(
        tile_size=[1333, 1777], tile_overlap=[0.5, 0.75], ground_resolution=[0.04, 0.07]
    )
    assert config.get_levels() == [
        TileLevel(1333, 0.5, 0.04, None),
        TileLevel(1777, 0.75, 0.07, None),
    ]


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({"tile_size": [512, 1024]}, [TileLevel(512, 0.5), TileLevel(1024, 0.5)]),
        ({"tile_overlap": [0, 0.5]}, [TileLevel(1024, 0), TileLevel(1024, 0.5)]),
        (
            {"scale_factor": [1, 0.5]},
            [TileLevel(1024, 0.5, None, 1), TileLevel(1024, 0.5, None, 0.5)],
        ),
        # None: the pixels of the raster
        (
            {"ground_resolution": [None, 0.1]},
            [TileLevel(1024, 0.5, None), TileLevel(1024, 0.5, 0.1)],
        ),
        ({"ground_resolution": [0.05]}, [TileLevel(1024, 0.5, 0.05)]),
    ],
)
def test_any_setting_can_be_a_list(settings, expected):
    assert TilerizerConfig(**settings).get_levels() == expected


@pytest.mark.parametrize(
    "settings",
    [
        {"tile_size": [512, 1024], "ground_resolution": [0.03, 0.06, 0.12]},
        {"tile_size": [512], "ground_resolution": [0.03, 0.06]},
        {"tile_overlap": [0.5, 0.5, 0.5], "scale_factor": [1, 0.5]},
    ],
)
def test_lists_of_different_lengths(settings):
    with pytest.raises(ValidationError, match="the same length: {"):
        TilerizerConfig(**settings)


def test_the_levels_of_a_config_give_tiles(rgb_raster):
    # 256 x 256 pixels of 1 m: 4 rows of 4 fine tiles, and 2 rows of 2 coarse ones.
    config = TilerizerConfig(tile_size=64, tile_overlap=0, ground_resolution=[1, 2])
    tiles = grid_levels(Sources.from_paths(rgb_raster), config.get_levels())
    assert list(tiles.df[Col.GROUND_RESOLUTION]) == [1] * 16 + [2] * 4


# =============================================================================
# Loading, saving and changing the tiles' settings
# =============================================================================


def test_levels_in_a_yaml_file(tmp_path):
    (tmp_path / "tilerizer.yaml").write_text(
        "tile_type: tile\ntile_size: 1024\nground_resolution: [0.03, null, 1e-1]\n"
    )
    config = TilerizerConfig.load(tmp_path / "tilerizer.yaml")
    assert [level.ground_resolution for level in config.get_levels()] == [0.03, None, 0.1]


@pytest.mark.parametrize(
    "settings",
    [
        {"tile_size": 1777, "ground_resolution": 0.045, "save_tiles_to_disk": True},
        {"tile_size": [1333, 1777], "ground_resolution": [0.04, 0.07]},
        {"scale_factor": [1, 0.5]},
    ],
)
def test_a_saved_config_is_loaded_back(tmp_path, settings):
    config = TilerizerConfig(**settings)
    config.save(tmp_path / "tilerizer.yaml")
    assert TilerizerConfig.load(tmp_path / "tilerizer.yaml") == config


def test_changing_the_number_of_levels():
    config = TilerizerConfig(ground_resolution=0.05)
    config.ground_resolution = [0.05, 0.1]
    assert len(config.get_levels()) == 2
    with pytest.raises(ValidationError, match="the same length"):
        config.tile_size = [512, 1024, 2048]
    assert config.tile_size == 1024


# =============================================================================
# A ground resolution and a scale factor
# =============================================================================


@pytest.mark.parametrize("config_class", [TilerizerConfig, CropTilerizerConfig])
def test_not_both_a_ground_resolution_and_a_scale_factor(config_class):
    with pytest.raises(ValidationError, match="not both"):
        config_class(ground_resolution=0.05, scale_factor=0.5)
    # even one that changes nothing
    with pytest.raises(ValidationError, match="not both"):
        config_class(ground_resolution=0.05, scale_factor=1.0)


@pytest.mark.parametrize(
    "ground_resolution, scale_factor",
    [
        ([0.05, 0.1], 0.5),
        (0.05, [1, 0.5]),
        ([0.05, 0.1], [1, 0.5]),
        ([0.05, None], [None, 0.5]),  # not even at different levels
    ],
)
def test_not_both_with_levels(ground_resolution, scale_factor):
    with pytest.raises(ValidationError, match="not both"):
        TilerizerConfig(ground_resolution=ground_resolution, scale_factor=scale_factor)


def test_not_both_in_a_yaml_file(tmp_path):
    (tmp_path / "tilerizer.yaml").write_text("ground_resolution: 0.05\nscale_factor: 0.5\n")
    with pytest.raises(ValueError, match=r"(?s)tilerizer\.yaml.*not both"):
        TilerizerConfig.load(tmp_path / "tilerizer.yaml")


@pytest.mark.parametrize("config_class", [TilerizerConfig, CropTilerizerConfig])
def test_changing_from_a_ground_resolution_to_a_scale_factor(config_class):
    config = config_class(ground_resolution=0.05)
    with pytest.raises(ValidationError, match="not both"):
        config.scale_factor = 0.5
    assert config.scale_factor is None

    config.ground_resolution = None
    config.scale_factor = 0.5
    assert config == config_class(scale_factor=0.5)


# =============================================================================
# Wrong settings
# =============================================================================


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"tile_size": 0}, "tile_size"),
        ({"tile_size": [512, 0]}, "tile_size"),
        ({"tile_size": []}, "tile_size"),
        ({"tile_size": None}, "tile_size"),
        ({"tile_size": [512, None]}, "tile_size"),
        ({"tile_overlap": 1}, "tile_overlap"),
        ({"tile_overlap": [0.5, 1]}, "tile_overlap"),
        ({"tile_overlap": -0.1}, "tile_overlap"),
        ({"ground_resolution": 0}, "ground_resolution"),
        ({"ground_resolution": [0.05, -0.1]}, "ground_resolution"),
        ({"ground_resolution": []}, "ground_resolution"),
        ({"scale_factor": 0}, "scale_factor"),
        ({"scale_factor": [1, 0]}, "scale_factor"),
        ({"ignore_black_white_alpha_tiles_threshold": -1}, "ignore_black_white_alpha"),
        ({"ground_resolutions": [0.05]}, r"did you mean ground_resolution\?"),
        ({"tile_type": "polygon"}, "crop_tilerizer"),
        ({"tile_type": "labeled"}, "tile_type"),
    ],
)
def test_wrong_settings(settings, message):
    with pytest.raises(ValidationError, match=message):
        TilerizerConfig(**settings)


# =============================================================================
# The crops
# =============================================================================


def test_crops_of_a_fixed_or_variable_size():
    fixed = CropTilerizerConfig(tile_size=512, ground_resolution=0.02)
    assert not fixed.use_variable_tile_size
    variable = CropTilerizerConfig(tile_size=None, use_variable_tile_size=True, min_tile_size=64)
    assert variable.tile_size is None


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"tile_size": None}, "use_variable_tile_size"),
        ({"min_tile_size": 0}, "min_tile_size"),
        ({"variable_tile_size_pixel_buffer": -1}, "variable_tile_size_pixel_buffer"),
        ({"min_intersection_ratio": 1.5}, "min_intersection_ratio"),
        ({"ground_resolution": 0}, "ground_resolution"),
        ({"ground_resolution": [0.05, 0.1]}, "ground_resolution"),  # crops have no levels
        ({"scale_factor": 0}, "scale_factor"),
        ({"tile_overlap": 0.5}, "unknown settings: tile_overlap"),
    ],
)
def test_wrong_crop_settings(settings, message):
    with pytest.raises(ValidationError, match=message):
        CropTilerizerConfig(**settings)
