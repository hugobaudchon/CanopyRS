import pytest
import yaml
from pydantic import ValidationError, model_validator

from canopyrs1.config_definitions import base
from canopyrs1.config_definitions.base import BaseConfig, find_config_file, list_presets


class TreeConfig(BaseConfig):
    """A config for the tests."""

    species: str
    height: float = 10.0
    """How high the tree is, in metres."""
    branch_lengths: tuple[int, ...] = (1, 2)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_moss(self):
        if self.species == "moss" and self.height > 1:
            raise ValueError("moss is never this high")
        return self


@pytest.fixture
def presets(tmp_path, monkeypatch):
    """Use a folder with four presets, and return it."""
    folder = tmp_path / "presets"
    for name in ("trees/oak", "pipelines/forest", "pipelines/v1.5_trees", "old/tropical/pipeline"):
        file = folder / f"{name}.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"species: {name}\n")
    monkeypatch.setattr(base, "PRESETS_FOLDER", folder)
    return folder


# =============================================================================
# Finding presets and files
# =============================================================================


@pytest.mark.parametrize(
    "name, expected",
    [
        ("trees/oak.yaml", "trees/oak"),
        ("trees/oak", "trees/oak"),
        ("forest.yaml", "pipelines/forest"),  # a pipeline doesn't need its folder
        ("forest", "pipelines/forest"),
        ("pipelines/forest", "pipelines/forest"),
        ("v1.5_trees", "pipelines/v1.5_trees"),  # a dot isn't always an extension
        ("old/tropical", "old/tropical/pipeline"),  # a folder with a pipeline.yaml
        ("old/tropical/pipeline.yaml", "old/tropical/pipeline"),
    ],
)
def test_every_way_to_name_a_preset(presets, name, expected):
    assert find_config_file(name) == presets / f"{expected}.yaml"


def test_a_file_of_the_user(presets, tmp_path, monkeypatch):
    file = tmp_path / "mine.yaml"
    file.write_text("species: elm\n")
    assert find_config_file(file) == file
    assert find_config_file(str(file)) == file
    monkeypatch.chdir(tmp_path)
    assert find_config_file("mine.yaml").resolve() == file.resolve()
    monkeypatch.setenv("HOME", str(tmp_path))
    assert find_config_file("~/mine.yaml") == file


def test_a_name_that_is_both_a_preset_and_another_file(presets, tmp_path, monkeypatch):
    file = tmp_path / "forest.yaml"
    file.write_text("species: elm\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="both a preset .* and a file .* full path"):
        find_config_file("forest.yaml")
    preset = presets / "pipelines" / "forest.yaml"
    assert find_config_file(file) == file
    assert find_config_file(preset) == preset


def test_a_preset_named_from_inside_the_presets_folder(presets, monkeypatch):
    # The preset and the file are the same one, so there is nothing to choose.
    monkeypatch.chdir(presets)
    assert TreeConfig.load("trees/oak.yaml").species == "trees/oak"


def test_a_preset_that_does_not_exist(presets):
    with pytest.raises(FileNotFoundError, match=r"'trees/oka' .* \(did you mean trees/oak\?\)"):
        find_config_file("trees/oka")
    with pytest.raises(FileNotFoundError, match="'xyz' isn't a preset or a file. list_presets"):
        find_config_file("xyz")
    with pytest.raises(FileNotFoundError):
        find_config_file("trees")  # a folder without a pipeline.yaml


def test_every_preset_listed_can_be_loaded(presets):
    names = list_presets()
    assert names == [
        "old/tropical/pipeline",
        "pipelines/forest",
        "pipelines/v1.5_trees",
        "trees/oak",
    ]
    for name in names:
        assert TreeConfig.load(name).species == name


# =============================================================================
# Loading and saving
# =============================================================================


def test_a_saved_config_is_loaded_back(tmp_path):
    config = TreeConfig(species="érable", height=12.5, branch_lengths=(3, 4, 5))
    config.save(tmp_path / "tree.yaml")
    assert TreeConfig.load(tmp_path / "tree.yaml") == config


def test_the_saved_file_has_every_setting_in_order(tmp_path):
    TreeConfig(species="oak").save(tmp_path / "tree.yaml")
    lines = (tmp_path / "tree.yaml").read_text().splitlines()
    assert lines == ["species: oak", "height: 10.0", "branch_lengths:", "- 1", "- 2", "notes: null"]


def test_a_number_in_scientific_notation(tmp_path):
    # YAML reads 1e-4 as text.
    (tmp_path / "tree.yaml").write_text("species: moss\nheight: 1e-4\n")
    assert TreeConfig.load(tmp_path / "tree.yaml").height == 0.0001


@pytest.mark.parametrize("text", ["", "- oak\n- elm\n", "oak"])
def test_a_file_without_settings(tmp_path, text):
    (tmp_path / "tree.yaml").write_text(text)
    with pytest.raises(ValueError, match="tree.yaml isn't a config"):
        TreeConfig.load(tmp_path / "tree.yaml")


def test_an_error_in_a_file_says_which_file(tmp_path):
    (tmp_path / "tree.yaml").write_text("species: oak\nheight: tall\n")
    with pytest.raises(ValueError, match=r"(?s)tree\.yaml.*height.*valid number"):
        TreeConfig.load(tmp_path / "tree.yaml")
    (tmp_path / "tree.yaml").write_text("species: oak\nheigth: 20\n")
    with pytest.raises(ValueError, match=r"(?s)tree\.yaml.*heigth \(did you mean height\?\)"):
        TreeConfig.load(tmp_path / "tree.yaml")
    (tmp_path / "tree.yaml").write_text("species: [oak\n")
    with pytest.raises(yaml.YAMLError, match="tree.yaml"):
        TreeConfig.load(tmp_path / "tree.yaml")


# =============================================================================
# Checking the settings
# =============================================================================


def test_wrong_or_missing_values():
    with pytest.raises(ValidationError, match="height"):
        TreeConfig(species="oak", height="tall")
    with pytest.raises(ValidationError, match="species"):
        TreeConfig()


def test_settings_are_checked_when_they_are_changed():
    config = TreeConfig(species="oak")
    config.height = 15
    assert config.height == 15.0
    with pytest.raises(ValidationError, match="height"):
        config.height = "tall"
    assert config.height == 15.0
    with pytest.raises(ValueError, match="heigth"):
        config.heigth = 20


def test_a_change_refused_because_of_another_setting_is_undone():
    config = TreeConfig(species="moss", height=0.5)
    with pytest.raises(ValidationError, match="never this high"):
        config.height = 15
    assert config == TreeConfig(species="moss", height=0.5)


def test_one_error_for_all_the_unknown_settings():
    expected = r"unknown settings: heigth \(did you mean height\?\), colour"
    with pytest.raises(ValidationError, match=expected):
        TreeConfig(species="oak", heigth=20, colour="green")


def test_the_description_of_a_setting_is_its_docstring():
    description = TreeConfig.model_fields["height"].description
    assert description == "How high the tree is, in metres."
