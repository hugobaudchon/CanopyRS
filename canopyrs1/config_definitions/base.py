"""What every config shares: loading a preset or a YAML file, saving, and checking the settings."""

import difflib
import os
from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from typing_extensions import Self

from canopyrs1.core.types import PathLike

# The YAML files that come with the library, in folders such as detectors/ and pipelines/.
PRESETS_FOLDER = Path(__file__).parent.parent / "config_presets"


def list_presets() -> list[str]:
    """Return the names of the presets that come with the library, sorted. Each can be given to the
    ``load`` of its config: ``DetectorConfig.load("detectors/dino_swinL_multi_NQOS")``."""
    files = PRESETS_FOLDER.rglob("*.yaml")
    return sorted(file.relative_to(PRESETS_FOLDER).with_suffix("").as_posix() for file in files)


def find_config_file(name_or_path: PathLike) -> Path:
    """Return the YAML file of a preset, or the file given if it isn't one. ".yaml" can be left out
    of the name of a preset, and so can "pipelines/". A preset can also be a folder with a
    ``pipeline.yaml``. Raises a FileNotFoundError if there is no such preset or file, and a
    ValueError if the name is both a preset and another file."""
    name = os.fspath(name_or_path)
    preset_files = [
        PRESETS_FOLDER / name,
        PRESETS_FOLDER / f"{name}.yaml",
        PRESETS_FOLDER / "pipelines" / name,
        PRESETS_FOLDER / "pipelines" / f"{name}.yaml",
        PRESETS_FOLDER / name / "pipeline.yaml",
    ]
    presets = [file for file in preset_files if file.is_file()]
    own_file = Path(name).expanduser()

    if own_file.is_file():
        # the full path of a preset is also a file, but the same one
        if presets and not own_file.samefile(presets[0]):
            raise ValueError(
                f"{name!r} is both a preset ({presets[0]}) and a file ({own_file.resolve()}). "
                "Give the full path of the one you want."
            )
        return own_file
    if presets:
        return presets[0]
    raise FileNotFoundError(
        f"{name!r} isn't a preset or a file{did_you_mean(name, list_presets())}. "
        "list_presets() returns the names of the presets."
    )


def did_you_mean(name: str, known_names: Iterable[str]) -> str:
    """Return " (did you mean ...?)" with the known name closest to this one, or an empty text if
    none is close."""
    closest = difflib.get_close_matches(name, known_names, n=1)
    return f" (did you mean {closest[0]}?)" if closest else ""


class BaseConfig(BaseModel):
    """The settings of one step, checked when they are given and when they are changed.

    They can be given in Python, or loaded from a preset or a YAML file (see ``load``)::

        config = TilerizerConfig(tile_size=1024, ground_resolution=0.05)
        config = DetectorConfig.load("detectors/dino_swinL_multi_NQOS")
        config.batch_size = 8

    Unknown settings and wrong values raise a ValueError."""

    # a setting is described by the docstring under it
    model_config = ConfigDict(validate_assignment=True, use_attribute_docstrings=True)

    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown_settings(cls, settings: object) -> object:
        if not isinstance(settings, dict):
            return settings
        unknown = [str(name) for name in settings if name not in cls.model_fields]
        if unknown:
            with_hints = [name + did_you_mean(name, cls.model_fields) for name in unknown]
            raise ValueError(f"unknown settings: {', '.join(with_hints)}")
        return settings

    def __setattr__(self, name: str, value: object) -> None:
        # put the previous value back if the new one is refused: pydantic doesn't, when the value is
        # only wrong together with another setting
        previous = dict(self.__dict__)
        try:
            super().__setattr__(name, value)
        except ValidationError:
            self.__dict__.update(previous)
            raise

    @classmethod
    def from_settings(cls, settings: dict) -> Self:
        """Return the config with these ``settings``, such as those of a YAML file. Raises a
        ValueError if one of them is unknown or has a wrong value."""
        return cls.model_validate(settings)

    @classmethod
    def load(cls, name_or_path: PathLike) -> Self:
        """Return the config of a preset (see ``list_presets``) or of a YAML file. Raises a
        FileNotFoundError if there is no such preset or file, and a ValueError if the name is both
        a preset and another file, or if a setting is unknown or has a wrong value."""
        file = find_config_file(name_or_path)
        with open(file, encoding="utf-8") as stream:
            settings = yaml.safe_load(stream)
        if not isinstance(settings, dict):
            raise ValueError(f"{file} isn't a config: it needs lines such as 'batch_size: 8'")
        try:
            return cls.from_settings(settings)
        except ValueError as error:
            raise ValueError(f"In {file}: {error}") from error

    def save(self, path: PathLike) -> None:
        """Write every setting to a YAML file, including those left at their default value, so that
        it still gives the same config if a default changes. ``load`` reads it back."""
        settings = self.model_dump(mode="json")
        text = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
        Path(path).write_text(text, encoding="utf-8")
