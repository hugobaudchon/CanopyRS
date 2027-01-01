"""The configs of the two steps that cut images: ``tilerizer`` cuts the sources into tiles, and
``crop_tilerizer`` cuts a crop around each object."""

from typing import Annotated, Literal, TypeVar

from pydantic import Field, PositiveFloat, PositiveInt, field_validator, model_validator
from typing_extensions import Self

from canopyrs1.config_definitions.base import BaseConfig
from canopyrs1.core.tiling.levels import TileLevel

# A setting of the tiles: one value for every level, or a list with one value per level.
Value = TypeVar("Value")
OneOrPerLevel = Value | Annotated[list[Value], Field(min_length=1)]

Overlap = Annotated[float, Field(ge=0, lt=1)]

# The settings that each level has its own value of. They are the fields of TileLevel.
_LEVEL_SETTINGS = ("tile_size", "tile_overlap", "ground_resolution", "scale_factor")


def _check_resolution(ground_resolution: object, scale_factor: object) -> None:
    """Raise a ValueError if both are given, as each of them sets the pixel size."""
    if ground_resolution is not None and scale_factor is not None:
        raise ValueError("give either ground_resolution or scale_factor, not both")


class TilerizerConfig(BaseConfig):
    """The ``tilerizer`` step: how to cut the sources into tiles.

    The same ground can be cut at several levels, for example in fine tiles for small trees and
    coarse ones for large trees. For this, give a list with one value per level. A setting with a
    single value has it at every level::

        TilerizerConfig(tile_size=1777, tile_overlap=0.75, ground_resolution=0.045)
        TilerizerConfig(tile_size=1024, ground_resolution=[0.03, 0.06, 0.12])
        TilerizerConfig(tile_size=[1333, 1777], ground_resolution=[0.04, 0.07])

    With the same size and overlap, and resolutions that are multiples of the finest one, the tiles
    of the levels line up."""

    tile_type: Literal["tile"] = "tile"
    """How the sources are cut. "tile", a grid of square tiles, is the only way for now."""

    tile_size: OneOrPerLevel[PositiveInt] = 1024
    """The width and height of a tile, in pixels."""

    tile_overlap: OneOrPerLevel[Overlap] = 0.5
    """How much of a tile the next one also covers: 0.5 is half of it."""

    ground_resolution: OneOrPerLevel[PositiveFloat | None] = None
    """The pixel size wanted, in metres. With None, the rasters keep their own. A list has one value
    per level, and not one per source as in ``grid_tiles``."""

    scale_factor: OneOrPerLevel[PositiveFloat | None] = None
    """Only for a single raster, in place of ``ground_resolution``: its width and height are
    multiplied by it, so 0.5 gives pixels twice as large."""

    cover_all_sources: bool = False
    """Whether to also tile the parts of the other sources that the main one doesn't cover."""

    ignore_black_white_alpha_tiles_threshold: float = Field(0.8, ge=0)
    """Skip the tiles with at least this share of empty pixels (black, white or transparent). With
    1 or more, no tile is skipped."""

    save_tiles_to_disk: bool = False
    """Whether to write the tiles to files. The models don't need them."""

    @field_validator("tile_type", mode="before")
    @classmethod
    def _explain_polygon(cls, tile_type: object) -> object:
        if tile_type == "polygon":
            raise ValueError("use a 'crop_tilerizer' step, without tile_type, to crop objects")
        return tile_type

    @model_validator(mode="after")
    def _check_levels(self) -> Self:
        _check_resolution(self.ground_resolution, self.scale_factor)
        lengths = self._get_list_lengths()
        if len(set(lengths.values())) > 1:
            raise ValueError(f"the lists need one value per level, so the same length: {lengths}")
        return self

    def _get_list_lengths(self) -> dict[str, int]:
        """Return the length of each setting of the levels that is a list."""
        lengths = {}
        for name in _LEVEL_SETTINGS:
            value = getattr(self, name)
            if isinstance(value, list):
                lengths[name] = len(value)
        return lengths

    def get_levels(self) -> list[TileLevel]:
        """Return the levels to cut the tiles at, for ``grid_levels``: a single one if no setting is
        a list."""
        n_levels = max(self._get_list_lengths().values(), default=1)
        levels = []
        for number in range(n_levels):
            # take the value of each setting at this level
            settings = {}
            for name in _LEVEL_SETTINGS:
                value = getattr(self, name)
                settings[name] = value[number] if isinstance(value, list) else value
            levels.append(TileLevel(**settings))
        return levels


class CropTilerizerConfig(BaseConfig):
    """The ``crop_tilerizer`` step: how to cut a square crop around each object."""

    tile_size: PositiveInt | None = 1024
    """The width and height of a crop, in pixels. With ``use_variable_tile_size``, it is the largest
    size allowed, and None means no limit."""

    use_variable_tile_size: bool = False
    """Whether each crop is just large enough for its object, instead of always ``tile_size``."""

    variable_tile_size_pixel_buffer: int = Field(5, ge=0)
    """With ``use_variable_tile_size``, the pixels added on each side of the object."""

    min_tile_size: PositiveInt | None = None
    """With ``use_variable_tile_size``, the smallest size allowed, in pixels."""

    ground_resolution: PositiveFloat | None = None
    """The pixel size wanted, in metres. By default, the rasters keep their own."""

    scale_factor: PositiveFloat | None = None
    """Only for a single raster, in place of ``ground_resolution`` (see ``TilerizerConfig``)."""

    min_intersection_ratio: float = Field(0.0, ge=0, le=1)
    """Leave out the objects with less than this share of their area inside the raster."""

    save_tiles_to_disk: bool = False
    """Whether to write the crops to files. The models don't need them."""

    @model_validator(mode="after")
    def _check_sizes(self) -> Self:
        _check_resolution(self.ground_resolution, self.scale_factor)
        if self.tile_size is None and not self.use_variable_tile_size:
            raise ValueError("tile_size can only be None with use_variable_tile_size")
        return self
