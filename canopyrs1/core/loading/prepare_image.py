"""Preparing the pixels of a tile or crop once they are read: those outside its AOI become black,
and it is skipped if it is mostly empty."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from rasterio.io import DatasetReader

from canopyrs1.core.aoi.assign import get_usable_mask
from canopyrs1.core.constants import Col
from canopyrs1.core.raster.read import get_alpha_band, should_skip
from canopyrs1.core.types import CRSLike


def get_bands_to_read(src: DatasetReader, bands: Sequence[int], needs_alpha: bool) -> list[int]:
    """Return the ``bands`` of an image, followed by the alpha band of its open file ``src`` if it
    is needed and there is one. It is only needed to skip empty images."""
    alpha_band = get_alpha_band(src) if needs_alpha else None
    if alpha_band is None:
        return list(bands)
    return [*bands, alpha_band]


def _has_skip_conditions(image: pd.Series) -> bool:
    return pd.notna(image.get(Col.SKIP_CONDITIONS))


def _black_out_outside_aoi(pixels: np.ndarray, image: pd.Series, crs: CRSLike | None) -> None:
    """Make the ``pixels`` of ``image`` that are outside its AOI black, if it has one."""
    if pd.notna(image.get(Col.AOI)):
        usable = get_usable_mask(image[Col.GEOMETRY], crs, image[Col.GEOREF])
        if usable is not None:
            np.copyto(pixels, 0, where=usable == 0)  # faster than pixels[:, usable == 0] = 0


def _is_skipped(pixels: np.ndarray, image: pd.Series) -> bool:
    """Return whether the skip conditions of ``image`` say to skip it. Its ``pixels`` are those of
    its bands, followed by those of the alpha band if there is one."""
    if not _has_skip_conditions(image):
        return False
    n_bands = len(image[Col.BANDS])
    has_alpha = len(pixels) > n_bands
    alpha = pixels[n_bands] if has_alpha else None
    return should_skip(pixels[:n_bands], image[Col.SKIP_CONDITIONS], alpha=alpha)


def prepare_image(
    pixels: np.ndarray,
    image: pd.Series,
    crs: CRSLike | None,
) -> np.ndarray | None:
    """Return the ``pixels`` of ``image`` with those outside its AOI in black, or None if it is to
    be skipped. ``image`` is a row of a tiles or crops table, and ``crs`` the CRS of that table.
    The pixels given are those of ``get_bands_to_read``; the alpha band isn't returned."""
    _black_out_outside_aoi(pixels, image, crs)
    if _is_skipped(pixels, image):
        return None
    n_bands = len(image[Col.BANDS])
    return pixels[:n_bands]
