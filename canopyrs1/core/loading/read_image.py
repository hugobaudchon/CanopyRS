"""Reading the pixels of one tile or crop, and preparing them: the pixels outside its AOI become
black, and it is skipped if it is mostly empty. The image loader prepares its images in the same
way (see ``prepare_image``)."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from rasterio.io import DatasetReader

from canopyrs1.core.aoi.assign import get_usable_mask
from canopyrs1.core.constants import Col
from canopyrs1.core.raster.read import get_alpha_band, read_window, should_skip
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
        pixels[:, usable == 0] = 0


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


def read_image(
    src: DatasetReader,
    image: pd.Series,
    crs: CRSLike | None,
    *,
    all_bands: bool = False,
) -> np.ndarray | None:
    """Return the pixels of ``image``, as an array of shape (bands, height, width), or None if it is
    to be skipped. The pixels outside its AOI, if it has one, are black.

    An image is only skipped if it has ``skip_conditions`` (see ``should_skip``). Its ``bands``,
    and the file's alpha band if it has one, decide whether a pixel is empty.

    - ``src``: the open raster file to read the image from.
    - ``image``: a row of a tiles or crops table, and ``crs`` the CRS of that table.
    - ``all_bands``: return every band of the file, instead of only the image's ``bands``."""
    bands = get_bands_to_read(src, image[Col.BANDS], needs_alpha=_has_skip_conditions(image))
    if not all_bands:
        pixels = read_window(src, image[Col.GEOREF], bands)
        return prepare_image(pixels, image, crs)

    # read every band, but only check the image's own to skip it
    pixels = read_window(src, image[Col.GEOREF])
    _black_out_outside_aoi(pixels, image, crs)
    own_pixels = pixels[[band - 1 for band in bands]]
    return None if _is_skipped(own_pixels, image) else pixels
