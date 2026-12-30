"""Reading the pixels of any image, described by its georef, from a raster file, and telling
whether they are worth keeping."""

import math
from collections.abc import Sequence

import numpy as np
from affine import Affine
from pyproj import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.io import DatasetReader
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from canopyrs1.core.geometry.georef import Georef
from canopyrs1.core.types import CRSLike

_KNOWN_SKIP_CONDITIONS = {"ignore_black_white_alpha_tiles_threshold"}


def _same_crs(a: CRSLike | None, b: CRSLike | None) -> bool:
    """Return whether the CRSs ``a`` and ``b`` (strings, CRS objects or None) are the same."""
    if a is None or b is None:
        return a is None and b is None
    return CRS.from_user_input(a) == CRS.from_user_input(b)


def _is_rotated(transform: Sequence[float]) -> bool:
    """Return whether a six-number transform turns the image, so its rows don't run east-west."""
    return transform[1] != 0 or transform[3] != 0


def _find_window(src: DatasetReader, georef: Georef) -> Window:
    """Return where the image described by ``georef`` is, in the pixels of the raster ``src``. They
    are in the same CRS, and neither is rotated. The window's numbers aren't whole if the pixels of
    the image don't line up with those of the raster."""
    a, _, x, _, e, y = georef["transform"]
    col, row = ~src.transform * (x, y)
    width = georef["width"] * a / src.transform.a
    height = georef["height"] * e / src.transform.e

    # remove the rounding errors, so that pixels that line up are read as they are
    return Window(round(col, 6), round(row, 6), round(width, 6), round(height, 6))


def _find_inside(start: float, length: float, n_pixels: int, raster_length: int) -> slice:
    """Return which pixels of an image have their centre inside the raster, along its width or its
    height. The image has ``n_pixels``, and goes from ``start`` to ``start + length`` in the pixels
    of the raster, which has ``raster_length`` of them."""
    pixel_size = length / n_pixels
    first_inside = math.ceil(-start / pixel_size - 0.5)
    last_inside = math.floor((raster_length - start) / pixel_size - 0.5)

    # keep only the pixels of the image: there are none if it is entirely outside the raster
    first = max(first_inside, 0)
    end = min(last_inside + 1, n_pixels)
    return slice(first, max(first, end))


def _read_in_same_crs(
    src: DatasetReader,
    georef: Georef,
    bands: list[int],
    fill: float,
) -> np.ndarray:
    """Return the pixels of the image described by ``georef``, which is in the CRS of ``src``, with
    neither rotated. They are resampled if they don't line up with those of the raster. Pixels
    outside the raster are ``fill``."""
    n_rows, n_cols = georef["height"], georef["width"]
    pixels = np.full((len(bands), n_rows, n_cols), fill, dtype=src.dtypes[bands[0] - 1])

    # find the pixels that are inside the raster
    window = _find_window(src, georef)
    rows = _find_inside(window.row_off, window.height, n_rows, src.height)
    cols = _find_inside(window.col_off, window.width, n_cols, src.width)
    inside = pixels[:, rows, cols]
    if inside.size == 0:
        return pixels

    # find the part of the raster they cover. A pixel cut by the edge can be half outside: leaving
    # that half out moves the pixels near the edge by less than half of one
    row_size, col_size = window.height / n_rows, window.width / n_cols
    top = max(window.row_off + rows.start * row_size, 0)
    left = max(window.col_off + cols.start * col_size, 0)
    bottom = min(window.row_off + rows.stop * row_size, src.height)
    right = min(window.col_off + cols.stop * col_size, src.width)

    # read them, resampled if needed
    inside[:] = src.read(
        bands,
        window=Window(left, top, right - left, bottom - top),
        out_shape=inside.shape,
        resampling=Resampling.bilinear,
    )
    return pixels


def read_window(
    src: DatasetReader,
    georef: Georef,
    bands: Sequence[int] | None = None,
) -> np.ndarray:
    """Return the pixels of the image described by ``georef``, read from the raster ``src`` (an open
    rasterio dataset), as an array of shape (bands, height, width) in the raster's dtype.

    The image can be any window of the raster, resampled or reprojected (see
    ``get_resampled_georef`` and ``window_georef``):

    - on the raster's own pixels, they are read as they are;
    - in the raster's CRS at another resolution, they are resampled with bilinear interpolation;
    - in another CRS, or rotated, they are reprojected, with bilinear interpolation.

    Pixels outside the raster are its nodata value, or 0 if it has none. ``bands`` are the band
    numbers to read, starting at 1; None reads them all.
    """
    # choose the bands and the value outside the raster
    bands = list(bands) if bands is not None else list(range(1, src.count + 1))
    fill = src.nodata if src.nodata is not None else 0

    # reproject if the CRS differs, or if either is rotated
    reproject = (
        not _same_crs(src.crs, georef["crs"])
        or _is_rotated(src.transform)
        or _is_rotated(georef["transform"])
    )
    if reproject:
        vrt = WarpedVRT(
            src,
            crs=georef["crs"],
            transform=Affine(*georef["transform"]),
            width=georef["width"],
            height=georef["height"],
            resampling=Resampling.bilinear,
        )
        with vrt:
            return vrt.read(bands)

    return _read_in_same_crs(src, georef, bands, fill)


def get_alpha_band(src: DatasetReader) -> int | None:
    """Return the number (starting at 1) of the alpha band of the raster ``src``, an open rasterio
    dataset, or None if it has none."""
    for number, colour in enumerate(src.colorinterp, start=1):
        if colour == ColorInterp.alpha:
            return number
    return None


def check_skip_conditions(conditions: dict | None) -> None:
    """Raise a ValueError if ``conditions`` has a key that ``should_skip`` doesn't know."""
    unknown_conditions = set(conditions or {}) - _KNOWN_SKIP_CONDITIONS
    if unknown_conditions:
        raise ValueError(
            f"Unknown skip conditions {sorted(unknown_conditions)}, "
            f"expected {sorted(_KNOWN_SKIP_CONDITIONS)}"
        )


def should_skip(
    pixels: np.ndarray,
    conditions: dict | None,
    alpha: np.ndarray | None = None,
) -> bool:
    """Return whether an image should be skipped, given its ``pixels`` (bands, height, width) and
    the ``conditions`` it must meet.

    A pixel is empty when it is black (0 in every band), white (255 in every band) or transparent
    (0 in ``alpha``, the image's alpha band as a (height, width) array, if it has one). Pixels
    outside the raster are read as 0, so they count as empty too.

    ``conditions`` is a dict: {"ignore_black_white_alpha_tiles_threshold": 0.75} skips the image
    when at least 75% of its pixels are empty; a threshold of 1 or more never skips. None or an
    empty dict never skips either. Raises a ValueError for any other key.
    """
    # check the conditions
    check_skip_conditions(conditions)
    if not conditions:
        return False
    threshold = conditions["ignore_black_white_alpha_tiles_threshold"]
    if threshold >= 1:
        return False

    # count the empty pixels
    empty = np.all(pixels == 0, axis=0) | np.all(pixels == 255, axis=0)
    if alpha is not None:
        empty |= alpha == 0
    return bool(empty.mean() >= threshold)
