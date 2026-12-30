"""Reading the pixels of one tile or crop, the same way for the files written to disk and for the
models that read windows directly from the source."""

import numpy as np
import pandas as pd
from rasterio.io import DatasetReader

from canopyrs1.core.aoi.assign import get_usable_mask
from canopyrs1.core.constants import Col
from canopyrs1.core.raster.read import get_alpha_band, read_window, should_skip
from canopyrs1.core.types import CRSLike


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
    # get the image's skip conditions, if it has any
    conditions = image.get(Col.SKIP_CONDITIONS)
    if pd.isna(conditions):
        conditions = None

    # choose the bands to read: the alpha band is only needed to skip empty images
    image_bands = list(image[Col.BANDS])
    alpha_band = get_alpha_band(src) if conditions else None
    if all_bands:
        bands_to_read = list(range(1, src.count + 1))
    elif alpha_band is not None:
        bands_to_read = [*image_bands, alpha_band]
    else:
        bands_to_read = image_bands
    pixels = read_window(src, image[Col.GEOREF], bands_to_read)

    # black out the pixels outside the AOI
    if pd.notna(image.get(Col.AOI)):
        usable = get_usable_mask(image[Col.GEOMETRY], crs, image[Col.GEOREF])
        pixels[:, usable == 0] = 0

    # separate the image's bands and the alpha band
    row_of_band = {band: row for row, band in enumerate(bands_to_read)}
    image_rows = [row_of_band[band] for band in image_bands]
    image_pixels = pixels[image_rows]
    alpha = pixels[row_of_band[alpha_band]] if alpha_band is not None else None

    # skip the image if it is mostly empty
    if should_skip(image_pixels, conditions, alpha=alpha):
        return None

    return pixels if all_bands else image_pixels
