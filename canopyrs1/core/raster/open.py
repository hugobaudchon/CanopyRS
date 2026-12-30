"""Opening a raster, from the disk or from the cloud."""

import rasterio
from rasterio.io import DatasetReader

from canopyrs1.core.types import PathLike

# How GDAL tries again when a server is busy or drops the connection: up to 5 times, after about 1,
# 2, 4, 8 and 16 seconds.
_RETRIES = {"GDAL_HTTP_MAX_RETRY": 5, "GDAL_HTTP_RETRY_DELAY": 1}


def open_raster(path: PathLike) -> DatasetReader:
    """Open the raster ``path``, a local file or a URL, to read it: ``with open_raster(path) as
    src``. Use it instead of ``rasterio.open``: after a network error, opening the raster and
    reading its pixels are tried again a few times. Raises a RasterioIOError if it still fails."""
    # GDAL keeps these settings for as long as the raster is open
    with rasterio.Env.from_defaults(**_RETRIES):
        return rasterio.open(path)
