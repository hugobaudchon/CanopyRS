import time

import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError

from canopyrs1.core.raster.open import _RETRIES, open_raster
from canopyrs1.core.raster.validation import validate_rgb_raster


def test_a_local_file(rgb_raster):
    with open_raster(rgb_raster) as src, rasterio.open(rgb_raster) as expected:
        np.testing.assert_array_equal(src.read(), expected.read())


def test_a_busy_server_is_asked_again(rgb_raster, busy_server):
    # Both opening the raster and reading its pixels have requests refused.
    validate_rgb_raster(busy_server)
    with open_raster(busy_server) as src, rasterio.open(rgb_raster) as expected:
        np.testing.assert_array_equal(src.read(), expected.read())


def test_without_retries_a_busy_server_is_an_error(busy_server, monkeypatch):
    monkeypatch.setitem(_RETRIES, "GDAL_HTTP_MAX_RETRY", 0)
    with pytest.raises(RasterioIOError):
        open_raster(busy_server)


def test_a_missing_file_is_an_error_at_once(busy_server, tmp_path, monkeypatch):
    # Trying again wouldn't help: with these settings, it would take 10 s.
    monkeypatch.setitem(_RETRIES, "GDAL_HTTP_RETRY_DELAY", 10)
    start = time.perf_counter()
    for path in [tmp_path / "missing.tif", busy_server.replace("rgb.tif", "missing.tif")]:
        with pytest.raises(RasterioIOError):
            open_raster(path)
    assert time.perf_counter() - start < 5


def test_the_settings_do_not_change_the_rest_of_the_program(rgb_raster):
    with rasterio.Env():
        open_raster(rgb_raster).close()
        assert "GDAL_HTTP_MAX_RETRY" not in rasterio.env.getenv()
