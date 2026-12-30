"""write_tiles writes the files geodataset's RasterTilerizer writes for the real crop: the same
names but for the tile ids, the same georeferencing, and, without resampling, the same pixels.

No tile is skipped here: test_skip.py compares which tiles are."""

import os
from contextlib import redirect_stdout

import geopandas as gpd
import numpy as np
import pytest
import rasterio

from geodataset.aoi import AOIFromPackageConfig
from geodataset.tilerize import RasterTilerizer

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.tables.imagery import Sources
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.core.tiling.write_tiles import write_tiles

RESOLUTIONS = [dict(), dict(scale_factor=0.5), dict(ground_resolution=0.1)]


def _by_name(folder):
    """Return the .tif files in ``folder`` and its subfolders, by name without the tile id."""
    return {path.stem.rsplit("_", 1)[0]: path for path in folder.rglob("*.tif")}


@pytest.mark.parametrize("resolution", RESOLUTIONS)
def test_same_files_as_geodataset(resolution, real_raster, tmp_path):
    # an AOI around the whole raster
    sources = Sources.from_paths(real_raster)
    area = sources.df.geometry[0].buffer(10).envelope
    aoi = tmp_path / "train.gpkg"
    gpd.GeoDataFrame(geometry=[area], crs=sources.df.crs).to_file(aoi)
    grid = dict(tile_size=512, tile_overlap=0.25, **resolution)

    # geodataset
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        tilerizer = RasterTilerizer(
            raster_path=real_raster,
            output_path=tmp_path / "geodataset",
            aois_config=AOIFromPackageConfig({"train": aoi}),
            ignore_black_white_alpha_tiles_threshold=1.0,
            temp_dir=tmp_path,
            **grid,
        )
        tilerizer.generate_tiles()
    old = _by_name(tmp_path / "geodataset")

    # canopyrs1
    tiles = grid_tiles(sources, **grid)
    tiles = assign_to_aois(tiles, load_aois({"train": aoi}, tiles.df.crs))
    write_tiles(tiles, tmp_path / "canopyrs1", **resolution)
    new = _by_name(tmp_path / "canopyrs1")

    assert len(old) > 1
    assert set(new) == set(old)
    for name in old:
        with rasterio.open(old[name]) as old_file, rasterio.open(new[name]) as new_file:
            assert new_file.crs == old_file.crs
            assert new_file.colorinterp == old_file.colorinterp
            assert new_file.dtypes == old_file.dtypes
            assert new_file.shape == old_file.shape
            np.testing.assert_allclose(
                list(new_file.transform), list(old_file.transform), atol=1e-6
            )
            if not resolution:
                np.testing.assert_array_equal(new_file.read(), old_file.read())
