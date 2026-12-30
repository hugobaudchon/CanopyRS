"""ImageBatches gives the models the same images as the old loader, on the pixels of the raster. The
old loader doesn't skip tiles."""

import numpy as np
import pandas as pd
import pytest

from canopyrs.engine.loader import image_loader

from canopyrs1.core.constants import Col
from canopyrs1.core.tables.imagery import Sources
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.models.batches import ImageBatches


@pytest.mark.parametrize("raster, tile_size", [("rgb_raster", 64), ("real_raster", 512)])
def test_same_images_as_the_old_loader(raster, tile_size, request):
    sources = Sources.from_paths(request.getfixturevalue(raster))
    tiles = grid_tiles(sources, tile_size=tile_size, tile_overlap=0.5)
    old_table = pd.DataFrame(
        {
            "image_id": tiles.df[Col.TILE_ID],
            "read_path": tiles.df[Col.SOURCE_PATH],
            "metadata": tiles.df[Col.GEOREF],
            "bands": tiles.df[Col.BANDS],
        }
    )
    old_images = {}
    for ids, images in image_loader(old_table, batch_size=4, num_workers=0):
        old_images.update(zip(ids, images))

    n_images = 0
    for ids, samples in ImageBatches(tiles, batch_size=4, device="cpu"):
        for tile_id, [image] in zip(ids, samples):
            old_image = old_images[tile_id]
            assert image.dtype == old_image.dtype
            # the old loader can round a pixel differently
            np.testing.assert_allclose(image.numpy(), old_image.numpy(), atol=1.01 / 255)
            n_images += 1
    assert n_images == len(old_images) == len(tiles)
