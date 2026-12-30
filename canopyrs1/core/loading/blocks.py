"""Reading a table of images in large blocks, so that no pixel is read twice.

Tiles overlap: reading them one by one would read and resample the pixels they share again for
each tile. Instead, each raster is cut into large blocks that don't overlap. Each block is read
once, and each image is put together from the blocks it touches.

``plan_reads`` finds the blocks, ``read_block`` reads one, and ``assemble_image`` puts an image
together.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from affine import Affine
from rasterio.windows import Window
from rasterio.windows import union as get_window_around

from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, window_georef
from canopyrs1.core.loading.read_image import get_bands_to_read
from canopyrs1.core.raster.open import open_raster
from canopyrs1.core.raster.read import read_window
from canopyrs1.core.tables.imagery import Imagery

# The width and height of a block, in pixels of the images, so after resampling. For a raster stored
# in strips, only the height counts: a block is as wide as its images (see _get_block_shape). In
# tests1/benchmarks/loading.py, 4096 was slower for a raster on the cloud.
BLOCK_SIZE = 2048


@dataclass(frozen=True, eq=False)
class Block:
    """A part of a raster file, to read at once.

    - ``path``: the file.
    - ``window``: where the block is, in the pixels its images share.
    - ``georef``: the georef of the block.
    - ``bands``: the band numbers to read.
    - ``needs_alpha``: whether to read the file's alpha band too, if it has one."""

    path: str
    window: Window
    georef: Georef
    bands: tuple[int, ...]
    needs_alpha: bool


@dataclass(frozen=True, eq=False)
class ImageToRead:
    """An image to put together from ``blocks``. ``row`` is its row number in its table, and
    ``window`` is where it is, in the same pixels as the windows of its blocks."""

    row: int
    window: Window
    blocks: list[Block]


# The columns only used while finding the blocks, in a table with a row per image.
_NEEDS_ALPHA = "needs_alpha"
_GRID = "grid"
_WINDOW = "window"
# Images with the same values in these columns can share their blocks.
_SHARED = [Col.PATH, Col.BANDS, _NEEDS_ALPHA, _GRID]


def _find_in_grid(georef: Georef) -> tuple[tuple, int, int]:
    """Return the pixel grid of the image described by ``georef``, and the column and row of the
    grid where the image starts. Two images have the same grid if their pixels line up."""
    a, b, x, d, e, y = georef["transform"]

    # count the pixels between the origin of the CRS and the image, without the rounding errors
    col, row = ~Affine(a, b, 0, d, e, 0) * (x, y)
    col, row = round(col, 3), round(row, 3)

    # pixels line up if they have the same size, and start at the same fraction of a pixel
    whole_col, whole_row = math.floor(col), math.floor(row)
    fractions = (round(col - whole_col, 3), round(row - whole_row, 3))
    grid = (georef["crs"], a, b, d, e, fractions)
    return grid, whole_col, whole_row


def _locate_images(images: Imagery) -> pd.DataFrame:
    """Return a table with, for each image, what it shares with others (the ``_SHARED`` columns),
    its georef, and its window: where it is, counted from the first column and row of the images
    it can share blocks with. Raises a ValueError if an image has no file."""
    paths = images.get_disk_paths()
    if paths.isna().any():
        raise ValueError("Some images have neither a file nor a source file")

    # find what each image shares with others, and where it starts in its grid
    located = pd.DataFrame(
        [_find_in_grid(georef) for georef in images.df[Col.GEOREF]],
        columns=[_GRID, "col", "row"],
    )
    located[Col.PATH] = paths.to_list()
    located[Col.BANDS] = [tuple(bands) for bands in images.df[Col.BANDS]]
    located[_NEEDS_ALPHA] = False
    if Col.SKIP_CONDITIONS in images.df.columns:
        located[_NEEDS_ALPHA] = images.df[Col.SKIP_CONDITIONS].notna().to_list()
    located[Col.GEOREF] = images.df[Col.GEOREF].to_list()

    # count from the first column and row
    first = located.groupby(_SHARED, sort=False)[["col", "row"]].transform("min")
    cols = (located["col"] - first["col"]).to_list()
    rows = (located["row"] - first["row"]).to_list()
    located[_WINDOW] = [
        Window(col, row, georef["width"], georef["height"])
        for col, row, georef in zip(cols, rows, located[Col.GEOREF])
    ]
    return located.drop(columns=["col", "row"])


def _get_block_shape(located: pd.DataFrame) -> tuple[int, int]:
    """Return the height and width of the blocks to read the images ``located`` in, which are all
    in the same file. A block is at least as large as the file's own blocks, since these can only
    be decoded whole. For a file stored in strips, it is as wide as all the images together."""
    windows = located[_WINDOW]
    images_width = max(window.col_off + window.width for window in windows)

    # read an image alone in its file at once, without opening the file to see how it is stored
    if len(located) == 1:
        return windows.iloc[0].height, images_width

    with open_raster(located[Col.PATH].iloc[0]) as src:
        file_height, file_width = src.block_shapes[0]
        is_in_strips = file_width == src.width
    height = max(BLOCK_SIZE, file_height)
    width = images_width if is_in_strips else max(BLOCK_SIZE, file_width)
    return height, width


def _split_window(window: Window, block_height: int, block_width: int) -> dict[tuple, Window]:
    """Return the part of ``window`` that is in each block it touches, by the row and column of
    the block."""
    last_row = window.row_off + window.height - 1
    last_col = window.col_off + window.width - 1
    block_rows = range(window.row_off // block_height, last_row // block_height + 1)
    block_cols = range(window.col_off // block_width, last_col // block_width + 1)

    parts = {}
    for block_row, block_col in product(block_rows, block_cols):
        block = Window(block_col * block_width, block_row * block_height, block_width, block_height)
        parts[block_row, block_col] = window.intersection(block)
    return parts


def _make_blocks(located: pd.DataFrame) -> list[tuple[Block, list[int]]]:
    """Return the blocks to read the images ``located`` in, each with the row numbers of the images
    that need it. The images can all share their blocks (see ``_locate_images``)."""
    path, bands, needs_alpha, _ = located[_SHARED].iloc[0]
    first_window, first_georef = located[[_WINDOW, Col.GEOREF]].iloc[0]
    block_height, block_width = _get_block_shape(located)

    # find the images that need each block, and which part of it
    parts_of_block = defaultdict(dict)
    for image_row, window in located[_WINDOW].items():
        for place, part in _split_window(window, block_height, block_width).items():
            parts_of_block[place][image_row] = part

    # make each block just large enough for these parts
    blocks = []
    for parts in parts_of_block.values():
        window = get_window_around(list(parts.values()))
        georef = window_georef(
            first_georef,
            col_off=window.col_off - first_window.col_off,
            row_off=window.row_off - first_window.row_off,
            width=window.width,
            height=window.height,
        )
        block = Block(path, window, georef, bands, needs_alpha)
        blocks.append((block, list(parts)))
    return blocks


def _sort_for_reading(located: pd.DataFrame, ids: np.ndarray) -> list[int]:
    """Return the row numbers of the images ``located`` in the order to read them: raster after
    raster, along each row of blocks, from left to right. A block is then needed for a short time
    only. The rows with the same id in ``ids``, such as the dates of a tile, follow each other."""
    windows = located[_WINDOW]
    places = pd.DataFrame(
        {
            "raster": located.groupby(_SHARED, sort=False).ngroup(),
            "block_row": [window.row_off // BLOCK_SIZE for window in windows],
            "col": [window.col_off for window in windows],
            "row": [window.row_off for window in windows],
        }
    )

    # put every row of a tile at the place of its first one
    places = places.groupby(ids).transform("first")
    places["id"] = ids
    return places.sort_values(list(places.columns), kind="stable").index.to_list()


def plan_reads(images: Imagery) -> list[ImageToRead]:
    """Return the images of the table ``images``, in the order to read them, each with the blocks
    to put it together from. No pixel is read here.

    Images share their blocks if they are cut from the same file, in the same pixels and with the
    same bands. A block only covers the pixels its images need, so with scattered images, most of
    what is between them isn't read. Raises a ValueError if an image has no file."""
    if len(images) == 0:
        return []
    located = _locate_images(images)

    # find the blocks of each image
    blocks_of_image = defaultdict(list)
    for _, group in located.groupby(_SHARED, sort=False):
        for block, image_rows in _make_blocks(group):
            for row in image_rows:
                blocks_of_image[row].append(block)

    order = _sort_for_reading(located, ids=images.df[images.id_column].to_numpy())
    return [ImageToRead(row, located[_WINDOW][row], blocks_of_image[row]) for row in order]


def read_block(block: Block) -> np.ndarray:
    """Return the pixels of ``block``: its bands, followed by the alpha band if it is needed and the
    file has one. The file is only open for this block: keeping it open for the next ones isn't
    faster, as blocks are large, and takes more memory."""
    with open_raster(block.path) as src:
        bands = get_bands_to_read(src, block.bands, block.needs_alpha)
        return read_window(src, block.georef, bands)


def _get_slices(part: Window, window: Window) -> tuple[slice, slice]:
    """Return the rows and the columns of ``window`` where ``part`` is."""
    top = part.row_off - window.row_off
    left = part.col_off - window.col_off
    return slice(top, top + part.height), slice(left, left + part.width)


def assemble_image(image: ImageToRead, block_pixels: dict[Block, np.ndarray]) -> np.ndarray:
    """Return the pixels of ``image``, copied from those of its blocks (see ``read_block``)."""
    first_block = block_pixels[image.blocks[0]]
    shape = (len(first_block), image.window.height, image.window.width)
    pixels = np.empty(shape, dtype=first_block.dtype)
    for block in image.blocks:
        shared = image.window.intersection(block.window)
        image_rows, image_cols = _get_slices(shared, image.window)
        block_rows, block_cols = _get_slices(shared, block.window)
        pixels[:, image_rows, image_cols] = block_pixels[block][:, block_rows, block_cols]
    return pixels
