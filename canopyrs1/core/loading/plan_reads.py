"""Reading a table of images in large blocks, so that no pixel is read twice.

Tiles overlap: reading them one by one would read and resample the pixels they share again for
each tile. Instead, each raster is cut into large blocks that don't overlap. Each block is read
once, and each image is put together from the blocks it touches.

``plan_reads`` decides what to read, in four steps:

1. ``_get_windows`` finds where each image is in its raster;
2. ``_find_sections`` splits the rasters that are too wide for the memory into sections;
3. ``_make_blocks`` cuts each section into blocks;
4. ``_order_images`` sorts the images, so that each block is needed for a short time only.

Then ``Block.read`` reads a block, and ``ImageToRead.assemble`` puts an image together.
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
from canopyrs1.core.loading.prepare_image import get_bands_to_read
from canopyrs1.core.raster.open import open_raster
from canopyrs1.core.raster.read import read_window
from canopyrs1.core.tables.imagery import Imagery

# The width and height of a block, in pixels of the images (so after resampling). In
# tests1/benchmarks/loading.py, 4096 was slower for a raster on the cloud.
BLOCK_SIZE = 2048

# A raster stored in strips is read in wide blocks. They are less high, to hold as many pixels, but
# never under this height: a strip that is in two blocks is decoded twice.
MIN_BLOCK_HEIGHT = 256

# How much memory the blocks can take at the same time, in MB (see plan_reads).
MAX_MB = 2048


def _get_slices(part: Window, window: Window) -> tuple[slice, slice]:
    """Return the rows and the columns of ``window`` where ``part`` is."""
    top = part.row_off - window.row_off
    left = part.col_off - window.col_off
    return slice(top, top + part.height), slice(left, left + part.width)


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

    def read(self) -> np.ndarray:
        """Return the pixels of the block: its bands, followed by the alpha band if it is needed and
        the file has one. The file is only open for this block: keeping it open for the next ones
        isn't faster, as blocks are large, and takes more memory."""
        with open_raster(self.path) as src:
            bands = get_bands_to_read(src, self.bands, self.needs_alpha)
            return read_window(src, self.georef, bands)


@dataclass(frozen=True, eq=False)
class ImageToRead:
    """An image to put together from ``blocks``. ``row`` is its row number in its table, and
    ``window`` is where it is, in the same pixels as the windows of its blocks."""

    row: int
    window: Window
    blocks: list[Block]

    def assemble(self, block_pixels: dict[Block, np.ndarray]) -> np.ndarray:
        """Return the pixels of the image, copied from those of its blocks (see ``Block.read``)."""
        first_block = block_pixels[self.blocks[0]]
        shape = (len(first_block), self.window.height, self.window.width)
        pixels = np.empty(shape, dtype=first_block.dtype)
        for block in self.blocks:
            shared = self.window.intersection(block.window)
            image_rows, image_cols = _get_slices(shared, self.window)
            block_rows, block_cols = _get_slices(shared, block.window)
            pixels[:, image_rows, image_cols] = block_pixels[block][:, block_rows, block_cols]
        return pixels


# The columns of the table of windows (see _get_windows), which has a row per image.
_ID = "id"  # shared by the rows of a tile, such as its dates
_NEEDS_ALPHA = "needs_alpha"
_PIXEL_GRID = "pixel_grid"
_COL = "col"
_ROW = "row"
_WIDTH = "width"
_HEIGHT = "height"
_WINDOW = "window"  # the four columns above, as a Window
_BYTES_PER_ROW = "bytes_per_row"  # the memory taken by a row of its pixels
_SECTION = "section"  # see _find_sections

# Images can share their blocks if they have the same values in these columns.
_READ_TOGETHER = [Col.PATH, Col.BANDS, _NEEDS_ALPHA, _PIXEL_GRID]


def _find_pixel_grid(georef: Georef) -> tuple[tuple, int, int]:
    """Return the pixel grid of the image described by ``georef``, and the column and row of the
    grid where the image starts. Two images have the same grid if their pixels line up."""
    a, b, x, d, e, y = georef["transform"]

    # count the pixels between the origin of the CRS and the image, without the rounding errors
    col, row = ~Affine(a, b, 0, d, e, 0) * (x, y)
    col, row = round(col, 3), round(row, 3)

    # pixels line up if they have the same size, and start at the same fraction of a pixel
    whole_col, whole_row = math.floor(col), math.floor(row)
    fractions = (round(col - whole_col, 3), round(row - whole_row, 3))
    pixel_grid = (georef["crs"], a, b, d, e, fractions)
    return pixel_grid, whole_col, whole_row


def _get_windows(images: Imagery) -> pd.DataFrame:
    """Return a table with the window of each image, sorted by id. Its index is the row number of
    the image in ``images``. Images that can be read together have their windows in the same pixels,
    counted from the first column and row of them all. Raises a ValueError if an image has no
    file."""
    paths = images.get_disk_paths()
    if paths.isna().any():
        raise ValueError("Some images have neither a file nor a source file")

    rows = []
    for path, (_, image) in zip(paths, images.df.iterrows()):
        georef = image[Col.GEOREF]
        pixel_grid, col, row = _find_pixel_grid(georef)
        needs_alpha = pd.notna(image.get(Col.SKIP_CONDITIONS))
        n_bands = len(image[Col.BANDS]) + needs_alpha
        rows.append(
            {
                _ID: image[images.id_column],
                Col.PATH: path,
                Col.BANDS: tuple(image[Col.BANDS]),
                _NEEDS_ALPHA: needs_alpha,
                Col.GEOREF: georef,
                _PIXEL_GRID: pixel_grid,
                _COL: col,
                _ROW: row,
                _WIDTH: georef["width"],
                _HEIGHT: georef["height"],
                _BYTES_PER_ROW: georef["width"] * n_bands * np.dtype(georef["dtype"]).itemsize,
            }
        )
    windows = pd.DataFrame(rows)

    # count the columns and rows from the first ones
    first = windows.groupby(_READ_TOGETHER, sort=False)[[_COL, _ROW]].transform("min")
    windows[[_COL, _ROW]] = windows[[_COL, _ROW]] - first
    places = windows[[_COL, _ROW, _WIDTH, _HEIGHT]]
    windows[_WINDOW] = [Window(*place) for place in places.itertuples(index=False)]
    return windows.sort_values(_ID, kind="stable")


def _find_sections(windows: pd.DataFrame, max_mb: float) -> pd.Series:
    """Return the section each image is in. A raster has several sections, side by side, if a row of
    blocks across all of it would take more than ``max_mb``. All the rows of a tile, such as its
    dates, are in the same section, and count in the memory."""
    tiles = windows.groupby(_ID)

    # find how wide a row of blocks can be. Blocks are at least as high as the images
    bytes_per_pixel = (tiles[_BYTES_PER_ROW].sum() / tiles[_WIDTH].first()).max()
    height = BLOCK_SIZE * math.ceil(windows[_HEIGHT].max() / BLOCK_SIZE)
    max_width = max_mb * 1024**2 / (height * bytes_per_pixel)

    # leave room for the images that end past their section, and for two blocks of the next row
    section_width = int(max_width - windows[_WIDTH].max() - 2 * BLOCK_SIZE)
    section_width = max(section_width, BLOCK_SIZE)
    return tiles[_COL].transform("first") // section_width


def _get_block_shape(windows: pd.DataFrame) -> tuple[int, int]:
    """Return the height and width of the blocks to read ``windows`` in, which are all in the same
    file. A block is at least as large as the blocks or strips of the file, since these can only be
    decoded whole."""
    images_height = int((windows[_ROW] + windows[_HEIGHT]).max())
    images_width = int((windows[_COL] + windows[_WIDTH]).max())

    # read a single image at once, without opening its file to see how it is stored
    if len(windows) == 1:
        return images_height, images_width

    with open_raster(windows[Col.PATH].iloc[0]) as src:
        file_height, file_width = src.block_shapes[0]
        is_in_strips = file_width == src.width

    width = max(BLOCK_SIZE, images_width if is_in_strips else file_width)
    height = max(BLOCK_SIZE**2 // width, MIN_BLOCK_HEIGHT, file_height)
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


def _make_blocks(windows: pd.DataFrame) -> list[tuple[Block, list[int]]]:
    """Return the blocks to read ``windows`` in, row after row, each with the row numbers of the
    images that need it. The images can all be read together (see ``_READ_TOGETHER``)."""
    path, bands, needs_alpha, _ = windows[_READ_TOGETHER].iloc[0]
    first_window, first_georef = windows[[_WINDOW, Col.GEOREF]].iloc[0]
    block_height, block_width = _get_block_shape(windows)

    # find the images that need each block, and which part of it
    parts_of_block = defaultdict(dict)
    for image_row, window in windows[_WINDOW].items():
        for block_place, part in _split_window(window, block_height, block_width).items():
            parts_of_block[block_place][image_row] = part

    # make each block just large enough for these parts
    blocks = []
    for block_place in sorted(parts_of_block):
        parts = parts_of_block[block_place]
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


def _order_images(
    windows: pd.DataFrame,
    blocks: list[tuple[Block, list[int]]],
) -> list[ImageToRead]:
    """Return the images of ``windows``, each with its blocks. They follow the order of ``blocks``,
    so that each block is needed for a short time only. The rows of a tile, such as its dates, stay
    together."""
    # find the blocks of each image, and the number of its first one
    blocks_of_image = defaultdict(list)
    first_block_of_image = {}
    for number, (block, image_rows) in enumerate(blocks):
        for image_row in image_rows:
            blocks_of_image[image_row].append(block)
            first_block_of_image.setdefault(image_row, number)

    # sort the images by the first block of their tile
    first_blocks = pd.Series(first_block_of_image).reindex(windows.index)
    first_blocks = first_blocks.groupby(windows[_ID]).transform("first")
    image_rows = first_blocks.sort_values(kind="stable").index
    return [
        ImageToRead(image_row, window, blocks_of_image[image_row])
        for image_row, window in windows.loc[image_rows, _WINDOW].items()
    ]


def plan_reads(images: Imagery, max_mb: float = MAX_MB) -> list[ImageToRead]:
    """Return the images of the table ``images``, in the order to read them, each with the blocks
    to put it together from. No pixel is read here.

    Images share their blocks if they are cut from the same file, in the same pixels and with the
    same bands. A block only covers the pixels its images need, so with scattered images, most of
    what is between them isn't read.

    The blocks needed at the same time take about ``max_mb`` at most. For this, a very wide raster
    is read in several sections, side by side, and what tiles share across two sections is read
    twice. A section is never narrower than a block, so a very low ``max_mb`` can be exceeded.

    Raises a ValueError if an image has no file."""
    if len(images) == 0:
        return []

    windows = _get_windows(images)
    windows[_SECTION] = _find_sections(windows, max_mb)

    blocks = []
    for _, section in windows.groupby([*_READ_TOGETHER, _SECTION], sort=False):
        blocks.extend(_make_blocks(section))

    return _order_images(windows, blocks)
