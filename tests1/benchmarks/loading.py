"""Compares ways of reading the tiles of large rasters, local or on the cloud:

    python -m tests1.benchmarks.loading https://.../first.tif https://.../second.tif

The rasters are several dates of one place. Only the tiles of a square around the middle of the
first one are read. The ways compared are:

- ``cache``: tiles are read one by one, each next to the one before, so GDAL's cache still has the
  pixels they share;
- ``big-reads``: neighbouring tiles are read together, in one big read cut into tiles;
- ``blocks``: the raster is read in large blocks that don't overlap, each only once, and each tile
  is put together from the blocks it touches. This is the prototype of ``ImageLoader``;
- ``loader``: the ``ImageLoader`` itself;
- ``batches``: ``ImageBatches``, which uses it, up to float images on the GPU, as a model gets them;
- ``old-loader``: the loader of ``canopyrs``, up to float images on the GPU too.

To compare the new code with the old:

    python -m tests1.benchmarks.loading https://.../first.tif --methods batches old-loader

With ``--aoi``, ``loader`` and ``batches`` also black out the pixels outside an AOI and skip the
empty tiles. The others only read the same tiles, so their mean pixel is different.

Each runs in a new process, so that none finds the pixels another has read. The data downloaded is
that of the whole computer: don't download anything else in the meantime. The memory is that of the
main process and of its workers. With ``--repeats``, the order is reversed each time, so that a
slower connection or a faster server favours none.
"""

import argparse
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product

import geopandas as gpd
import numpy as np
import pandas as pd
import psutil
import rasterio
import torch
from shapely.geometry import box

from canopyrs.engine.loader import image_loader

from canopyrs1.core.aoi.assign import assign_to_aois
from canopyrs1.core.aoi.load import load_aois
from canopyrs1.core.constants import Col
from canopyrs1.core.geometry.georef import Georef, window_georef
from canopyrs1.core.loading.loader import ImageLoader
from canopyrs1.core.raster.read import read_window
from canopyrs1.core.tables.imagery import Sources, Tiles
from canopyrs1.core.tiling.grid import grid_tiles
from canopyrs1.models.batches import ImageBatches

METHODS = ["cache", "big-reads", "blocks", "loader", "batches", "old-loader"]
BANDS = [1, 2, 3]

# The files each thread has open: a file can't be read by two threads at the same time.
_thread = threading.local()


def cut_tiles(args: argparse.Namespace) -> Tiles:
    """Return the tiles inside a square of ``args.area`` metres, in the middle of the first
    raster. With ``args.aoi``, they have skip conditions, and an AOI: a circle in the square."""
    sources = Sources.from_paths(args.rasters, timestamp=list(range(len(args.rasters))))
    tiles = grid_tiles(
        sources,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        ground_resolution=args.ground_resolution,
        skip_conditions={"ignore_black_white_alpha_tiles_threshold": 0.75} if args.aoi else None,
    )
    is_first = tiles.df[Col.TIMESTAMP] == 0
    middle = tiles.df.geometry[is_first].union_all().centroid
    half = args.area / 2
    square = box(middle.x - half, middle.y - half, middle.x + half, middle.y + half)
    is_inside = tiles.df.geometry.within(square)

    # keep only some of them, at random
    is_kept = np.random.default_rng(0).random(len(tiles)) < args.share_kept
    tiles = tiles.select(np.flatnonzero(is_inside & is_kept))

    if args.aoi:
        circle = gpd.GeoDataFrame(geometry=[middle.buffer(0.8 * half)], crs=tiles.df.crs)
        tiles = assign_to_aois(tiles, load_aois({"test": circle}, tiles.df.crs))
    return tiles


def is_striped(path: str) -> bool:
    """Return whether the raster is stored in strips as wide as itself, instead of blocks."""
    with rasterio.open(path) as src:
        return src.block_shapes[0][1] == src.width


def read_area(path: str, area: Georef) -> np.ndarray:
    """Return the pixels of ``area``, a window of the raster ``path``. Each thread opens the raster
    once and keeps it open."""
    if not hasattr(_thread, "open_files"):
        _thread.open_files = {}
    if path not in _thread.open_files:
        _thread.open_files[path] = rasterio.open(path)
    return read_window(_thread.open_files[path], area, BANDS)


def find_tiles(tiles: pd.DataFrame) -> tuple[Georef, list[int], list[int]]:
    """Return the area around all of ``tiles``, which are on one raster, and the column and row of
    the area where each tile starts, in pixels."""
    georefs = tiles[Col.GEOREF].to_list()

    # find the first pixel of each tile, counted from the first tile's
    pixel_width, _, first_x, _, pixel_height, first_y = georefs[0]["transform"]
    cols = [round((georef["transform"][2] - first_x) / pixel_width) for georef in georefs]
    rows = [round((georef["transform"][5] - first_y) / pixel_height) for georef in georefs]

    # count them from the top-left corner of the area instead
    left, top = min(cols), min(rows)
    cols = [col - left for col in cols]
    rows = [row - top for row in rows]
    tile_size = georefs[0]["width"]
    area = window_georef(
        georefs[0],
        col_off=left,
        row_off=top,
        width=max(cols) + tile_size,
        height=max(rows) + tile_size,
    )
    return area, cols, rows


# =============================================================================
# Cache and big reads: each thread reads groups of tiles


def group_tiles(tiles: pd.DataFrame, striped: bool, read_mb: int, step: int) -> list[pd.DataFrame]:
    """Return ``tiles``, all of one raster, in groups of neighbours. Read at once, a group takes at
    most ``read_mb`` of memory. The groups are squares, or as wide as possible for strips."""
    area, cols, rows = find_tiles(tiles)

    # choose how many columns and rows of tiles are read together
    tile_size = tiles[Col.GEOREF].iloc[0]["width"]
    max_pixels = read_mb * 1024**2 / len(BANDS)
    group_width = area["width"] if striped else max_pixels**0.5
    group_height = max_pixels / group_width
    n_cols = 1 + max(0, int((group_width - tile_size) / step))
    n_rows = 1 + max(0, int((group_height - tile_size) / step))

    # cut the grid of tiles into groups of that many
    group_col = np.array(cols) // step // n_cols
    group_row = np.array(rows) // step // n_rows
    return [group for _, group in tiles.groupby([group_row, group_col])]


def make_groups(tiles: pd.DataFrame, method: str, args: argparse.Namespace) -> list[pd.DataFrame]:
    """Return ``tiles``, all of one raster, in the groups to read together, each next to the one
    before. For ``cache``, a group is a single tile."""
    # a strip crosses a whole row of tiles: they are already in the best order
    striped = is_striped(tiles[Col.SOURCE_PATH].iloc[0])
    if not striped:
        order = tiles.hilbert_distance().argsort()
        tiles = tiles.iloc[order]

    if method == "cache":
        return [tiles.iloc[[row]] for row in range(len(tiles))]
    step = int((1 - args.tile_overlap) * args.tile_size)
    return group_tiles(tiles, striped, args.read_mb, step)


def read_groups(groups: list[pd.DataFrame]) -> list[float]:
    """Read ``groups`` one after the other, and return the mean pixel of each tile."""
    means = []
    for group in groups:
        area, cols, rows = find_tiles(group)
        pixels = read_area(group[Col.SOURCE_PATH].iloc[0], area)
        tile_size = group[Col.GEOREF].iloc[0]["width"]
        for col, row in zip(cols, rows):
            tile = pixels[:, row : row + tile_size, col : col + tile_size].copy()
            means.append(get_mean(tile))
    return means


def read_in_groups(tiles: Tiles, method: str, args: argparse.Namespace) -> tuple[list[float], int]:
    """Read ``tiles`` in groups, and return the mean pixel of each and the number of reads. Each
    thread reads its own part of the groups."""
    groups = []
    for _, raster_tiles in tiles.df.groupby(Col.SOURCE_PATH):
        groups += make_groups(raster_tiles, method, args)

    means = []
    parts = np.array_split(np.arange(len(groups)), args.threads)
    with ThreadPoolExecutor(args.threads) as pool:
        tasks = []
        for part in parts:
            part_groups = [groups[number] for number in part]
            tasks.append(pool.submit(read_groups, part_groups))
        for task in tasks:
            means += task.result()
    return means, len(groups)


# =============================================================================
# Blocks: the threads read blocks, and the main thread puts the tiles together


class Blocks:
    """The blocks a raster is read in. They cover ``area`` without overlapping, and are named by
    their row and column. For strips, they are as wide as the area."""

    def __init__(self, path: str, area: Georef, block_size: int):
        self.path = path
        self.area = area
        self.height = block_size
        self.width = area["width"] if is_striped(path) else block_size

    def touched_by(self, col: int, row: int, size: int) -> list[tuple[int, int]]:
        """Return the blocks touched by the tile starting at ``col`` and ``row``."""
        block_rows = range(row // self.height, (row + size - 1) // self.height + 1)
        block_cols = range(col // self.width, (col + size - 1) // self.width + 1)
        return list(product(block_rows, block_cols))

    def read(self, block: tuple[int, int]) -> np.ndarray:
        """Return the pixels of ``block``, which is smaller at the end of the area."""
        top, left = block[0] * self.height, block[1] * self.width
        window = window_georef(
            self.area,
            col_off=left,
            row_off=top,
            width=min(self.width, self.area["width"] - left),
            height=min(self.height, self.area["height"] - top),
        )
        return read_area(self.path, window)

    def copy_to_tile(
        self,
        block: tuple[int, int],
        pixels: np.ndarray,
        tile: np.ndarray,
        col: int,
        row: int,
    ) -> None:
        """Copy the ``pixels`` of ``block`` to the part of ``tile`` it covers. The tile starts at
        ``col`` and ``row``."""
        # find where the part they share starts and ends, in pixels of the area
        block_top, block_left = block[0] * self.height, block[1] * self.width
        top = max(row, block_top)
        left = max(col, block_left)
        bottom = min(row + tile.shape[1], block_top + pixels.shape[1])
        right = min(col + tile.shape[2], block_left + pixels.shape[2])

        block_rows = slice(top - block_top, bottom - block_top)
        block_cols = slice(left - block_left, right - block_left)
        tile_rows = slice(top - row, bottom - row)
        tile_cols = slice(left - col, right - col)
        tile[:, tile_rows, tile_cols] = pixels[:, block_rows, block_cols]


def read_raster_in_blocks(
    tiles: pd.DataFrame,
    pool: ThreadPoolExecutor,
    args: argparse.Namespace,
) -> tuple[list[float], int]:
    """Read ``tiles``, all of one raster, row after row, and return the mean pixel of each and the
    number of blocks read."""
    area, cols, rows = find_tiles(tiles)
    blocks = Blocks(tiles[Col.SOURCE_PATH].iloc[0], area, args.block_size)

    # find the blocks of each tile, the last tile that needs each block, and the order in which
    # the blocks are needed
    blocks_of_tile = [blocks.touched_by(col, row, args.tile_size) for col, row in zip(cols, rows)]
    last_tile = {}
    for number, touched in enumerate(blocks_of_tile):
        for block in touched:
            last_tile[block] = number
    order = {block: position for position, block in enumerate(last_tile)}
    to_read = list(order)

    means = []
    reads = {}  # the blocks being read or in memory
    n_started = 0
    for number, touched in enumerate(blocks_of_tile):
        # start reading the blocks of this tile, and a few of the next ones
        n_needed = 1 + max(order[block] for block in touched)
        n_wanted = n_needed + 2 * args.threads
        for block in to_read[n_started:n_wanted]:
            reads[block] = pool.submit(blocks.read, block)
        n_started = max(n_started, n_wanted)

        # put the tile together, and forget the blocks no other tile needs
        tile = np.empty((len(BANDS), args.tile_size, args.tile_size), dtype=area["dtype"])
        for block in touched:
            blocks.copy_to_tile(block, reads[block].result(), tile, cols[number], rows[number])
            if last_tile[block] == number:
                del reads[block]
        means.append(get_mean(tile))
    return means, len(to_read)


def read_in_blocks(tiles: Tiles, args: argparse.Namespace) -> tuple[list[float], int]:
    """Read ``tiles`` in blocks, one raster after the other, and return the mean pixel of each and
    the number of blocks read."""
    means, n_reads = [], 0
    with ThreadPoolExecutor(args.threads) as pool:
        for _, raster_tiles in tiles.df.groupby(Col.SOURCE_PATH):
            raster_means, n_blocks = read_raster_in_blocks(raster_tiles, pool, args)
            means += raster_means
            n_reads += n_blocks
    return means, n_reads


# =============================================================================
# The loader, the batches, and the old loader


def read_with_loader(tiles: Tiles, args: argparse.Namespace) -> tuple[list[float], int]:
    """Read ``tiles`` with an ``ImageLoader``, and return the mean pixel of each that isn't skipped
    and the number of blocks read."""
    images = ImageLoader(tiles, n_reading_threads=args.threads)
    means = [get_mean(pixels) for _, pixels in images if pixels is not None]
    return means, count_blocks(images)


def read_with_batches(tiles: Tiles, args: argparse.Namespace) -> tuple[list[float], int]:
    """Read ``tiles`` with ``ImageBatches``, and return the mean pixel of each that isn't skipped
    and the number of blocks read."""
    batches = ImageBatches(
        tiles,
        batch_size=args.batch_size,
        device=args.device,
        n_reading_threads=args.threads,
    )
    means = []
    for _, samples in batches:
        for sample in samples:
            means += [255 * get_mean(image) for image in sample if image is not None]
    return means, count_blocks(batches.loader)


def count_blocks(images: ImageLoader) -> int:
    return len({block for image in images.images_to_read for block in image.blocks})


def read_with_old_loader(tiles: Tiles, args: argparse.Namespace) -> tuple[list[float], None]:
    """Read ``tiles`` with the loader of ``canopyrs``, with a process where the others have a
    thread, and return the mean pixel of each. Its number of reads isn't known."""
    old_table = pd.DataFrame(
        {
            "image_id": range(len(tiles)),
            "read_path": tiles.df[Col.SOURCE_PATH],
            "metadata": tiles.df[Col.GEOREF],
            "bands": tiles.df[Col.BANDS],
        }
    )
    batches = image_loader(old_table, batch_size=args.batch_size, num_workers=args.threads)
    means = []
    for _, images in batches:
        images = [image.to(args.device) for image in images]
        means += [255 * get_mean(image) for image in images]
    return means, None


# =============================================================================


class PeakMemory:
    """Measures the most memory taken by this process and its workers, in GB, while in a ``with``
    block. It looks every 0.2 s."""

    def __init__(self):
        self.gb = 0
        self._is_over = threading.Event()
        self._watcher = threading.Thread(target=self._watch)

    def __enter__(self):
        self._watcher.start()
        return self

    def __exit__(self, *error):
        self._is_over.set()
        self._watcher.join()

    def _watch(self):
        main_process = psutil.Process()
        while not self._is_over.wait(0.2):
            total = 0
            for process in [main_process, *main_process.children(recursive=True)]:
                try:
                    # the memory shared by several processes is only counted once
                    total += process.memory_full_info().pss
                except psutil.NoSuchProcess:
                    pass  # a worker that has just stopped
            self.gb = max(self.gb, total / 1024**3)


def get_mean(tile: np.ndarray | torch.Tensor) -> float:
    """Return the mean of some pixels of ``tile``, to check that every method reads the same
    tiles. Using only a few takes almost no time."""
    return float(tile[:, ::16, ::16].mean())


def forget_local_files(paths: list[str]) -> None:
    """Make the system forget the local files it has kept in memory, so they are read from the
    disk."""
    for path in paths:
        if os.path.exists(path):
            file = os.open(path, os.O_RDONLY)
            os.posix_fadvise(file, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(file)


def measure(method: str, tiles: Tiles, args: argparse.Namespace) -> float:
    """Read ``tiles`` with ``method``, print the time, download and memory it takes, and return the
    time."""
    # these are read by GDAL when it opens its first file
    os.environ["GDAL_CACHEMAX"] = str(args.cache_mb)
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    os.environ["GDAL_HTTP_MAX_RETRY"] = "5"

    forget_local_files(args.rasters)
    downloaded_before = psutil.net_io_counters().bytes_recv
    start = time.perf_counter()
    with PeakMemory() as memory:
        if method == "blocks":
            means, n_reads = read_in_blocks(tiles, args)
        elif method == "loader":
            means, n_reads = read_with_loader(tiles, args)
        elif method == "batches":
            means, n_reads = read_with_batches(tiles, args)
        elif method == "old-loader":
            means, n_reads = read_with_old_loader(tiles, args)
        else:
            means, n_reads = read_in_groups(tiles, method, args)
        duration = time.perf_counter() - start

    downloaded = (psutil.net_io_counters().bytes_recv - downloaded_before) / 1024**2
    print(
        f"{method:>10}: {duration:6.1f} s, {len(tiles) / duration:6.1f} tiles/s, "
        f"{n_reads or '?':>5} reads, {downloaded:7.0f} MB downloaded, "
        f"{memory.gb:4.1f} GB of memory, mean pixel {np.mean(means):.3f}",
        flush=True,
    )
    return duration


def main():
    parser = argparse.ArgumentParser(description="Compare ways of reading the tiles of rasters.")
    parser.add_argument("rasters", nargs="+", help="paths or URLs of the dates of one place")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--repeats", type=int, default=1, help="times each method is run")
    parser.add_argument("--share-kept", type=float, default=1, help="share of the tiles to read")
    parser.add_argument("--area", type=float, default=620, help="side of the square read, in m")
    parser.add_argument("--tile-size", type=int, default=1777)
    parser.add_argument("--tile-overlap", type=float, default=0.75)
    parser.add_argument("--ground-resolution", type=float, default=0.045)
    parser.add_argument("--aoi", action="store_true", help="use an AOI and skip conditions")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=8, help="reads done at the same time")
    parser.add_argument("--read-mb", type=int, default=64, help="largest big read")
    parser.add_argument("--block-size", type=int, default=2048, help="side of a block, in pixels")
    parser.add_argument("--cache-mb", type=int, default=2048, help="size of GDAL's cache")
    args = parser.parse_args()

    tiles = cut_tiles(args)
    print(f"{len(tiles)} tiles of {len(args.rasters)} raster(s), {args.threads} threads")
    durations = {method: [] for method in args.methods}
    spawn = multiprocessing.get_context("spawn")
    for repeat in range(args.repeats):
        methods = args.methods if repeat % 2 == 0 else args.methods[::-1]
        for method in methods:
            with ProcessPoolExecutor(1, mp_context=spawn) as new_process:
                duration = new_process.submit(measure, method, tiles, args).result()
            durations[method].append(duration)

    if args.repeats > 1:
        print("Median, fastest and slowest:")
        for method, times in durations.items():
            print(f"{method:>10}: {np.median(times):.1f} s ({min(times):.1f} to {max(times):.1f})")


if __name__ == "__main__":
    main()
