"""Loading the images of a table fast, with threads that read ahead while the images are used.

Three kinds of threads work at the same time:

- the reading threads read the blocks (see ``blocks.py``);
- the preprocessing threads put each image together from its blocks and prepare it (see
  ``prepare_image``);
- the main thread is the one looping over the loader. It tells the others what to do next.

Python only runs one thread at a time, but reading, resampling and copying pixels happen outside
Python, so they do run in parallel. Don't add slow Python code, such as a loop over pixels: it would
block every thread.
"""

from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import pandas as pd

from canopyrs1.core.loading.blocks import (
    MAX_MB,
    Block,
    ImageToRead,
    assemble_image,
    plan_reads,
    read_block,
)
from canopyrs1.core.loading.read_image import prepare_image
from canopyrs1.core.tables.imagery import Imagery
from canopyrs1.core.types import CRSLike


def _preprocess(
    image_to_read: ImageToRead,
    reads: dict[Block, Future],
    image: pd.Series,
    crs: CRSLike | None,
) -> np.ndarray | None:
    """Return the pixels of ``image``, once its blocks are read, or None if it is skipped. Runs in a
    preprocessing thread. ``reads`` are the reads of its blocks, finished or not."""
    block_pixels = {block: read.result() for block, read in reads.items()}
    pixels = assemble_image(image_to_read, block_pixels)
    return prepare_image(pixels, image, crs)


class ImageLoader:
    """Yields each image of a table with its row number: ``for row, pixels in ImageLoader(tiles)``.

    The pixels are the same as those of ``read_image``: an array of shape (bands, height, width) in
    the raster's dtype, or None if the image is to be skipped. The images don't come in the order of
    the table, but in the order that is the fastest to read, which is always the same.

    The loader only needs a table and opens the files itself. To share the work between processes,
    give each its own part of the table and its own loader."""

    def __init__(
        self,
        images: Imagery,
        *,
        n_reading_threads: int = 8,
        n_preprocessing_threads: int = 4,
        n_images_ahead: int = 16,
        max_mb: float = MAX_MB,
    ):
        """Find what to read for ``images``, a table of tiles or crops, without reading any pixel.

        - ``n_reading_threads``: how many blocks are read at the same time. More threads help if
          the files are on the cloud.
        - ``n_preprocessing_threads``: how many images are prepared at the same time.
        - ``n_images_ahead``: how many images are prepared before they are needed. They are in
          memory at the same time.
        - ``max_mb``: how much memory the blocks can take (see ``plan_reads``). The blocks read
          ahead, two per reading thread, and the images ahead come on top of it.

        Raises a ValueError if an image has no file."""
        self.images = images
        self.n_reading_threads = n_reading_threads
        self.n_preprocessing_threads = n_preprocessing_threads
        self.n_images_ahead = n_images_ahead
        self.images_to_read = plan_reads(images, max_mb)

    def __len__(self) -> int:
        return len(self.images_to_read)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray | None]]:
        """Yield the row number and the pixels of each image. If reading one fails, its error is
        raised here."""
        reading_threads = ThreadPoolExecutor(self.n_reading_threads)
        preprocessing_threads = ThreadPoolExecutor(self.n_preprocessing_threads)
        try:
            yield from self._load(reading_threads, preprocessing_threads)
        finally:
            # stop everything, even if the loop over the loader ended early or an image failed
            reading_threads.shutdown(cancel_futures=True)
            preprocessing_threads.shutdown(cancel_futures=True)

    def _load(
        self,
        reading_threads: ThreadPoolExecutor,
        preprocessing_threads: ThreadPoolExecutor,
    ) -> Iterator[tuple[int, np.ndarray | None]]:
        """Yield the images (see ``__iter__``). Only the main thread runs this, so nothing else
        changes the reads and the images below."""
        # find the last image that needs each block. The blocks are in the order they are needed
        last_image = {}
        for number, image in enumerate(self.images_to_read):
            for block in image.blocks:
                last_image[block] = number

        blocks = list(last_image)
        position = {block: number for number, block in enumerate(blocks)}
        n_blocks_ahead = 2 * self.n_reading_threads
        n_started = 0
        reads = {}  # the blocks being read, or read and still needed
        images_ahead = deque()  # the images being prepared, or ready

        for number, image in enumerate(self.images_to_read):
            # start reading the blocks of this image, and a few of the next ones
            n_needed = 1 + max(position[block] for block in image.blocks)
            for block in blocks[n_started : n_needed + n_blocks_ahead]:
                reads[block] = reading_threads.submit(read_block, block)
                n_started += 1

            # start preparing this image: it waits for its blocks
            task = preprocessing_threads.submit(
                _preprocess,
                image,
                reads={block: reads[block] for block in image.blocks},
                image=self.images.df.iloc[image.row],
                crs=self.images.df.crs,
            )
            images_ahead.append((image.row, task))

            # forget the blocks that no other image needs
            for block in image.blocks:
                if last_image[block] == number:
                    del reads[block]

            # yield the oldest image, once enough of them are ahead
            if len(images_ahead) > self.n_images_ahead:
                row, task = images_ahead.popleft()
                yield row, task.result()

        for row, task in images_ahead:
            yield row, task.result()
