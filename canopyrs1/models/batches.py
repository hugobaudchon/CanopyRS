"""Grouping the images of tiles or crops into batches on the GPU, for the models."""

import math
from collections.abc import Iterator
from itertools import groupby

import numpy as np
import torch

from canopyrs1.core.constants import Col
from canopyrs1.core.loading.loader import ImageLoader
from canopyrs1.core.tables.imagery import Imagery

# The images of a tile or crop, one per slot (see ImageBatches).
Sample = list[torch.Tensor | None]


class ImageBatches:
    """Loops over tiles or crops in batches, with their images on the GPU::

        batches = ImageBatches(tiles, batch_size=8, device="cuda")
        for tile_ids, samples in batches:
            ...
        batches.skipped_rows

    Each sample is the list of the images of one tile. It has one slot per date and modality of the
    whole table, sorted by date, then by modality. A slot is None if the tile has no image for it,
    or if that image is skipped. With one date and one modality, a sample is a list of one image.
    An image is a float tensor of shape (bands, height, width), with values from 0 to 1.

    A tile whose images are all skipped isn't in any batch. ``skipped_rows`` has the row numbers of
    all the images skipped, once the loop is over."""

    def __init__(
        self,
        images: Imagery,
        *,
        batch_size: int,
        device: str | torch.device,
        **loader_settings,
    ):
        """Find what to read for ``images``, a table of tiles or crops, without reading any pixel.

        - ``batch_size``: how many tiles or crops are in a batch. The last one can have fewer.
        - ``device``: where the images are sent, such as "cuda" or "cpu".
        - ``loader_settings``: the settings of ``ImageLoader``, such as ``n_reading_threads``. By
          default, ``n_images_ahead`` is the number of images of two batches.

        Raises a ValueError if an image has no file."""
        self.batch_size = batch_size
        self.device = device
        self.skipped_rows = []

        # find the id and the slot of each row
        slots = images.df.groupby([Col.TIMESTAMP, Col.MODALITY], dropna=False)
        self.n_slots = slots.ngroups
        self.slot_of_row = slots.ngroup().to_list()
        self.id_of_row = images.df[images.id_column].to_list()

        loader_settings.setdefault("n_images_ahead", 2 * batch_size * self.n_slots)
        self.loader = ImageLoader(images, **loader_settings)

    def __len__(self) -> int:
        """Return the number of batches, if no tile is skipped."""
        return math.ceil(len(set(self.id_of_row)) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[list[int], list[Sample]]]:
        """Yield the ids and the samples of each batch."""
        self.skipped_rows = []
        ids, samples = [], []
        for sample_id, sample in self._get_samples():
            ids.append(sample_id)
            samples.append(sample)
            if len(ids) == self.batch_size:
                yield ids, samples
                ids, samples = [], []
        if ids:
            yield ids, samples

    def _get_samples(self) -> Iterator[tuple[int, Sample]]:
        """Yield the id and the sample of each tile or crop that isn't entirely skipped."""

        def get_id(loaded_image):
            row, _ = loaded_image
            return self.id_of_row[row]

        # the loader gives all the rows of a tile one after the other
        for sample_id, loaded_images in groupby(self.loader, key=get_id):
            sample = [None] * self.n_slots
            for row, pixels in loaded_images:
                if pixels is None:
                    self.skipped_rows.append(row)
                else:
                    sample[self.slot_of_row[row]] = self._to_tensor(pixels)
            if any(image is not None for image in sample):
                yield sample_id, sample

    def _to_tensor(self, pixels: np.ndarray) -> torch.Tensor:
        """Return ``pixels`` as a float tensor from 0 to 1, on the device. They are sent there in
        their own type: uint8 is four times smaller than float."""
        return torch.from_numpy(pixels).to(self.device).float() / 255
