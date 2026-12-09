"""
   Copyright (c) 2025, UChicago Argonne, LLC
   All Rights Reserved

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
import copy
import time

import torch

from dlio_benchmark.common.constants import MODULE_DATA_LOADER
from dlio_benchmark.common.enumerations import DataLoaderType
from dlio_benchmark.data_loader.base_data_loader import BaseDataLoader
from dlio_benchmark.data_loader.torch_data_loader import TorchDataLoader
from dlio_benchmark.utils.utility import Profile, dft_ai

dlp = Profile(MODULE_DATA_LOADER)
def _pin_batch(batch):
    """Recursively pin tensors while preserving container types."""
    if isinstance(batch, torch.Tensor):
        return batch if batch.is_pinned() else batch.pin_memory()
    if isinstance(batch, (tuple, list)):
        pinned = [_pin_batch(item) for item in batch]
        # A namedtuple takes its fields as separate arguments.
        if isinstance(batch, tuple) and hasattr(batch, "_fields"):
            return type(batch)(*pinned)
        return type(batch)(pinned)
    if isinstance(batch, dict):
        pinned = copy.copy(batch)
        for key, value in batch.items():
            pinned[key] = _pin_batch(value)
        return pinned
    return batch


class LoadMemDataLoader(BaseDataLoader):
    """
    Load Memory Data Loader - Preloads entire dataset into memory for fast access.

    Uses PyTorch's DataLoader internally to read all data once, stores it in
    memory, and then serves batches from the preloaded cache.  Batches are
    stored exactly as the pytorch DataLoader produces them (no channel
    expansion or reshaping) so that the data flowing into the model is
    identical to the pytorch loader path.
    """

    @dlp.log_init
    def __init__(self, format_type, dataset_type, epoch):
        super().__init__(format_type, dataset_type, epoch, DataLoaderType.LOAD_MEM)
        self.logger.info(f"reader.iter_time={self._args.iter_time}")
        self._torch_loader = TorchDataLoader(format_type, dataset_type, epoch)
        self._preloaded_batches = None

    @dlp.log
    def read(self, init=False):
        """Preload all data into memory using the PyTorch dataloader"""
        if self._preloaded_batches is not None:
            # Already preloaded, no need to read again
            return

        self._torch_loader.read()

        self.logger.info("Preloading data")
        # Pin only when configured, as the PyTorch DataLoader does.
        pin_memory = self._args.pin_memory and torch.cuda.is_available()
        # iter_batches() emits no fetch events: the preload is not a training
        # step, and only next() should count as data loading.
        batches = []
        for batch in self._torch_loader.iter_batches():
            # Pin the batch for faster H2D transfer, but do NOT reshape.
            # The batch shape must stay identical to what the pytorch
            # DataLoader yields so that all three loader modes feed the
            # same tensor shape into the framework.
            if pin_memory:
                batch = _pin_batch(batch)
            batches.append(batch)

        self._preloaded_batches = batches
        # Release the underlying DataLoader (and any persistent workers) once
        # preloading finishes; keep self._torch_loader for finalize().
        dataset = getattr(self._torch_loader, "_dataset", None)
        if isinstance(dataset, torch.utils.data.DataLoader):
            iterator = getattr(dataset, "_iterator", None)
            if iterator is not None and hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()
            self._torch_loader._dataset = None
        if self._args.my_rank == 0:
            self.logger.info(f"Preloaded {len(self._preloaded_batches)} batches into memory")

    @dlp.log
    def next(self):
        """Yield batches from preloaded data"""
        super().next()
        if self._preloaded_batches is None:
            self.read(True)

        if not self._preloaded_batches:
            self.logger.warning("No preloaded batches are available for iteration.")
            return

        # Same event shape as TorchDataLoader.next(): one dataloader fetch per
        # step, with the iter_time stall counted as fetch time.
        step = 1
        for batch in dft_ai.dataloader.fetch.iter(self._serve()):
            dlp.update(step=step)
            dft_ai.update(step=step)
            step += 1
            yield batch
        self.epoch_number += 1
        dlp.update(epoch=self.epoch_number)
        dft_ai.update(epoch=self.epoch_number)

    def _serve(self):
        """Serve cached batches; fetch.iter times each next() of this generator."""
        for batch in self._preloaded_batches:
            if self._args.iter_time > 0:
                time.sleep(self._args.iter_time)
            yield batch

    @dlp.log
    def finalize(self):
        """Clean up resources"""
        self._torch_loader.finalize()
        # Keep _preloaded_batches in memory across epochs
        return
