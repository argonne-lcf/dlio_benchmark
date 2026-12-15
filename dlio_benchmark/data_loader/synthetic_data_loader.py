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

import time
import torch

from dlio_benchmark.common.constants import MODULE_DATA_LOADER
from dlio_benchmark.common.enumerations import DatasetType, DataLoaderType, Model
from dlio_benchmark.data_loader.base_data_loader import BaseDataLoader
from dlio_benchmark.utils.utility import utcnow, Profile, dft_ai

dlp = Profile(MODULE_DATA_LOADER)


class SyntheticDataLoader(BaseDataLoader):
    @dlp.log_init
    def __init__(self, format_type, dataset_type, epoch):
        super().__init__(format_type, dataset_type, epoch, DataLoaderType.SYNTHETIC)
        shape = self._args.resized_image.shape
        # Every rank serves the same number of batches, so the per-step
        # barrier in main._train and main._eval stays matched across ranks.
        self.num_batches = (self._args.training_steps
                            if self.dataset_type is DatasetType.TRAIN
                            else self._args.eval_steps)

        # Pre-create a batch matching what the pytorch DataLoader would produce:
        # each sample is resized_image with shape (H, W), collated into (B, H, W).
        # Use resized_image.shape and dtype directly so this works for any
        # dimensionality and sample type.
        try:
            sample = torch.as_tensor(self._args.resized_image)
        except TypeError as exc:
            raise ValueError(
                "The synthetic data loader does not support NumPy dtype "
                f"{self._args.resized_image.dtype}; choose a PyTorch-compatible dtype."
            ) from exc

        self.zero_batch = torch.zeros(
            (self.batch_size, *shape),
            dtype=sample.dtype,
        )
        # A native model needs targets as well as inputs: class 0 for every
        # sample. Simulated compute keeps the bare input batch.
        self.zero_target = None
        if self._args.compute and self._args.model not in (Model.DEFAULT, Model.SLEEP):
            self.zero_target = torch.zeros(self.batch_size, dtype=torch.int64)
        # Pin only when configured, as the PyTorch DataLoader does.
        if self._args.pin_memory and torch.cuda.is_available():
            self.zero_batch = self.zero_batch.pin_memory()
            if self.zero_target is not None:
                self.zero_target = self.zero_target.pin_memory()

    @dlp.log
    def read(self, init=False):
        return

    @dft_ai.data.item
    def getitem(self):
        if self.zero_target is not None:
            return self.zero_batch, self.zero_target
        return self.zero_batch

    @dlp.log
    def next(self):
        super().next()
        self.logger.debug(
            f"{utcnow()} Iterating pipelines by {self._args.my_rank} rank "
        )
        self.read(True)

        # Same event shape as TorchDataLoader.next(): one dataloader fetch per
        # step, tagged with that step, and the iter_time stall counted as
        # fetch time.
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
        """Serve the synthetic batch; fetch.iter times each next() of this generator."""
        for _ in range(self.num_batches):
            if self._args.iter_time > 0:
                time.sleep(self._args.iter_time)
            yield self.getitem()

    @dlp.log
    def finalize(self):
        return
