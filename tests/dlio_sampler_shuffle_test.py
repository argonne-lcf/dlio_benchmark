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

# Verifies that the order in which the PyTorch DataLoader reads samples
# follows the per-epoch shuffle computed by the configuration manager.
#
# Run with real MPI ranks, for example:
#   mpirun -np 4 pytest tests/dlio_sampler_shuffle_test.py -v
# It also works as a single process (comm_size == 1).

import logging

import pytest

from dlio_benchmark.common.enumerations import DatasetType, Shuffle
from dlio_benchmark.data_loader.torch_data_loader import dlio_sampler
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI

NUM_FILES = 32
EPOCHS = 4


@pytest.fixture(autouse=True)
def _fresh_singletons():
    """Each test starts from fresh ConfigArguments / DLIOMPI singletons.

    Building a TorchDataLoader with read_threads=0 unpickles the config in this process, which
    resets DLIOMPI and replaces the ConfigArguments singleton (the same thing happens in a real run).
    """
    ConfigArguments.reset()
    DLIOMPI.reset()
    yield
    ConfigArguments.reset()
    DLIOMPI.reset()


def _setup(shuffle, seed_change_epoch):
    DLIOMPI.get_instance().initialize()
    mpi = DLIOMPI.get_instance()
    args = ConfigArguments.get_instance()
    args.logger = logging.getLogger("dlio_sampler_shuffle_test")
    args.comm_size = mpi.size()
    args.my_rank = mpi.rank()
    args.num_samples_per_file = 1
    args.sample_shuffle = shuffle
    args.seed = 42
    args.seed_change_epoch = seed_change_epoch
    files = [f"file_{i}.npz" for i in range(NUM_FILES)]
    return mpi, args, files


def _epoch_orders(mpi, args, files):
    """Rebuild the index map each epoch (as reconfigure does) and record the
    order the sampler hands to the DataLoader."""
    sampler = dlio_sampler(args.my_rank, args.comm_size, NUM_FILES, EPOCHS,
                           DatasetType.TRAIN)
    orders = []
    for epoch in range(1, EPOCHS + 1):
        args.train_global_index_map, _ = args.get_global_map_index(files, NUM_FILES, epoch)
        orders.append(list(sampler))
    return orders


def test_sampler_follows_epoch_shuffle():
    mpi, args, files = _setup(Shuffle.SEED, seed_change_epoch=True)
    orders = _epoch_orders(mpi, args, files)

    per_rank = (NUM_FILES + args.comm_size - 1) // args.comm_size
    block = list(range(args.my_rank * per_rank,
                       min((args.my_rank + 1) * per_rank, NUM_FILES)))

    for order in orders:
        # Same samples every epoch for this rank, just reordered.
        assert sorted(order) == block
    # Not simply ascending (regression: sampler ignored the shuffle).
    assert any(order != block for order in orders), \
        f"rank {args.my_rank}: sampler always yields ascending order {block}"
    # seed_change_epoch=True -> order differs between epochs.
    assert len({tuple(o) for o in orders}) > 1, \
        f"rank {args.my_rank}: read order identical across epochs: {orders[0]}"

    # Across all ranks every sample is read exactly once in every epoch.
    gathered = mpi.comm().allgather(orders) if mpi.size() > 1 else [orders]
    for epoch in range(EPOCHS):
        all_samples = sorted(s for rank_orders in gathered for s in rank_orders[epoch])
        assert all_samples == list(range(NUM_FILES))


def test_sampler_fixed_seed_repeats_epochs():
    mpi, args, files = _setup(Shuffle.SEED, seed_change_epoch=False)
    orders = _epoch_orders(mpi, args, files)
    # Shuffled, but identical every epoch when the seed is not changed.
    assert len({tuple(o) for o in orders}) == 1
    assert orders[0] != sorted(orders[0]) or len(orders[0]) < 2


def test_sampler_shuffle_off_is_ascending():
    mpi, args, files = _setup(Shuffle.OFF, seed_change_epoch=True)
    for order in _epoch_orders(mpi, args, files):
        assert order == sorted(order)


# --- integration: through TorchDataLoader.read(), the way main.py drives it -------------------
# With read_threads=0, TorchDataset calls worker_init(-1) in this very process. Unpickling the
# config there replaces the ConfigArguments singleton with a copy, while main.py keeps calling
# reconfigure() on the original object. The sampler must follow the original one.

def _loader_setup(shuffle, seed_change_epoch, read_threads):
    from dlio_benchmark.common.enumerations import (DataLoaderSampler, DataLoaderType, FormatType)
    mpi, args, files = _setup(shuffle, seed_change_epoch)
    args.format = FormatType.NPZ
    args.data_loader = DataLoaderType.PYTORCH
    args.data_loader_sampler = DataLoaderSampler.INDEX
    args.read_threads = read_threads
    args.batch_size = args.batch_size_eval = 2
    args.epochs = EPOCHS
    args.total_samples_train = args.total_samples_eval = NUM_FILES
    args.prefetch_size = 0
    args.pin_memory = False
    args.output_folder = "."
    args.data_folder = "data"
    args.checkpoint_folder = "checkpoints"
    args.file_list_train = args.file_list_eval = files
    args.train_file_map = args.val_file_map = {}
    return mpi, args, files


def _read_orders(dataset_type, shuffle, seed_change_epoch, read_threads):
    from dlio_benchmark.data_loader.torch_data_loader import TorchDataLoader
    mpi, args, files = _loader_setup(shuffle, seed_change_epoch, read_threads)
    original = args
    # main.py: reconfigure(1), then build both loaders, then read() train and valid
    original.train_global_index_map, _ = original.get_global_map_index(files, NUM_FILES, 1)
    original.val_global_index_map, _ = original.get_global_map_index(files, NUM_FILES, 1)
    train = TorchDataLoader(original.format, DatasetType.TRAIN, 1)
    valid = TorchDataLoader(original.format, DatasetType.VALID, 1)
    train.read()
    valid.read()
    loader = train if dataset_type is DatasetType.TRAIN else valid
    got, expected = [], []
    for epoch in range(1, EPOCHS + 1):
        # main.py: reconfigure(epoch) on its own (original) args object
        original.train_global_index_map, _ = original.get_global_map_index(files, NUM_FILES, epoch)
        original.val_global_index_map, _ = original.get_global_map_index(files, NUM_FILES, epoch)
        current = (original.train_global_index_map if dataset_type is DatasetType.TRAIN
                   else original.val_global_index_map)
        expected.append([int(k) for k in current])
        got.append(list(loader._dataset.sampler))
    return got, expected


@pytest.mark.parametrize("read_threads", [0, 1])
@pytest.mark.parametrize("dataset_type", [DatasetType.TRAIN, DatasetType.VALID])
def test_loader_read_follows_epoch_shuffle(read_threads, dataset_type):
    got, expected = _read_orders(dataset_type, Shuffle.SEED, True, read_threads)
    assert got == expected, "the sampler did not follow the index map of the current epoch"
    assert len({tuple(o) for o in got}) > 1, f"read order identical across epochs: {got[0]}"


@pytest.mark.parametrize("read_threads", [0, 1])
def test_loader_read_fixed_seed_is_stable(read_threads):
    got, expected = _read_orders(DatasetType.TRAIN, Shuffle.SEED, False, read_threads)
    assert got == expected
    assert len({tuple(o) for o in got}) == 1
    assert got[0] != sorted(got[0]) or len(got[0]) < 2


def test_loader_read_threads_agree():
    """read_threads=0 and read_threads=1 hand the DataLoader the same order in every epoch."""
    zero, _ = _read_orders(DatasetType.TRAIN, Shuffle.SEED, True, 0)
    ConfigArguments.reset()
    DLIOMPI.reset()
    one, _ = _read_orders(DatasetType.TRAIN, Shuffle.SEED, True, 1)
    assert zero == one
