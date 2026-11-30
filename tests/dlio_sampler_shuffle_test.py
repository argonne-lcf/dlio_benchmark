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
