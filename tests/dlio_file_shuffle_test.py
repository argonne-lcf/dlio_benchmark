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

# Verifies that reader.file_shuffle decides which files each rank reads with
# the index sampler (PyTorch loader). reconfigure() shuffles the file lists
# and builds the global index map from them; the sampler yields the keys of
# that map and the reader looks them up.
#
# Run with real MPI ranks, for example:
#   mpirun -np 2 pytest tests/dlio_file_shuffle_test.py -v
# It also works as a single process (comm_size == 1).

import logging
import os

import pytest
from omegaconf import OmegaConf

from dlio_benchmark.common.enumerations import (DataLoaderSampler, DataLoaderType, DatasetType,
                                                FormatType, Shuffle)
from dlio_benchmark.utils.config import ConfigArguments, LoadConfig
from dlio_benchmark.utils.utility import DLIOMPI

FILES_PER_RANK = 8
SAMPLES_PER_FILE = 4
EPOCHS = 3


@pytest.fixture(autouse=True)
def _fresh_singletons():
    ConfigArguments.reset()
    DLIOMPI.reset()
    yield
    ConfigArguments.reset()
    DLIOMPI.reset()


def _setup(file_shuffle, sample_shuffle=Shuffle.OFF, seed=42):
    DLIOMPI.get_instance().initialize()
    mpi = DLIOMPI.get_instance()
    args = ConfigArguments.get_instance()
    args.logger = logging.getLogger("dlio_file_shuffle_test")
    args.comm_size = mpi.size()
    args.my_rank = mpi.rank()
    args.data_loader_sampler = DataLoaderSampler.INDEX
    args.file_shuffle = file_shuffle
    args.sample_shuffle = sample_shuffle
    args.seed = seed
    args.seed_change_epoch = True
    args.num_samples_per_file = SAMPLES_PER_FILE
    files = [f"file_{i:03d}.npz" for i in range(FILES_PER_RANK * mpi.size())]
    total = len(files) * SAMPLES_PER_FILE
    args.file_list_train, args.file_list_eval = list(files), []
    args.total_samples_train, args.total_samples_eval = total, 0
    args.train_sample_index_sum, args.eval_sample_index_sum = total * (total - 1) // 2, 0
    return mpi, args, files


def _reads(args, epoch):
    """Run reconfigure() for the epoch (as main.py does) and return this
    rank's (file, sample) pairs in the order the sampler yields the keys of
    the index map."""
    args.reconfigure(epoch)
    index_map = args.train_global_index_map
    return [(os.path.basename(index_map[k][0]), index_map[k][1]) for k in index_map]


def _block(files, args):
    """The files of this rank without file_shuffle: a contiguous block."""
    per_rank = len(files) // args.comm_size
    return files[args.my_rank * per_rank:(args.my_rank + 1) * per_rank]


def _whole_files(names):
    return [(f, s) for f in names for s in range(SAMPLES_PER_FILE)]


def _files(reads):
    """The files in the order they are first read."""
    return list(dict.fromkeys(f for f, _ in reads))


def _all_ranks(mpi, names):
    gathered = mpi.comm().allgather(names) if mpi.size() > 1 else [names]
    return sorted(f for rank_names in gathered for f in rank_names)


@pytest.mark.parametrize("value, expected", [("off", Shuffle.OFF),  # YAML reads a bare off as False
                                             ("'off'", Shuffle.OFF),
                                             ("on", Shuffle.SEED),  # YAML reads a bare on as True
                                             ("seed", Shuffle.SEED),
                                             ("random", Shuffle.RANDOM)])
def test_file_shuffle_config_value(value, expected):
    DLIOMPI.get_instance().initialize()
    args = ConfigArguments.get_instance()
    LoadConfig(args, OmegaConf.create(f"reader:\n  file_shuffle: {value}\n"))
    assert args.file_shuffle is expected


@pytest.mark.parametrize("mode", [Shuffle.SEED, Shuffle.RANDOM])
def test_index_map_follows_file_shuffle(mode):
    mpi, args, files = _setup(mode)
    block = _block(files, args)
    for epoch in range(1, EPOCHS + 1):
        reads = _reads(args, epoch)
        # The files are read whole, one after the other.
        names = _files(reads)
        assert reads == _whole_files(names)
        if epoch == 1:
            # Regression: with the index sampler every rank read its own
            # contiguous block of the sorted file list.
            assert names != block, \
                f"rank {args.my_rank}: file_shuffle did not change the files read: {names}"
        # Across all ranks every file is read by exactly one rank.
        assert _all_ranks(mpi, names) == files


def test_file_shuffle_seed_is_reproducible():
    _, args, _ = _setup(Shuffle.SEED, seed=42)
    first = _reads(args, 1)
    ConfigArguments.reset()
    DLIOMPI.reset()
    _, args, _ = _setup(Shuffle.SEED, seed=42)
    assert _reads(args, 1) == first
    ConfigArguments.reset()
    DLIOMPI.reset()
    _, args, _ = _setup(Shuffle.SEED, seed=7)
    assert _reads(args, 1) != first


def test_file_shuffle_off_keeps_contiguous_blocks():
    _, args, files = _setup(Shuffle.OFF)
    for epoch in range(1, EPOCHS + 1):
        assert _reads(args, epoch) == _whole_files(_block(files, args))


def test_sample_shuffle_keeps_the_files_file_shuffle_picks():
    # sample_shuffle only reorders the samples of a rank ...
    _, args, files = _setup(Shuffle.OFF, sample_shuffle=Shuffle.SEED)
    sample_only = _reads(args, 1)
    assert sorted(sample_only) == _whole_files(_block(files, args))
    assert sample_only != sorted(sample_only)
    # ... and keeps the files file_shuffle picked.
    ConfigArguments.reset()
    DLIOMPI.reset()
    _, args, _ = _setup(Shuffle.SEED)
    file_only = _reads(args, 1)
    ConfigArguments.reset()
    DLIOMPI.reset()
    _, args, _ = _setup(Shuffle.SEED, sample_shuffle=Shuffle.SEED)
    both = _reads(args, 1)
    assert sorted(both) == sorted(file_only)
    assert both != file_only


# --- integration: through TorchDataLoader.read(), the way main.py drives it -------------------
# The PyTorch loader builds its readers once, in read(), so they keep the index map of the first
# epoch, while the sampler follows the map main.py rebuilds every epoch. What a rank reads is the
# sampler's order looked up in the reader's map.

def _loader_reads(file_shuffle, sample_shuffle=Shuffle.OFF):
    from dlio_benchmark.data_loader.torch_data_loader import TorchDataLoader
    mpi, args, files = _setup(file_shuffle, sample_shuffle)
    args.format = FormatType.NPZ
    args.data_loader = DataLoaderType.PYTORCH
    args.read_threads = 0
    args.batch_size = args.batch_size_eval = 2
    args.epochs = EPOCHS
    args.prefetch_size = 0
    args.pin_memory = False
    args.output_folder = "."
    args.data_folder = "data"
    args.checkpoint_folder = "checkpoints"
    args.train_file_map = args.val_file_map = {}
    # main.py: reconfigure(1), then build the loader and read()
    args.reconfigure(1)
    loader = TorchDataLoader(args.format, DatasetType.TRAIN, 1)
    loader.read()
    reader_map = loader._dataset.dataset.reader.global_index_map
    reads = []
    for epoch in range(1, EPOCHS + 1):
        reads.append([(os.path.basename(reader_map[k][0]), reader_map[k][1])
                      for k in loader._dataset.sampler])
        # main.py: reconfigure(epoch + 1) on its own args object after the epoch
        args.reconfigure(epoch + 1)
    return mpi, args, files, reads


def test_loader_reads_follow_file_shuffle():
    mpi, args, files, reads = _loader_reads(Shuffle.SEED)
    names = _files(reads[0])
    assert names != _block(files, args), \
        f"rank {args.my_rank}: file_shuffle did not change the files read: {names}"
    # Across all ranks every file is read by exactly one rank ...
    assert _all_ranks(mpi, names) == files
    # ... whole, and in the file order of the first epoch in every epoch.
    for epoch_reads in reads:
        assert epoch_reads == _whole_files(names)


def test_loader_reads_with_file_and_sample_shuffle():
    mpi, args, files, reads = _loader_reads(Shuffle.SEED, sample_shuffle=Shuffle.SEED)
    names = sorted(_files(reads[0]))
    assert _all_ranks(mpi, names) == files
    # sample_shuffle reorders the samples of the rank's files every epoch.
    for epoch_reads in reads:
        assert sorted(epoch_reads) == _whole_files(names)
    assert len({tuple(r) for r in reads}) > 1, f"read order identical across epochs: {reads[0]}"
