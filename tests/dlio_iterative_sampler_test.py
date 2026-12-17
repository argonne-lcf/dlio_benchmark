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

# Verifies which samples each rank reads with the iterative sampler, which
# the TensorFlow loader uses for every format but tfrecord. reconfigure()
# builds, for each read thread, the list of (sample, file, offset) that the
# reader walks in order.
#
# Run with real MPI ranks, for example:
#   mpirun -np 2 pytest tests/dlio_iterative_sampler_test.py -v
#   mpirun -np 3 --oversubscribe pytest tests/dlio_iterative_sampler_test.py -v
# It also works as a single process (comm_size == 1).

import logging
import os

import numpy as np
import pytest

from dlio_benchmark.common.enumerations import (DataLoaderSampler, DataLoaderType, DatasetType,
                                                Shuffle)
from dlio_benchmark.reader.npz_reader import NPZReader
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI

FILES_PER_RANK = 8
EPOCHS = 3

# The dataset for a number of ranks: (files, samples per file, batch size, read threads).
LAYOUTS = {
    "files_divide_evenly": lambda size: (FILES_PER_RANK * size, 4, 1, 1),
    "one_sample_per_file": lambda size: (FILES_PER_RANK * size, 1, 1, 1),
    "two_read_threads": lambda size: (FILES_PER_RANK * size, 4, 1, 2),
    # size - 1 files are left over when the files are divided among the ranks.
    "files_left_over": lambda size: (FILES_PER_RANK * size + size - 1, 2 * size, 1, 1),
    "fewer_files_than_ranks": lambda size: (max(size - 1, 1), 4 * size, 1, 1),
    # One file is left over, and its last samples do not fill a step on every rank.
    "samples_trimmed": lambda size: (FILES_PER_RANK * size + 1, 3 * size, 2, 1),
}


@pytest.fixture(autouse=True)
def _fresh_singletons():
    ConfigArguments.reset()
    DLIOMPI.reset()
    yield
    ConfigArguments.reset()
    DLIOMPI.reset()


def _setup(layout, file_shuffle=Shuffle.OFF, sample_shuffle=Shuffle.OFF, seed=42):
    DLIOMPI.get_instance().initialize()
    mpi = DLIOMPI.get_instance()
    num_files, samples_per_file, batch_size, read_threads = LAYOUTS[layout](mpi.size())
    args = ConfigArguments.get_instance()
    args.logger = logging.getLogger("dlio_iterative_sampler_test")
    args.comm_size = mpi.size()
    args.my_rank = mpi.rank()
    args.data_loader = DataLoaderType.TENSORFLOW
    args.data_loader_sampler = DataLoaderSampler.ITERATIVE
    args.read_threads = read_threads
    args.batch_size = batch_size
    args.file_shuffle = file_shuffle
    args.sample_shuffle = sample_shuffle
    args.seed = seed
    args.seed_change_epoch = True
    args.num_samples_per_file = samples_per_file
    files = [f"file_{i:03d}.npz" for i in range(num_files)]
    # derive_configurations() leaves out the samples that do not fill a step on every rank.
    samples_per_step = batch_size * mpi.size()
    total = num_files * samples_per_file // samples_per_step * samples_per_step
    args.file_list_train, args.file_list_eval = list(files), []
    args.total_samples_train, args.total_samples_eval = total, 0
    args.train_sample_index_sum, args.eval_sample_index_sum = total * (total - 1) // 2, 0
    return mpi, args, files


def _all_ranks(mpi, mine):
    """What every rank has, in rank order. The tests gather before they check
    anything, so all ranks check the same data and pass or fail together; a
    rank that failed alone would leave the others waiting in the next
    collective call."""
    return mpi.comm().allgather(mine) if mpi.size() > 1 else [mine]


def _reads(mpi, args, epoch):
    """Run reconfigure() for the epoch (as main.py does) and return, for every
    rank, the (file, offset) pairs in the order its read threads walk them,
    one list per read thread."""
    args.reconfigure(epoch)
    file_map = args.train_file_map
    mine = [[(os.path.basename(filename), offset) for _, filename, offset in file_map[thread]]
            for thread in sorted(file_map)]
    return _all_ranks(mpi, mine)


def _flat(threads):
    return [read for thread in threads for read in thread]


def _whole_files(names, samples_per_file):
    return [(f, s) for f in names for s in range(samples_per_file)]


def _block(files, rank, size):
    """The files of a rank: a contiguous block of the file list."""
    per_rank = len(files) // size
    return files[rank * per_rank:(rank + 1) * per_rank]


def _files(reads):
    """The files in the order they are first read."""
    return list(dict.fromkeys(f for f, _ in reads))


def _read_twice(reads):
    return sorted(read for read in set(reads) if reads.count(read) > 1)


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_every_sample_is_read_by_one_rank(layout):
    mpi, args, files = _setup(layout)
    samples = _whole_files(files, args.num_samples_per_file)
    for epoch in range(1, EPOCHS + 1):
        ranks = [_flat(threads) for threads in _reads(mpi, args, epoch)]
        everything = _flat(ranks)
        # Regression: every rank started from the first file, so the first
        # files were read by all ranks and the last ones by none.
        assert not _read_twice(everything), \
            f"samples read more than once: {_read_twice(everything)[:8]}"
        # Every rank reads the same number of samples ...
        assert [len(reads) for reads in ranks] == [args.total_samples_train // mpi.size()] * mpi.size()
        # ... and they are samples of the dataset. If no sample was left out to
        # fill the steps evenly, the ranks read all of them.
        assert set(everything) <= set(samples)
        if args.total_samples_train == len(samples):
            assert sorted(everything) == samples


def test_rank_reads_its_own_files_front_to_back():
    mpi, args, files = _setup("files_divide_evenly")
    for epoch in range(1, EPOCHS + 1):
        ranks = [_flat(threads) for threads in _reads(mpi, args, epoch)]
        for rank, reads in enumerate(ranks):
            assert reads == _whole_files(_block(files, rank, mpi.size()), args.num_samples_per_file)


def test_read_threads_split_the_samples_of_a_rank():
    mpi, args, files = _setup("two_read_threads")
    for rank, threads in enumerate(_reads(mpi, args, 1)):
        block = _whole_files(_block(files, rank, mpi.size()), args.num_samples_per_file)
        assert threads == [block[:len(block) // 2], block[len(block) // 2:]]


def test_files_left_over_are_shared_sample_by_sample():
    mpi, args, files = _setup("files_left_over")
    size, samples_per_file = mpi.size(), args.num_samples_per_file
    left_over = files[len(files) // size * size:]
    block_samples = len(files) // size * samples_per_file
    for epoch in range(1, EPOCHS + 1):
        ranks = [_flat(threads) for threads in _reads(mpi, args, epoch)]
        for rank, reads in enumerate(ranks):
            # A rank first reads its own block of whole files, as it does when
            # the files divide evenly ...
            assert reads[:block_samples] == _whole_files(_block(files, rank, size), samples_per_file)
            # ... and then every size-th sample of the files left over.
            assert reads[block_samples:] == _whole_files(left_over, samples_per_file)[rank::size]


def test_file_shuffle_keeps_the_files_whole():
    mpi, args, files = _setup("files_divide_evenly", file_shuffle=Shuffle.SEED)
    for epoch in range(1, EPOCHS + 1):
        ranks = [_flat(threads) for threads in _reads(mpi, args, epoch)]
        names = [_files(reads) for reads in ranks]
        # Every rank reads whole files, one after the other ...
        for rank, reads in enumerate(ranks):
            assert reads == _whole_files(names[rank], args.num_samples_per_file)
        # ... and across all ranks every file is read by exactly one rank.
        assert sorted(_flat(names)) == files
        if epoch == 1:
            assert names != [_block(files, rank, mpi.size()) for rank in range(mpi.size())]


def test_sample_shuffle_keeps_the_samples_of_a_rank():
    # sample_shuffle must not change which samples a rank reads.
    mpi, args, _ = _setup("files_left_over")
    plain = [sorted(_flat(threads)) for threads in _reads(mpi, args, 1)]
    ConfigArguments.reset()
    DLIOMPI.reset()
    mpi, args, _ = _setup("files_left_over", sample_shuffle=Shuffle.SEED)
    shuffled = [sorted(_flat(threads)) for threads in _reads(mpi, args, 1)]
    assert shuffled == plain


# --- integration: through FormatReader.next(), the way the TensorFlow loader drives it --------
# TensorflowDataset._generator() builds a reader for each read thread in every epoch and takes
# the batches of next() from it.

class _RecordingReader(NPZReader):
    """An NPZ reader that records what next() reads instead of touching files."""

    def __init__(self, thread_index, epoch):
        super().__init__(DatasetType.TRAIN, thread_index, epoch)
        self.reads = []
        self.open_files = set()

    def open(self, filename):
        self.open_files.add(os.path.basename(filename))
        return filename

    def close(self, filename):
        self.open_files.discard(os.path.basename(filename))

    def get_sample(self, filename, sample_index):
        assert os.path.basename(filename) in self.open_files
        self.reads.append((os.path.basename(filename), sample_index))


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_readers_read_every_sample_once(layout):
    mpi, args, files = _setup(layout)
    args.resized_image = np.zeros((2, 2), dtype=np.uint8)
    args.train_global_index_map = args.val_global_index_map = {}
    samples = _whole_files(files, args.num_samples_per_file)
    for epoch in range(1, EPOCHS + 1):
        args.reconfigure(epoch)
        reads, batches, left_open = [], 0, 0
        for thread in sorted(args.train_file_map):
            reader = _RecordingReader(thread, epoch)
            batches += sum(1 for _ in reader.next())
            reads += reader.reads
            left_open = max(left_open, len(reader.open_files))
        ranks = _all_ranks(mpi, (reads, batches, left_open))
        everything = _flat([reads for reads, _, _ in ranks])
        assert not _read_twice(everything), \
            f"samples read more than once: {_read_twice(everything)[:8]}"
        assert len(everything) == args.total_samples_train
        assert set(everything) <= set(samples)
        for reads, batches, left_open in ranks:
            assert batches == len(reads) // args.batch_size
            # next() closes a file when the reader has read as many samples as
            # a file holds, which fits the whole files of a rank's block. The
            # files that are shared stay open until the reader is dropped: in
            # these layouts at most as many files as are left over (one, when
            # the trimming cuts the last file short).
            assert left_open <= max(len(files) % mpi.size(), 1)
