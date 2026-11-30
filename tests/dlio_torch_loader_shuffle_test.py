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

# Integration test for sample_shuffle with the PyTorch loader.
#
# tests/dlio_sampler_shuffle_test.py calls dlio_sampler directly. This test
# runs DLIOBenchmark, so the samples go through TorchDataLoader.read(), and
# compares the order in which they are read with the index map that
# reconfigure() built for the same epoch.
#
# It covers read_threads=0 in particular. There TorchDataset.worker_init(-1)
# unpickles the configuration in the main process, which replaces the
# ConfigArguments singleton, while main.py keeps calling reconfigure() on the
# original object.
#
# Run with real MPI ranks, for example:
#   mpirun -np 2 pytest tests/dlio_torch_loader_shuffle_test.py -v
# It also works as a single process.

import gc
import glob
import os
import shutil

import pytest
from hydra import initialize_config_dir, compose
from mpi4py import MPI

import dlio_benchmark
from dlio_benchmark.common.enumerations import DatasetType
from dlio_benchmark.reader.npz_reader import NPZReader
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI
from tests.utils import TEST_TIMEOUT_SECONDS

comm = MPI.COMM_WORLD
config_dir = os.path.dirname(dlio_benchmark.__file__) + "/configs/"

BATCH_SIZE = 2
SAMPLES_PER_RANK = 16
# one sample per file; a multiple of batch_size * ranks, so main.py does not trim the file list
NUM_FILES = SAMPLES_PER_RANK * comm.size
EPOCHS = 3
DATA_FOLDER = "data/torch_loader_shuffle"
ORDER_LOGS = "data/torch_loader_shuffle_order"
ORDER_LOG_ENV = "DLIO_TEST_ORDER_LOG"
READER = "tests.dlio_torch_loader_shuffle_test.OrderRecordingReader"


class OrderRecordingReader(NPZReader):
    """NPZReader that also logs the index of every training sample it is asked for."""

    def read_index(self, image_idx, step):
        log_dir = os.environ.get(ORDER_LOG_ENV)
        if log_dir and self.dataset_type is DatasetType.TRAIN:
            # one file per rank and process: the main process (read_threads=0) or its only worker
            with open(os.path.join(log_dir, f"order.{self._args.my_rank}.{os.getpid()}.txt"), "a") as f:
                f.write(f"{int(image_idx)}\n")
        return super().read_index(image_idx, step)


def init():
    # A run with read_threads=0 unpickles the configuration in this process, which leaves
    # DLIOMPI in its "child" state; start from a fresh, initialized instance (collective call).
    DLIOMPI.reset()
    DLIOMPI.get_instance().initialize()


def clean():
    comm.Barrier()
    if comm.rank == 0:
        shutil.rmtree(DATA_FOLDER, ignore_errors=True)
        shutil.rmtree(ORDER_LOGS, ignore_errors=True)
        shutil.rmtree("output", ignore_errors=True)
    comm.Barrier()


_dftracer_started = False


def _run(monkeypatch, name, *, read_threads, seed_change_epoch, generate=False):
    """Train EPOCHS epochs; return (read order per epoch, index map order per epoch) of this rank."""
    global _dftracer_started
    from dlio_benchmark.main import DLIOBenchmark, set_dftracer_initialize, set_dftracer_finalize
    # several benchmarks run in this process: start dftracer once and never finalize it in between
    set_dftracer_initialize(not _dftracer_started)
    set_dftracer_finalize(False)
    _dftracer_started = True

    log_dir = os.path.abspath(os.path.join(ORDER_LOGS, name))
    comm.Barrier()
    if comm.rank == 0:
        shutil.rmtree(log_dir, ignore_errors=True)
        os.makedirs(log_dir)
    comm.Barrier()

    # the order of the index map after every reconfigure() call, by epoch number
    map_orders = {}
    reconfigure = ConfigArguments.reconfigure

    def recording_reconfigure(self, epoch_number):
        reconfigure(self, epoch_number)
        map_orders[epoch_number] = [int(i) for i in self.train_global_index_map.keys()]

    monkeypatch.setattr(ConfigArguments, "reconfigure", recording_reconfigure)
    monkeypatch.setenv(ORDER_LOG_ENV, log_dir)
    overrides = ['++workload.workflow.generate_data=' + str(generate),
                 '++workload.workflow.train=True',
                 '++workload.workflow.evaluation=False',
                 '++workload.framework=pytorch',
                 '++workload.reader.data_loader=pytorch',
                 '++workload.dataset.format=npz',
                 f'++workload.dataset.data_folder={DATA_FOLDER}',
                 f'++workload.dataset.num_files_train={NUM_FILES}',
                 '++workload.dataset.num_samples_per_file=1',
                 '++workload.dataset.num_subfolders_train=0',
                 '++workload.dataset.num_subfolders_eval=0',
                 '++workload.dataset.record_length_bytes=1024',
                 f'++workload.reader.batch_size={BATCH_SIZE}',
                 f'++workload.reader.read_threads={read_threads}',
                 '++workload.reader.sample_shuffle=seed',
                 f'++workload.reader.reader_classname={READER}',
                 f'++workload.train.epochs={EPOCHS}',
                 '++workload.train.seed=123',
                 f'++workload.train.seed_change_epoch={seed_change_epoch}',
                 '++workload.train.computation_time=0']
    try:
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name='config', overrides=overrides)
            ConfigArguments.reset()
            benchmark = DLIOBenchmark(cfg['workload'])
            benchmark.initialize()
            benchmark.run()
            benchmark.finalize()
            del benchmark
            gc.collect()
    finally:
        monkeypatch.undo()
        init()
    comm.Barrier()

    logs = glob.glob(os.path.join(log_dir, f"order.{comm.rank}.*.txt"))
    assert len(logs) == 1, f"rank {comm.rank}: expected the reads of one process, found {logs}"
    with open(logs[0]) as f:
        reads = [int(line) for line in f]
    assert len(reads) == EPOCHS * SAMPLES_PER_RANK, \
        f"rank {comm.rank} read {len(reads)} samples, expected {EPOCHS} x {SAMPLES_PER_RANK}"
    read_orders = [reads[e * SAMPLES_PER_RANK:(e + 1) * SAMPLES_PER_RANK] for e in range(EPOCHS)]
    return read_orders, [map_orders[epoch] for epoch in range(1, EPOCHS + 1)]


def _own_block():
    return list(range(comm.rank * SAMPLES_PER_RANK, (comm.rank + 1) * SAMPLES_PER_RANK))


@pytest.mark.timeout(TEST_TIMEOUT_SECONDS, method="thread")
def test_torch_loader_follows_epoch_shuffle(monkeypatch) -> None:
    """Every epoch is read in the order of its own index map, with and without workers."""
    init()
    clean()
    orders = {}
    for read_threads in (0, 1):
        read_orders, map_orders = _run(monkeypatch, f"change_{read_threads}", read_threads=read_threads,
                                       seed_change_epoch=True, generate=(read_threads == 0))
        for epoch in range(EPOCHS):
            assert sorted(read_orders[epoch]) == _own_block()
            assert read_orders[epoch] == map_orders[epoch], \
                f"read_threads={read_threads} rank {comm.rank} epoch {epoch + 1}: " \
                f"read {read_orders[epoch]}, index map {map_orders[epoch]}"
        # seed_change_epoch=True: the index map, and so the read order, differs between epochs
        assert len({tuple(order) for order in map_orders}) > 1
        orders[read_threads] = read_orders
    assert orders[0] == orders[1], "read_threads=0 and read_threads=1 read the samples in a different order"
    clean()


@pytest.mark.timeout(TEST_TIMEOUT_SECONDS, method="thread")
def test_torch_loader_fixed_seed_repeats_epochs(monkeypatch) -> None:
    """With seed_change_epoch off every epoch is read in the same shuffled order."""
    init()
    clean()
    read_orders, map_orders = _run(monkeypatch, "fixed_0", read_threads=0, seed_change_epoch=False, generate=True)
    assert read_orders == map_orders
    assert len({tuple(order) for order in read_orders}) == 1
    assert read_orders[0] != _own_block()
    clean()
