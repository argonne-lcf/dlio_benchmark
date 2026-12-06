"""
   Copyright (c) 2026, Enakta Labs Ltd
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

Integration tests for DAOS PyTorch storage, data loader and checkpointing, against
the ephemeral DAOS server in tests/daos (run inside that container, see daos_pytorch.md).
"""
import glob
import os
import uuid

import pytest
from hydra import initialize_config_dir, compose

pytest.importorskip("pydaos.torch")

import dlio_benchmark
from dlio_benchmark.common.enumerations import MPIState
from dlio_benchmark.main import DLIOBenchmark
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI
from tests.utils import TEST_TIMEOUT_SECONDS

config_dir = os.path.dirname(dlio_benchmark.__file__) + "/configs/"

DAOS_POOL = os.environ.get("DAOS_POOL", "dlio-pool")
DAOS_CONT = os.environ.get("DAOS_CONT", "dlio-cont")


def run_benchmark(cfg):
    ConfigArguments.reset()
    benchmark = DLIOBenchmark(cfg["workload"])
    benchmark.initialize()
    benchmark.run()
    benchmark.finalize()
    return benchmark


@pytest.fixture
def daos_overrides(tmp_path):
    # worker_init() leaves DLIOMPI in CHILD_INITIALIZED state with read_threads=0
    if DLIOMPI.get_instance().mpi_state == MPIState.CHILD_INITIALIZED:
        DLIOMPI.reset()
    DLIOMPI.get_instance().initialize()

    # all tests share one DAOS container, so each gets its own folders in it
    root = f"/{uuid.uuid4()}"
    return [
        "workload=daos_pytorch",
        f"++workload.output.folder={tmp_path}",
        f"++workload.dataset.daos_pool={DAOS_POOL}",
        f"++workload.dataset.daos_cont={DAOS_CONT}",
        f"++workload.dataset.data_folder={root}/data",
        "++workload.dataset.num_subfolders_train=0",
        "++workload.dataset.num_subfolders_eval=0",
        "++workload.dataset.num_files_train=16",
        "++workload.dataset.num_files_eval=8",
        "++workload.reader.batch_size=2",
        "++workload.reader.batch_size_eval=2",
        "++workload.train.computation_time=0.001",
        "++workload.evaluation.eval_time=0.001",
        f"++workload.checkpoint.checkpoint_daos_pool={DAOS_POOL}",
        f"++workload.checkpoint.checkpoint_daos_cont={DAOS_CONT}",
        f"++workload.checkpoint.checkpoint_folder={root}/checkpoints",
    ]


@pytest.mark.timeout(TEST_TIMEOUT_SECONDS, method="thread")
@pytest.mark.parametrize("fmt", ["npz", "npy"])
def test_daos_gen_data(daos_overrides, fmt):
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config", overrides=daos_overrides + [
            "++workload.workflow.generate_data=True",
            "++workload.workflow.train=False",
            "++workload.workflow.evaluation=False",
            f"++workload.dataset.format={fmt}",
        ])
        benchmark = run_benchmark(cfg)

    data_folder = cfg.workload.dataset.data_folder
    for dataset_type, num_files in [("train", 16), ("valid", 8)]:
        files = benchmark.storage.walk_node(os.path.join(data_folder, dataset_type))
        assert len(files) == num_files
        assert all(f.endswith(f".{fmt}") for f in files)


@pytest.mark.timeout(TEST_TIMEOUT_SECONDS, method="thread")
@pytest.mark.parametrize("fmt, read_threads", [("npz", 0), ("npz", 2), ("npy", 0), ("npy", 2)])
def test_daos_train(daos_overrides, fmt, read_threads):
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config", overrides=daos_overrides + [
            "++workload.workflow.generate_data=True",
            "++workload.workflow.train=True",
            "++workload.workflow.evaluation=True",
            "++workload.train.epochs=2",
            f"++workload.dataset.format={fmt}",
            f"++workload.reader.read_threads={read_threads}",
        ])
        benchmark = run_benchmark(cfg)

    assert len(glob.glob(os.path.join(benchmark.output_folder, "*_output.json"))) == benchmark.comm_size


@pytest.mark.timeout(TEST_TIMEOUT_SECONDS, method="thread")
def test_daos_checkpoint(daos_overrides):
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config", overrides=daos_overrides + [
            "++workload.workflow.generate_data=True",
            "++workload.workflow.train=True",
            "++workload.workflow.evaluation=False",
            "++workload.workflow.checkpoint=True",
            "++workload.train.epochs=2",
            "++workload.checkpoint.epochs_between_checkpoints=1",
            "++workload.reader.read_threads=0",
            "++workload.model.model_size=1024",
            "++workload.model.optimization_groups=[1024,128]",
            "++workload.model.num_layers=2",
            "++workload.model.layer_parameters=[16]",
        ])
        benchmark = run_benchmark(cfg)

    assert len(glob.glob(os.path.join(benchmark.output_folder, "*_output.json"))) == benchmark.comm_size
