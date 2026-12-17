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

# Verifies that the checkpoint option fsync of a workload reaches
# checkpoint_fsync, the field the checkpointing code passes to save_state(),
# and that GetConfig() (dlio_benchmark_query) reports the same value.
#
# Run with real MPI ranks, for example:
#   mpirun -np 2 pytest tests/dlio_checkpoint_fsync_test.py -v
# It also works as a single process (comm_size == 1).

import pytest
from omegaconf import OmegaConf

from dlio_benchmark.utils.config import ConfigArguments, GetConfig, LoadConfig
from dlio_benchmark.utils.utility import DLIOMPI


@pytest.fixture(autouse=True)
def _fresh_singletons():
    ConfigArguments.reset()
    DLIOMPI.reset()
    yield
    ConfigArguments.reset()
    DLIOMPI.reset()


def _load(yaml_text):
    DLIOMPI.get_instance().initialize()
    args = ConfigArguments.get_instance()
    LoadConfig(args, OmegaConf.create(yaml_text))
    return args


def test_checkpoint_fsync_defaults_to_false():
    args = _load("checkpoint:\n  checkpoint_folder: checkpoints\n")
    assert args.checkpoint_fsync is False
    assert GetConfig(args, "checkpoint.fsync") == "False"


@pytest.mark.parametrize("value", [True, False])
def test_checkpoint_fsync_config_value(value):
    # Regression: LoadConfig() stored the option in checkpoint_sync, so
    # checkpoint_fsync kept its default and no checkpoint file was synced.
    args = _load(f"checkpoint:\n  fsync: {value}\n")
    assert args.checkpoint_fsync is value
    assert GetConfig(args, "checkpoint.fsync") == str(value)
