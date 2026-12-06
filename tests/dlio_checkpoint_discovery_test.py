"""
   Copyright (c) 2026, UChicago Argonne, LLC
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
from types import SimpleNamespace
from unittest.mock import Mock

from mpi4py import MPI
import pytest

from dlio_benchmark.main import DLIOBenchmark


comm = MPI.COMM_WORLD
pytestmark = pytest.mark.skipif(comm.size < 2, reason="requires two MPI ranks")


def make_benchmark(storage, num_checkpoints_read=0):
    # Bypass full benchmark setup; keep these attributes in sync with _checkpoint.
    benchmark = DLIOBenchmark.__new__(DLIOBenchmark)
    benchmark.args = SimpleNamespace(
        checkpoint_folder="checkpoints",
        num_checkpoints_read=num_checkpoints_read,
        num_checkpoints_write=0,
    )
    benchmark.comm = comm
    benchmark.storage = storage
    benchmark.stats = Mock()
    return benchmark


def checkpoint_outcome(benchmark):
    try:
        benchmark._checkpoint()
    except Exception as exc:
        cause = type(exc.__cause__).__name__ if exc.__cause__ is not None else None
        return type(exc).__name__, str(exc), cause
    return None, None, None


def test_checkpoint_discovery_skips_listing_without_reads():
    storage = Mock()
    benchmark = make_benchmark(storage)

    outcome = checkpoint_outcome(benchmark)
    results = comm.allgather((storage.walk_node.call_count, outcome))

    assert results == [(0, (None, None, None))] * comm.size


def test_checkpoint_discovery_lists_only_on_rank_zero():
    storage = Mock()
    storage.walk_node.return_value = ["checkpoint-0", "checkpoint-1"]
    benchmark = make_benchmark(storage, num_checkpoints_read=1)
    benchmark._checkpoint_read = Mock()

    outcome = checkpoint_outcome(benchmark)
    results = comm.allgather((
        storage.walk_node.call_count,
        benchmark.stats.start_epoch.call_count,
        benchmark.stats.end_epoch.call_count,
        benchmark._checkpoint_read.call_count,
        outcome,
    ))

    no_error = (None, None, None)
    expected = [(1, 1, 1, 1, no_error)] + [(0, 1, 1, 1, no_error)] * (comm.size - 1)
    assert results == expected


def test_checkpoint_discovery_broadcasts_checkpoint_count():
    storage = Mock()
    storage.walk_node.return_value = ["checkpoint-0", "checkpoint-1"]
    benchmark = make_benchmark(storage, num_checkpoints_read=3)

    expected = "Number of checkpoints to be read: 3 is more than the number of checkpoints available: 2"
    outcome = checkpoint_outcome(benchmark)
    results = comm.allgather((storage.walk_node.call_count, outcome))

    expected_outcome = ("Exception", expected, None)
    assert results == [(1, expected_outcome)] + [(0, expected_outcome)] * (comm.size - 1)


def test_checkpoint_discovery_propagates_rank_zero_listing_error():
    storage = Mock()
    if comm.rank == 0:
        storage.walk_node.side_effect = OSError("injected listing failure")
    benchmark = make_benchmark(storage, num_checkpoints_read=1)

    outcome = checkpoint_outcome(benchmark)
    results = comm.allgather((storage.walk_node.call_count, outcome))

    message = "Checkpoint listing failed on rank 0: OSError: injected listing failure"
    root_outcome = ("RuntimeError", message, "OSError")
    peer_outcome = ("RuntimeError", message, None)
    assert results == [(1, root_outcome)] + [(0, peer_outcome)] * (comm.size - 1)
