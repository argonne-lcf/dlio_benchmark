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


def test_checkpoint_discovery_lists_only_on_rank_zero():
    storage = Mock()
    storage.walk_node.return_value = ["checkpoint-0", "checkpoint-1"]
    benchmark = make_benchmark(storage)

    benchmark._checkpoint()

    assert storage.walk_node.call_count == int(comm.rank == 0)
    benchmark.stats.start_epoch.assert_called_once_with()
    benchmark.stats.end_epoch.assert_called_once_with()


def test_checkpoint_discovery_broadcasts_checkpoint_count():
    storage = Mock()
    storage.walk_node.return_value = ["checkpoint-0", "checkpoint-1"]
    benchmark = make_benchmark(storage, num_checkpoints_read=3)

    expected = "Number of checkpoints to be read: 3 is more than the number of checkpoints available: 2"
    with pytest.raises(Exception, match=f"^{expected}$") as exc_info:
        benchmark._checkpoint()

    assert storage.walk_node.call_count == int(comm.rank == 0)
    messages = comm.gather(str(exc_info.value), root=0)
    if comm.rank == 0:
        assert messages == [expected] * comm.size


def test_checkpoint_discovery_propagates_rank_zero_listing_error():
    storage = Mock()
    if comm.rank == 0:
        storage.walk_node.side_effect = OSError("injected listing failure")
    benchmark = make_benchmark(storage)

    with pytest.raises(RuntimeError) as exc_info:
        benchmark._checkpoint()

    assert "OSError: injected listing failure" in str(exc_info.value)
    assert storage.walk_node.call_count == int(comm.rank == 0)
    errors = comm.gather(str(exc_info.value), root=0)
    if comm.rank == 0:
        assert len(set(errors)) == 1
