from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.statscounter import StatsCounter
from dlio_benchmark.utils.utility import DLIOMPI


def make_stats(start=1, end=0):
    mpi = DLIOMPI.get_instance()
    mpi.initialize()
    args = SimpleNamespace(
        my_rank=mpi.rank(), comm_size=mpi.size(), output_folder=".",
        num_files_train=64, num_files_eval=8, num_samples_per_file=1,
        batch_size=4, batch_size_eval=1, record_length=4096, total_training_steps=0,
        do_train=True, do_eval=True, do_checkpoint=False, generate_only=False,
        au=0.9, metric_exclude_start_steps=start, metric_exclude_end_steps=end,
    )
    with patch.object(ConfigArguments, "get_instance", return_value=args):
        return StatsCounter()


def test_eval_reduces_ranks_per_epoch():
    stats = make_stats()
    stats.start_run()
    stats.eval_au = [95.0, 97.0]
    stats.eval_throughput = [2.0, 3.0]
    stats.args.do_train = False
    stats.end_run()

    metrics = stats.summary["metric"]
    assert metrics["eval_au_percentage"] == [95.0, 97.0]
    assert metrics["eval_throughput_samples_per_second"] == [2 * stats.comm_size, 3 * stats.comm_size]
    assert metrics["eval_au_meet_expectation"] == "success"


@pytest.mark.parametrize("durations, start, end, expected", [
    ([1, 1], 1, 0, 4.0),
    ([1, 2, 3], 0, 0, 2.0),
    ([6, 2, 2, 8], 1, 1, 2.0),
    ([2, 2, 8], 0, 1, 2.0),
    ([1], 1, 0, 0.0),
    ([], 1, 0, 0.0),
])
def test_training_throughput_counts_only_measured_batches(durations, start, end, expected):
    stats = make_stats(start, end)
    stats.start_train(1)
    stats.start_block(1, 1)
    stats.output[1]["proc"]["block1"] = durations
    stats.output[1]["compute"]["block1"] = [d / 2 for d in durations]
    stats.start_timestamp = 0
    stats.end_timestamp = sum(durations)
    stats.compute_metrics_train(1, 1)

    assert stats.output[1]["throughput"]["block1"] == expected
    assert stats.output[1]["au"]["block1"] == (50.0 if expected else 0.0)


def test_epoch_weights_blocks_by_measured_time():
    stats = make_stats()
    stats.start_train(1)
    for block, durations in [(1, [1, 1]), (2, [1, 3]), (3, [1])]:
        stats.start_block(1, block)
        key = f"block{block}"
        stats.output[1]["proc"][key] = durations
        stats.output[1]["compute"][key] = [0.5] * len(durations)
        stats.start_timestamp = 0
        stats.end_timestamp = sum(durations)
        stats.compute_metrics_train(1, block)

    stats.end_train(1, 5)
    assert stats.train_throughput == [2.0]  # 8 samples in 4 measured seconds
    assert stats.train_au == [25.0]  # 1 second of compute
