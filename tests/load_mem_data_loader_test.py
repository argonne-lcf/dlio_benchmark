"""Regression tests for iteration over preloaded batches."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dlio_benchmark.data_loader.load_mem_data_loader import LoadMemDataLoader


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loader = LoadMemDataLoader.__new__(LoadMemDataLoader)
    loader._args = SimpleNamespace(my_rank=0, iter_time=0, pin_memory=False)
    loader.logger = logging.getLogger("DLIO")
    loader._preloaded_batches = None
    loader.epoch_number = 1
    loader._torch_loader = Mock()
    return loader


def test_next_warns_when_preloading_produces_no_batches(loader, caplog):
    loader._torch_loader.iter_batches.return_value = iter(())

    with caplog.at_level(logging.WARNING, logger="DLIO"):
        assert list(loader.next()) == []
        assert list(loader.next()) == []

    loader._torch_loader.read.assert_called_once_with()
    loader._torch_loader.iter_batches.assert_called_once_with()
    loader._torch_loader.next.assert_not_called()
    assert loader._preloaded_batches == []
    assert caplog.record_tuples == [
        ("DLIO", logging.WARNING, "No preloaded batches are available for iteration."),
        ("DLIO", logging.WARNING, "No preloaded batches are available for iteration."),
    ]


@pytest.mark.parametrize("already_preloaded", [False, True])
def test_next_yields_batches_without_warning(loader, caplog, already_preloaded):
    batches = [torch.zeros((2, 3)), torch.ones((2, 3))]
    if already_preloaded:
        loader._preloaded_batches = batches.copy()
    else:
        loader._torch_loader.iter_batches.return_value = iter(batches)

    with caplog.at_level(logging.WARNING, logger="DLIO"):
        for _ in range(2):
            result = list(loader.next())
            assert len(result) == len(batches)
            assert all(actual is expected for actual, expected in zip(result, batches))

    assert caplog.record_tuples == []
    if already_preloaded:
        loader._torch_loader.read.assert_not_called()
        loader._torch_loader.iter_batches.assert_not_called()
    else:
        loader._torch_loader.read.assert_called_once_with()
        loader._torch_loader.iter_batches.assert_called_once_with()
        loader._torch_loader.next.assert_not_called()


@pytest.mark.parametrize("pin_memory", [False, True])
def test_read_respects_configured_pin_memory(loader, monkeypatch, pin_memory):
    batches = [torch.zeros((2, 3)), torch.ones((2, 3))]
    loader._args.pin_memory = pin_memory
    loader._torch_loader.iter_batches.return_value = iter(batches)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: False)
    pin_calls = []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: pin_calls.append(tensor) or tensor)

    assert list(loader.next()) == batches
    assert len(pin_calls) == (len(batches) if pin_memory else 0)
    assert all(actual is expected for actual, expected in zip(loader._preloaded_batches, batches))


@pytest.mark.parametrize("pin_memory", [False, True])
def test_read_preserves_namedtuple_batches(loader, monkeypatch, pin_memory):
    from collections import namedtuple

    batch_type = namedtuple("Batch", ["inputs", "targets"])
    batch = batch_type(torch.zeros((2, 3)), torch.ones(2, dtype=torch.int64))
    loader._args.pin_memory = pin_memory
    loader._torch_loader.iter_batches.return_value = iter([batch])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: False)
    pin_calls = []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: pin_calls.append(tensor) or tensor)

    loader.read()

    assert len(loader._preloaded_batches) == 1
    cached = loader._preloaded_batches[0]
    assert isinstance(cached, batch_type)
    assert cached.inputs is batch.inputs
    assert cached.targets is batch.targets
    assert len(pin_calls) == (2 if pin_memory else 0)


def test_failed_preload_discards_partial_batches_on_retry(loader):
    batch = torch.zeros((2, 3))

    def fail_after_one_batch():
        yield batch
        raise RuntimeError("source failed")

    loader._torch_loader.iter_batches.side_effect = fail_after_one_batch
    with pytest.raises(RuntimeError, match="source failed"):
        loader.read()
    assert loader._preloaded_batches is None

    loader._torch_loader.iter_batches.side_effect = None
    loader._torch_loader.iter_batches.return_value = iter([batch])
    loader.read()

    assert loader._preloaded_batches is not None
    assert len(loader._preloaded_batches) == 1
    assert loader._preloaded_batches[0] is batch


def test_next_includes_serving_delay_inside_fetch_events(loader, monkeypatch):
    from dlio_benchmark.data_loader import load_mem_data_loader as module

    batches = [torch.zeros((2, 3)), torch.ones((2, 3))]
    loader._preloaded_batches = batches
    loader._args.iter_time = 0.125
    events = []

    def tracked_iter(iterable):
        events.append("fetch.enter")
        for batch in iterable:
            events.append("fetch.batch")
            yield batch
        events.append("fetch.exit")

    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "iter", tracked_iter)
    monkeypatch.setattr(module.time, "sleep", lambda value: events.append(("sleep", value)))
    monkeypatch.setattr(module.dft_ai, "update", lambda **kwargs: events.append(("ai", kwargs)))
    monkeypatch.setattr(module.dlp, "update", lambda **kwargs: events.append(("dlp", kwargs)))

    assert list(loader.next()) == batches
    assert events == [
        "fetch.enter",
        ("sleep", 0.125), "fetch.batch",
        ("dlp", {"step": 1}), ("ai", {"step": 1}),
        ("sleep", 0.125), "fetch.batch",
        ("dlp", {"step": 2}), ("ai", {"step": 2}),
        "fetch.exit",
        ("dlp", {"epoch": 2}), ("ai", {"epoch": 2}),
    ]


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("pin_memory", [False, True])
def test_read_pins_tensor_values_in_dict_batches(loader, monkeypatch, pin_memory, ordered):
    from collections import OrderedDict

    batch_type = OrderedDict if ordered else dict
    batch = batch_type({
        "data": torch.zeros((2, 3)),
        "target": torch.ones(2, dtype=torch.int64),
        "metadata": "sample",
    })
    loader._args.pin_memory = pin_memory
    loader._torch_loader.iter_batches.return_value = iter([batch])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: False)
    pin_calls = []
    monkeypatch.setattr(
        torch.Tensor, "pin_memory",
        lambda tensor: pin_calls.append(tensor) or tensor,
    )

    loader.read()

    assert len(loader._preloaded_batches) == 1
    cached = loader._preloaded_batches[0]
    assert isinstance(cached, batch_type)
    assert cached["data"] is batch["data"]
    assert cached["target"] is batch["target"]
    assert cached["metadata"] == "sample"
    assert len(pin_calls) == (2 if pin_memory else 0)
    if not pin_memory:
        assert cached is batch


@pytest.mark.parametrize("pin_memory", [False, True])
def test_read_pins_nested_containers_recursively(loader, monkeypatch, pin_memory):
    first = torch.zeros((2, 3))
    second = torch.ones(2, dtype=torch.int64)
    batch = {"items": [(first, second)], "tag": "nested"}
    loader._args.pin_memory = pin_memory
    loader._torch_loader.iter_batches.return_value = iter([batch])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda tensor: False)
    pin_calls = []
    monkeypatch.setattr(
        torch.Tensor, "pin_memory",
        lambda tensor: pin_calls.append(tensor) or tensor,
    )

    loader.read()

    cached = loader._preloaded_batches[0]
    assert cached["tag"] == "nested"
    assert cached["items"][0][0] is first
    assert cached["items"][0][1] is second
    assert len(pin_calls) == (2 if pin_memory else 0)
    if not pin_memory:
        assert cached is batch


def test_next_skips_sleep_when_iter_time_is_zero(loader, monkeypatch):
    from dlio_benchmark.data_loader import load_mem_data_loader as module

    loader._preloaded_batches = [torch.zeros((2, 3))]
    loader._args.iter_time = 0.0
    sleep_calls = []
    monkeypatch.setattr(module.time, "sleep", sleep_calls.append)

    assert len(list(loader.next())) == 1
    assert sleep_calls == []


def test_empty_next_advances_epoch_and_updates_tracers(loader, caplog, monkeypatch):
    from dlio_benchmark.data_loader import load_mem_data_loader as module

    loader._torch_loader.iter_batches.return_value = iter(())
    loader._args.iter_time = 0.125
    events = []

    def tracked_iter(iterable):
        events.append("fetch.enter")
        for batch in iterable:
            events.append("fetch.batch")
            yield batch
        events.append("fetch.exit")

    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "iter", tracked_iter)
    monkeypatch.setattr(module.time, "sleep", lambda value: events.append(("sleep", value)))
    monkeypatch.setattr(module.dft_ai, "update", lambda **kwargs: events.append(("ai", kwargs)))
    monkeypatch.setattr(module.dlp, "update", lambda **kwargs: events.append(("dlp", kwargs)))

    with caplog.at_level(logging.WARNING, logger="DLIO"):
        assert list(loader.next()) == []
        assert loader.epoch_number == 2
        assert list(loader.next()) == []
        assert loader.epoch_number == 3

    loader._torch_loader.read.assert_called_once_with()
    loader._torch_loader.iter_batches.assert_called_once_with()
    assert events == [
        "fetch.enter",
        "fetch.exit",
        ("dlp", {"epoch": 2}),
        ("ai", {"epoch": 2}),
        "fetch.enter",
        "fetch.exit",
        ("dlp", {"epoch": 3}),
        ("ai", {"epoch": 3}),
    ]
    assert caplog.record_tuples == [
        ("DLIO", logging.WARNING, "No preloaded batches are available for iteration."),
        ("DLIO", logging.WARNING, "No preloaded batches are available for iteration."),
    ]
