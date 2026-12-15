from types import SimpleNamespace
import logging

import pytest

from dlio_benchmark.data_loader import synthetic_data_loader as module
from dlio_benchmark.data_loader.synthetic_data_loader import SyntheticDataLoader


def _make_loader(num_batches, iter_time=0.0):
    loader = SyntheticDataLoader.__new__(SyntheticDataLoader)
    loader._args = SimpleNamespace(my_rank=0, iter_time=iter_time)
    loader.logger = logging.getLogger("DLIO")
    loader.epoch_number = 1
    loader.num_batches = num_batches
    loader.zero_batch = object()
    loader.zero_target = None
    return loader


def test_getitem_returns_precreated_zero_batch():
    loader = SyntheticDataLoader.__new__(SyntheticDataLoader)
    zero_batch = object()
    loader.zero_batch = zero_batch
    loader.zero_target = None

    assert loader.getitem() is zero_batch


def test_synthetic_fetch_includes_delay_and_batch(monkeypatch):
    loader = _make_loader(num_batches=2, iter_time=0.125)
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

    batches = list(loader.next())
    assert batches == [loader.zero_batch, loader.zero_batch]
    assert events == [
        "fetch.enter",
        ("sleep", 0.125), "fetch.batch",
        ("dlp", {"step": 1}), ("ai", {"step": 1}),
        ("sleep", 0.125), "fetch.batch",
        ("dlp", {"step": 2}), ("ai", {"step": 2}),
        "fetch.exit",
        ("dlp", {"epoch": 2}), ("ai", {"epoch": 2}),
    ]


def test_synthetic_skips_sleep_when_iter_time_is_zero(monkeypatch):
    loader = _make_loader(num_batches=2, iter_time=0.0)
    sleep_calls = []
    monkeypatch.setattr(module.time, "sleep", sleep_calls.append)

    assert len(list(loader.next())) == 2
    assert sleep_calls == []


def test_synthetic_zero_batches_yields_no_fetch_events(monkeypatch):
    loader = _make_loader(num_batches=0, iter_time=0.125)
    events = []

    def tracked_iter(iterable):
        for batch in iterable:
            events.append("fetch.batch")
            yield batch

    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "iter", tracked_iter)
    monkeypatch.setattr(module.time, "sleep", lambda value: events.append(("sleep", value)))

    assert list(loader.next()) == []
    assert events == []
    assert loader.epoch_number == 2


def test_synthetic_rejects_unsupported_numpy_dtype(monkeypatch):
    np = pytest.importorskip("numpy")
    if not hasattr(np, "float128"):
        pytest.skip("numpy.float128 is unavailable on this platform")

    from dlio_benchmark.common.enumerations import DatasetType, FormatType, Model
    from dlio_benchmark.data_loader import base_data_loader

    args = SimpleNamespace(
        total_samples_train=4,
        total_samples_eval=0,
        batch_size=2,
        batch_size_eval=2,
        read_threads=0,
        logger=logging.getLogger("DLIO"),
        resized_image=np.zeros((3, 5), dtype=np.float128),
        training_steps=2,
        eval_steps=0,
        compute=False,
        model=Model.DEFAULT,
        pin_memory=False,
        iter_time=0.0,
        my_rank=0,
    )
    monkeypatch.setattr(
        base_data_loader.ConfigArguments,
        "get_instance",
        staticmethod(lambda: args),
    )

    with pytest.raises(
        ValueError,
        match="does not support NumPy dtype float128",
    ) as exc_info:
        SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)

    assert isinstance(exc_info.value.__cause__, TypeError)
