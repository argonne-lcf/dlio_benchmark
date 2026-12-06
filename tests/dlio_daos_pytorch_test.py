import io
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


class FakeDataset:
    """Map-style DAOS dataset whose scan order is controlled by each test."""

    orders_by_path = {}
    scans = []

    @classmethod
    def reset(cls):
        cls.orders_by_path = {}
        cls.scans = []

    @classmethod
    def set_orders(cls, path, orders):
        cls.orders_by_path[path] = orders

    def __init__(self, pool=None, cont=None, path=None, transform_fn=None):
        orders = self.orders_by_path.get(path, [[]])
        scan = self.scans.count(path)
        self.objects = list(orders[min(scan, len(orders) - 1)])
        self.scans.append(path)
        self.transform_fn = transform_fn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        return self.objects[index][0]

    def __getitems__(self, indices):
        return [self.objects[index][0] for index in indices]

    def worker_init(self, worker_id):
        return None


class FakeWriter:
    def __init__(self, checkpoint, name):
        self.checkpoint = checkpoint
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None

    def write(self, data):
        self.checkpoint.writes[self.name] = bytes(data)


class FakeCheckpoint:
    writes = {}

    def __init__(self, *args, **kwargs):
        self.writes = {}

    def writer(self, name):
        return FakeWriter(self, name)

    def reader(self, name):
        return io.BytesIO(self.writes[name])


@pytest.fixture
def fake_pydaos(monkeypatch):
    FakeDataset.reset()
    FakeCheckpoint.writes = {}
    pydaos = ModuleType("pydaos")
    torch_api = ModuleType("pydaos.torch")
    torch_api.Dataset = FakeDataset
    torch_api.Checkpoint = FakeCheckpoint
    pydaos.torch = torch_api
    monkeypatch.setitem(sys.modules, "pydaos", pydaos)
    monkeypatch.setitem(sys.modules, "pydaos.torch", torch_api)
    return FakeDataset


def make_args(data_folder="/data", files=None, index_map=None):
    files = list(files or [])
    if index_map is None:
        index_map = {index: (path, 0) for index, path in enumerate(files)}
    return SimpleNamespace(
        daos_pool="pool",
        daos_cont="container",
        data_folder=data_folder,
        generate_data=False,
        generate_only=False,
        logger=logging.getLogger("dlio-daos-test"),
        file_list_train=list(files),
        file_list_eval=[],
        train_global_index_map=index_map,
        val_global_index_map={},
    )


def make_storage(monkeypatch, args=None):
    from dlio_benchmark.storage.daos_torch_storage import DaosTorchStorage
    from dlio_benchmark.utils.config import ConfigArguments

    args = args or make_args()
    monkeypatch.setattr(ConfigArguments, "get_instance", staticmethod(lambda: args))
    return DaosTorchStorage("/")


def make_torch_dataset(monkeypatch, dataset_type, selected_files, index_map=None):
    from dlio_benchmark.common.enumerations import FormatType
    from dlio_benchmark.data_loader import daos_torch_data_loader
    from dlio_benchmark.utils.config import ConfigArguments

    args = make_args(files=selected_files, index_map=index_map)
    monkeypatch.setattr(ConfigArguments, "get_instance", staticmethod(lambda: args))
    monkeypatch.setattr(
        daos_torch_data_loader.DLIOMPI,
        "get_instance",
        staticmethod(lambda: SimpleNamespace(rank=lambda: 0)),
    )
    return daos_torch_data_loader.TorchDaosDataset(
        FormatType.NPZ, dataset_type, 0, len(selected_files), num_workers=1, batch_size=1
    )


def test_empty_dataset_is_cached_and_walkable(fake_pydaos, monkeypatch):
    fake_pydaos.set_orders("/data", [[]])
    storage = make_storage(monkeypatch)

    assert storage.walk_node("/data/train") == []
    assert storage.walk_node("/data/train") == []
    assert fake_pydaos.scans == ["/data"]


def test_walk_node_returns_sorted_files_and_directories(fake_pydaos, monkeypatch):
    objects = [
        ("/data/train/sub_b/img_3.npz", 1),
        ("/data/train/sub_a/img_2.npz", 1),
        ("/data/train/sub_a/img_1.npz", 1),
        ("/data/train/sub_a/img_4.npy", 1),
        ("/data/train/sub_a/deeper/img_5.npz", 1),
    ]
    fake_pydaos.set_orders("/data", [objects])
    storage = make_storage(monkeypatch)

    assert storage.walk_node("/data/train") == [
        "/data/train/sub_a",
        "/data/train/sub_b",
    ]
    assert storage.walk_node("/data/train/*/*.npz", use_pattern=True) == [
        "/data/train/sub_a/img_1.npz",
        "/data/train/sub_a/img_2.npz",
        "/data/train/sub_b/img_3.npz",
    ]
    exact_path = "/data/train/sub_a/img_1.npz"
    assert storage.walk_node(exact_path, use_pattern=True) == [exact_path]


def test_sibling_prefix_is_not_a_directory(fake_pydaos, monkeypatch):
    from dlio_benchmark.common.enumerations import MetadataType

    fake_pydaos.set_orders("/data", [[("/data/training/sub/img.npy", 1)]])
    storage = make_storage(monkeypatch)

    assert storage.get_node("/data/train") == MetadataType.FILE
    assert storage.get_node("/data/training") == MetadataType.DIRECTORY


def test_generated_sample_is_written_and_discoverable(fake_pydaos, monkeypatch):
    args = make_args()
    args.generate_data = True
    storage = make_storage(monkeypatch, args)
    name = storage.get_uri("train/img_0.npz")
    assert name == "/data/train/img_0.npz"
    fake_pydaos.set_orders("/data", [[(name, 7)]])

    storage.put_data(name, b"sample")

    assert storage._checkpoint.writes == {name: b"sample"}
    assert storage.walk_node("/data/train") == [name]


def test_checkpoint_load_updates_caller_state(fake_pydaos):
    from dlio_benchmark.checkpointing.pytorch_daos_checkpointing import PyTorchDaosCheckpointing

    expected = {"epoch": 3, "weights": [1, 2, 3]}
    buffer = io.BytesIO()
    torch.save(expected, buffer)
    checkpoint = FakeCheckpoint()
    checkpoint.writes["/checkpoints/model.pt"] = buffer.getvalue()

    mechanism = object.__new__(PyTorchDaosCheckpointing)
    mechanism.args = SimpleNamespace(checkpoint_folder="/checkpoints")
    mechanism.ext = "pt"
    mechanism.logger = logging.getLogger("dlio-daos-test")
    mechanism.ckpt = checkpoint
    state = {"stale": True}

    mechanism.load_state("model", state)

    assert state == expected


def test_rank_local_scan_orders_produce_identical_global_samples(fake_pydaos, monkeypatch):
    from dlio_benchmark.common.enumerations import DatasetType
    from dlio_benchmark.data_loader.torch_data_loader import dlio_sampler

    paths = [f"/data/train/img_{index}.npz" for index in range(6)]
    objects = [(path, 1) for path in paths]
    fake_pydaos.set_orders("/data/train", [objects, list(reversed(objects))])
    rank_zero = make_torch_dataset(monkeypatch, DatasetType.TRAIN, paths)
    rank_one = make_torch_dataset(monkeypatch, DatasetType.TRAIN, paths)

    rank_zero_indices = list(dlio_sampler(0, 2, len(objects), 1))
    rank_one_indices = list(dlio_sampler(1, 2, len(objects), 1))
    rank_zero_samples = [rank_zero[index] for index in rank_zero_indices]
    rank_one_samples = [rank_one[index] for index in rank_one_indices]

    assert rank_zero_samples == paths[:3]
    assert rank_one_samples == paths[3:]
    assert rank_zero_samples + rank_one_samples == paths
    assert rank_one.__getitems__([0, 1]) == paths[:2]
    assert [rank_one[index] for index in rank_one_indices] == paths[3:]


def test_loader_uses_only_configured_files_and_sample_paths(fake_pydaos, monkeypatch):
    from dlio_benchmark.common.enumerations import DatasetType

    selected = ["/data/train/img_2.npz", "/data/train/img_1.npz"]
    objects = [
        ("/data/train/aaa.npy", 1),
        ("/data/train/img_1.npz", 1),
        ("/data/train/img_2.npz", 1),
        ("/data/train/unselected.npz", 1),
    ]
    fake_pydaos.set_orders("/data/train", [objects])
    dataset = make_torch_dataset(monkeypatch, DatasetType.TRAIN, selected)

    assert [obj[0] for obj in dataset.dataset.objects] == sorted(selected)
    assert dataset[0] == selected[0]
    assert dataset[1] == selected[1]
    assert dataset.__getitems__([1, 0]) == [selected[1], selected[0]]


def test_npz_reader_closes_archive(monkeypatch):
    import numpy as np
    from dlio_benchmark.common.enumerations import FormatType
    from dlio_benchmark.data_loader import daos_torch_data_loader

    buffer = io.BytesIO()
    expected = np.array([1, 2, 3])
    np.savez(buffer, x=expected)
    opened = []
    real_load = np.load

    def tracking_load(*args, **kwargs):
        archive = real_load(*args, **kwargs)
        opened.append(archive)
        return archive

    monkeypatch.setattr(daos_torch_data_loader.np, "load", tracking_load)
    read = daos_torch_data_loader.get_format_reader(FormatType.NPZ)

    np.testing.assert_array_equal(read(buffer.getvalue()), expected)
    assert len(opened) == 1
    assert opened[0].zip is None


def test_nonzero_global_ids_use_first_epoch_paths_in_later_order(fake_pydaos, monkeypatch):
    from dlio_benchmark.common.enumerations import DatasetType

    paths = [f"/data/train/img_{index}.npz" for index in range(6)]
    selected = paths[3:]
    index_map = {index: (paths[index], 0) for index in (3, 4, 5)}
    objects = [(path, 1) for path in reversed(paths)]
    fake_pydaos.set_orders("/data/train", [objects])
    dataset = make_torch_dataset(monkeypatch, DatasetType.TRAIN, selected, index_map)

    assert [dataset[index] for index in (5, 3, 4)] == [
        paths[5], paths[3], paths[4],
    ]
    assert dataset.__getitems__([4, 5]) == paths[4:]


def test_format_readers_are_pickleable():
    import pickle
    from dlio_benchmark.common.enumerations import FormatType
    from dlio_benchmark.data_loader.daos_torch_data_loader import get_format_reader

    for format_type in (FormatType.NPZ, FormatType.NPY):
        pickle.dumps(get_format_reader(format_type))
