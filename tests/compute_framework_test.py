"""Single-rank compute contract before architecture registrations land."""

import numpy as np
import pytest

from dlio_benchmark.common.enumerations import FrameworkType, Model
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI


@pytest.fixture(autouse=True)
def reset_config_arguments():
    ConfigArguments.reset()
    yield
    ConfigArguments.reset()


def _args():
    mpi = DLIOMPI.get_instance()
    try:
        mpi.size()
    except Exception:
        mpi.initialize()
    return ConfigArguments.get_instance()


class _FakeTracer:
    def __init__(self, events):
        self.events = events
        self.tick = 0

    def get_time(self):
        self.tick += 100
        return self.tick

    def log_event(self, name, category, start, duration):
        self.events.append((name, category, start, duration))


@pytest.mark.parametrize("framework", list(FrameworkType))
@pytest.mark.parametrize("model_type", [Model.DEFAULT, Model.SLEEP])
def test_factory_non_model_modes_return_none(framework, model_type):
    from dlio_benchmark.model import ModelFactory

    assert ModelFactory.create_model(framework, model_type) is None


@pytest.mark.parametrize("framework", list(FrameworkType))
def test_factory_rejects_unregistered_model(framework):
    from dlio_benchmark.model import ModelFactory

    with pytest.raises(ValueError, match="Unsupported model type"):
        ModelFactory.create_model(framework, Model.BERT)


def test_factory_rejects_unsupported_framework():
    from dlio_benchmark.model import ModelFactory

    with pytest.raises(ValueError, match="Unsupported framework"):
        ModelFactory.create_model("unsupported", Model.BERT)


def test_torch_forward_backward_and_optimizer(monkeypatch):
    torch = pytest.importorskip("torch")
    _args()
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    # Test the optimizer independently of DFTracer's compiled tracing backend.
    monkeypatch.setattr(
        TorchFramework, "_configure_tracing", staticmethod(lambda model: model)
    )

    def create_model(framework_type, model_type):
        assert framework_type is FrameworkType.PYTORCH
        assert model_type is Model.BERT
        return torch.nn.Linear(3, 2)

    monkeypatch.setattr(ModelFactory, "create_model", create_model)
    framework = TorchFramework(False, Model.BERT)
    before = framework.native_model.weight.detach().clone()
    prediction, loss = framework.compute(
        (np.ones((4, 3), dtype=np.float32), np.zeros(4, dtype=np.int64)),
        1, 1, 0,
    )
    assert tuple(prediction.shape) == (4, 2)
    assert loss.detach().item() > 0
    assert not torch.equal(framework.native_model.weight, before)

    before_eval = framework.native_model.weight.detach().clone()
    prediction, loss = framework.evaluate(
        (np.ones((4, 3), dtype=np.float32), np.zeros(4, dtype=np.int64)),
        1, 1, 0,
    )
    assert tuple(prediction.shape) == (4, 2)
    assert loss.detach().item() > 0
    assert torch.equal(framework.native_model.weight, before_eval)
    assert framework.native_model.training
    framework.finalize()


def test_tensorflow_forward_backward_and_optimizer(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    _args()
    from dlio_benchmark.framework.tf_framework import TFFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(3,)),
        tf.keras.layers.Dense(2),
    ])
    def create_model(framework_type, model_type):
        assert framework_type is FrameworkType.TENSORFLOW
        assert model_type is Model.BERT
        return model

    monkeypatch.setattr(ModelFactory, "create_model", create_model)
    framework = TFFramework(False, Model.BERT)
    before = model.trainable_variables[0].numpy().copy()
    prediction, loss = framework.compute(
        (np.ones((4, 3), dtype=np.float32), np.zeros(4, dtype=np.int32)),
        1, 1, 0,
    )
    assert tuple(prediction.shape) == (4, 2)
    assert float(loss) > 0
    assert not np.array_equal(model.trainable_variables[0].numpy(), before)

    before_eval = model.trainable_variables[0].numpy().copy()
    prediction, loss = framework.evaluate(
        (np.ones((4, 3), dtype=np.float32), np.zeros(4, dtype=np.int32)),
        1, 1, 0,
    )
    assert tuple(prediction.shape) == (4, 2)
    assert float(loss) > 0
    assert np.array_equal(model.trainable_variables[0].numpy(), before_eval)
    framework.finalize()


def test_tensorflow_trace_phase_events(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    args = _args()
    from dlio_benchmark.framework import framework as base_module
    from dlio_benchmark.framework import tf_framework as module
    from dftracer.python.ai_common import dftracer as tracer

    events = []
    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(tracer, "get_instance", lambda: _FakeTracer(events))
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(3,)),
        tf.keras.layers.Dense(2),
    ])
    framework = module.TFFramework.__new__(module.TFFramework)
    framework.args = args
    framework._model = model
    framework._optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)
    framework._loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    )
    monkeypatch.setattr(
        framework, "_prepare_batch",
        lambda batch: (tf.ones((4, 3)), tf.zeros((4,), dtype=tf.int32)),
    )

    framework._train_batch(None)

    assert [event[0] for event in events] == ["forward_pass", "backward_pass"]
    assert all(event[1] == "TFFramework" and event[3] > 0 for event in events)


@pytest.mark.parametrize("has_gpu", [False, True])
def test_tensorflow_trace_synchronizes_when_gpu_is_present(monkeypatch, has_gpu):
    tf = pytest.importorskip("tensorflow")
    _args()
    from unittest.mock import Mock
    from dlio_benchmark.framework.tf_framework import TFFramework

    synchronize = Mock()
    monkeypatch.setattr(
        tf.config, "list_logical_devices",
        lambda device_type: [object()] if device_type == "GPU" and has_gpu else [],
    )
    monkeypatch.setattr(tf.test.experimental, "sync_devices", synchronize)
    framework = TFFramework.__new__(TFFramework)

    framework._synchronize_for_trace()

    assert synchronize.call_count == (1 if has_gpu else 0)


@pytest.mark.parametrize("backend", ["torch", "tensorflow"])
def test_default_and_missing_batch_keep_sleep_contract(monkeypatch, backend):
    _args()
    from dlio_benchmark.framework import framework as base_module
    if backend == "torch":
        from dlio_benchmark.framework import torch_framework as module
        framework = module.TorchFramework(False, Model.DEFAULT)
    else:
        from dlio_benchmark.framework import tf_framework as module
        framework = module.TFFramework(False, Model.DEFAULT)

    calls = []
    monkeypatch.setattr(base_module, "sleep", lambda duration: calls.append(duration))
    assert framework.compute(None, 1, 1, 0.25) is None
    assert calls == [0.25]
    framework.finalize()


def test_framework_preserves_legacy_simulated_subclass(monkeypatch):
    _args()
    from dlio_benchmark.framework import framework as base_module
    from dlio_benchmark.framework.framework import Framework

    class LegacyFramework(Framework):
        def __init__(self):
            super().__init__()
            self.compute_calls = []

        def init_loader(self, format_type, epoch, data_loader=None):
            pass

        def get_type(self):
            return None

        def start_framework_profiler(self):
            pass

        def stop_framework_profiler(self):
            pass

        def trace_object(self, string, step, r):
            return None

        def compute(self, batch, epoch_number, step, computation_time):
            self.compute_calls.append((batch, epoch_number, step, computation_time))
            return self.model(batch, computation_time)

        def get_loader(self, dataset_type):
            return None

        def is_nativeio_available(self):
            return False

    calls = []
    monkeypatch.setattr(base_module, "sleep", lambda duration: calls.append(duration))
    framework = LegacyFramework()

    assert framework.compute(None, 1, 1, 0.25) is None
    assert framework.evaluate(None, 1, 2, 0.5) is None
    assert calls == [0.25, 0.5]
    assert framework.compute_calls == [(None, 1, 1, 0.25), (None, 1, 2, 0.5)]
    framework.finalize()


@pytest.mark.parametrize("backend", ["torch", "tensorflow"])
def test_native_compute_accepts_legacy_model_override(monkeypatch, backend):
    import logging
    from types import SimpleNamespace

    _args()
    from dlio_benchmark.framework import framework as base_module
    if backend == "torch":
        from dlio_benchmark.framework.torch_framework import TorchFramework as framework_type
    else:
        from dlio_benchmark.framework.tf_framework import TFFramework as framework_type

    class LegacyModelOverride(framework_type):
        def model(self, batch, computation_time):
            return batch, computation_time

    framework = LegacyModelOverride.__new__(LegacyModelOverride)
    framework.args = SimpleNamespace(logger=logging.getLogger("DLIO"))
    framework._model = None
    monkeypatch.setattr(
        base_module, "sleep", lambda duration: pytest.fail("legacy override was bypassed")
    )
    batch = object()

    assert framework.compute(batch, 1, 1, 0.25) == (batch, 0.25)
    assert framework.evaluate(batch, 1, 2, 0.5) == (batch, 0.5)


@pytest.mark.parametrize("backend", ["torch", "tensorflow"])
def test_native_evaluation_accepts_legacy_compute_override(monkeypatch, backend):
    import logging
    from types import SimpleNamespace

    _args()
    from dlio_benchmark.framework import framework as base_module
    if backend == "torch":
        from dlio_benchmark.framework.torch_framework import TorchFramework as framework_type
    else:
        from dlio_benchmark.framework.tf_framework import TFFramework as framework_type

    class LegacyComputeOverride(framework_type):
        def compute(self, batch, epoch_number, step, computation_time):
            return batch, epoch_number, step, computation_time

    framework = LegacyComputeOverride.__new__(LegacyComputeOverride)
    framework.args = SimpleNamespace(logger=logging.getLogger("DLIO"))
    framework._model = None
    monkeypatch.setattr(
        base_module, "sleep", lambda duration: pytest.fail("legacy override was bypassed")
    )
    batch = object()

    assert framework.evaluate(batch, 1, 2, 0.5) == (batch, 1, 2, 0.5)


def test_cpu_synthetic_loader_yields_local_batches(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    args.total_samples_train = 8
    args.batch_size = 4
    args.resized_image = np.zeros((3, 5), dtype=np.float32)
    monkeypatch.setattr(args, "compute", False)
    monkeypatch.setattr(args, "model", Model.DEFAULT)
    monkeypatch.setattr(args, "iter_time", 0.125)
    monkeypatch.setenv("DLIO_SLEEP_TIME", "9")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader import synthetic_data_loader as module

    sleep_calls = []
    monkeypatch.setattr(module.time, "sleep", sleep_calls.append)
    loader = module.SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)
    assert tuple(loader.getitem().shape) == (4, 3, 5)
    assert loader.getitem().dtype == torch.float32
    assert not loader.getitem().is_pinned()
    assert len(list(loader.next())) == 2
    assert sleep_calls == [0.125, 0.125]


def test_indexed_binary_generator_lookup_does_not_reference_loader_enum():
    from dlio_benchmark.common.enumerations import FormatType
    from dlio_benchmark.data_generator.generator_factory import GeneratorFactory
    from dlio_benchmark.data_generator.indexed_binary_generator import IndexedBinaryGenerator

    assert isinstance(
        GeneratorFactory.get_generator(FormatType.INDEXED_BINARY),
        IndexedBinaryGenerator,
    )



def test_load_mem_matches_actual_torch_loader_on_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    args.total_samples_train = 8
    args.batch_size = 4
    args.resized_image = np.arange(15, dtype=np.uint8).reshape(3, 5)
    args.file_list_train = [f"dummy_{i}" for i in range(8)]
    args.train_global_index_map = {}
    args.train_file_map = {}
    args.training_steps = 2
    args.epochs = 1
    args.read_threads = 0
    args.prefetch_size = 2
    args.pin_memory = False
    args.reader_class = None
    monkeypatch.setattr(args, "iter_time", 0.125)
    monkeypatch.setenv("DLIO_SLEEP_TIME", "9")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader.torch_data_loader import TorchDataLoader
    from dlio_benchmark.data_loader import load_mem_data_loader as module

    sleep_calls = []
    monkeypatch.setattr(module.time, "sleep", sleep_calls.append)
    source_loader = TorchDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)
    cached_loader = module.LoadMemDataLoader(
        FormatType.SYNTHETIC, DatasetType.TRAIN, 0
    )
    source_loader.read()
    source = list(source_loader.next())
    cached = list(cached_loader.next())
    assert len(source) == len(cached) == 2
    assert sleep_calls == [0.125, 0.125]
    for source_batch, cached_batch in zip(source, cached):
        assert cached_batch.shape == source_batch.shape
        assert cached_batch.dtype == source_batch.dtype
        assert torch.equal(cached_batch, source_batch)
        assert not cached_batch.is_pinned()
    source_loader.finalize()
    cached_loader.finalize()


def test_torch_trace_backend_and_phase_events(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    from dlio_benchmark.framework import framework as base_module
    from dlio_benchmark.framework import torch_framework as module
    from dftracer.python.ai_common import dftracer as tracer
    from importlib import import_module
    dynamo = import_module("dftracer.python.dynamo")

    backend_calls = []
    compiled = []
    backend = object()
    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(dynamo, "create_backend", lambda **kw: backend_calls.append(kw) or backend)
    monkeypatch.setattr(torch, "compile", lambda model, backend: compiled.append(backend) or model)

    model = torch.nn.Linear(3, 2)
    assert module.TorchFramework._configure_tracing(model) is model
    assert compiled == [backend]
    assert backend_calls == [{"name": "TorchFramework", "enable": True, "autograd": True}]

    events = []
    monkeypatch.setattr(tracer, "get_instance", lambda: _FakeTracer(events))
    framework = module.TorchFramework.__new__(module.TorchFramework)
    framework.args = args
    framework.device = torch.device("cpu")
    framework._model = model
    framework._optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    framework._loss_function = torch.nn.CrossEntropyLoss()
    monkeypatch.setattr(
        framework, "_prepare_batch",
        lambda batch: (torch.ones((4, 3)), torch.zeros(4, dtype=torch.long)),
    )
    framework._train_batch(None)
    assert [event[0] for event in events] == ["forward_pass", "backward_pass"]
    assert all(event[1] == "TorchFramework" and event[3] > 0 for event in events)


def test_torch_phase_events_synchronize_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    from unittest.mock import Mock
    from dlio_benchmark.framework import framework as base_module
    from dlio_benchmark.framework import torch_framework as module
    from dftracer.python.ai_common import dftracer as tracer

    events = []
    synchronize = Mock()
    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(tracer, "get_instance", lambda: _FakeTracer(events))

    model = torch.nn.Linear(3, 2)
    framework = module.TorchFramework.__new__(module.TorchFramework)
    framework.args = args
    framework.device = torch.device("cuda", 0)
    framework._model = model
    framework._optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    framework._loss_function = torch.nn.CrossEntropyLoss()
    monkeypatch.setattr(
        framework, "_prepare_batch",
        lambda batch: (torch.ones((4, 3)), torch.zeros(4, dtype=torch.long)),
    )

    framework._train_batch(None)

    assert [event[0] for event in events] == ["forward_pass", "backward_pass"]
    synchronize.assert_called()
    assert all(call.args == (framework.device,) for call in synchronize.call_args_list)


def test_unknown_native_model_is_rejected_but_legacy_name_sleeps():
    from dlio_benchmark.utils.config import LoadConfig

    args = _args()
    with pytest.raises(ValueError, match="Unsupported workload.model.name"):
        LoadConfig(args, {"train": {"compute": True}, "model": {"name": "legacy"}})
    LoadConfig(args, {"train": {"compute": False}, "model": {"name": "legacy"}})
    assert args.model is Model.SLEEP
    from dlio_benchmark.utils.config import GetConfig
    assert GetConfig(args, "model.name") == "legacy"



def test_compute_config_preserves_train_and_eval_batch_sizes():
    from dlio_benchmark.utils.config import LoadConfig

    args = _args()
    LoadConfig(args, {
        "train": {"compute": True},
        "reader": {"batch_size": 5, "batch_size_eval": 3},
    })
    assert args.compute is True
    assert args.batch_size == 5
    assert args.batch_size_eval == 3


def test_reader_iter_time_config_and_validation(monkeypatch):
    from dlio_benchmark.utils.config import GetConfig, LoadConfig

    args = _args()
    monkeypatch.setattr(args, "iter_time", 1.0)
    assert GetConfig(args, "reader.iter_time") == "1.0"
    LoadConfig(args, {"reader": {"iter_time": 0}})
    assert GetConfig(args, "reader.iter_time") == "0.0"
    LoadConfig(args, {"reader": {"iter_time": 0.25}})
    assert GetConfig(args, "reader.iter_time") == "0.25"
    for value in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="reader.iter_time"):
            LoadConfig(args, {"reader": {"iter_time": value}})
    assert args.iter_time == 0.25


@pytest.mark.parametrize("model_type", [Model.DEFAULT, Model.SLEEP, Model.BERT])
@pytest.mark.parametrize("compute", [False, True])
def test_checkpoint_validation_rejects_native_models_only_with_compute(model_type, compute):
    args = ConfigArguments.__new__(ConfigArguments)
    args.comm_size = 1
    args.num_files_train = 0
    args.do_train = False
    args.do_checkpoint = True
    args.compute = compute
    args.model = model_type

    if compute and model_type is Model.BERT:
        with pytest.raises(ValueError, match="Checkpointing native model instances"):
            args.validate()
    else:
        args.validate()


@pytest.mark.parametrize("loader_type", ["pytorch", "dali", "load_mem"])
def test_file_loaders_default_to_indexed_sampling(loader_type):
    from dlio_benchmark.common.enumerations import DataLoaderSampler, DataLoaderType

    args = ConfigArguments.__new__(ConfigArguments)
    args.comm_size = 1
    args.my_rank = 0
    args.data_loader = DataLoaderType(loader_type)
    args.derive_configurations()

    assert args.data_loader_sampler is DataLoaderSampler.INDEX


def test_iter_time_defaults_to_zero():
    args = ConfigArguments.__new__(ConfigArguments)

    assert args.iter_time == 0.0


@pytest.mark.parametrize("loader_type", ["pytorch", "load_mem"])
def test_tfrecord_rejects_torch_backed_loaders(loader_type):
    from dlio_benchmark.common.enumerations import DataLoaderType, FormatType

    args = ConfigArguments.__new__(ConfigArguments)
    args.format = FormatType.TFRECORD
    args.data_loader = DataLoaderType(loader_type)
    args.do_train = False
    args.do_checkpoint = False
    args.comm_size = 1
    args.num_files_train = 0
    args.num_files_eval = 0
    args.file_list_train = []
    args.file_list_eval = []

    with pytest.raises(Exception, match="tfrecord is not implemented"):
        args.validate()


def test_simulated_train_allows_missing_computation_time():
    from dlio_benchmark.utils.config import LoadConfig

    args = ConfigArguments.__new__(ConfigArguments)
    LoadConfig(args, {"train": {}})
    args.do_train = True
    args.do_checkpoint = False
    args.comm_size = 1
    args.num_files_train = 0
    args.num_files_eval = 0
    args.file_list_train = []
    args.file_list_eval = []

    assert args.computation_time == {}
    args.validate()

    args.compute = True
    with pytest.raises(Exception, match="workload.train.computation_time"):
        args.validate()


def test_synthetic_fetch_includes_delay_and_batch(monkeypatch):
    import logging
    from types import SimpleNamespace
    from dlio_benchmark.data_loader import synthetic_data_loader as module

    loader = module.SyntheticDataLoader.__new__(module.SyntheticDataLoader)
    loader._args = SimpleNamespace(my_rank=0, iter_time=0.125)
    loader.logger = logging.getLogger("DLIO")
    loader.num_batches = 1
    loader.epoch_number = 1
    batch = object()
    events = []

    def getitem():
        events.append("getitem")
        return batch

    loader.getitem = getitem
    monkeypatch.setattr(module.time, "sleep", lambda value: events.append(("sleep", value)))
    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "start", lambda: events.append("fetch.start"))
    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "stop", lambda: events.append("fetch.stop"))
    monkeypatch.setattr(module.dft_ai, "update", lambda **kwargs: events.append(("ai", kwargs)))
    monkeypatch.setattr(module.dlp, "update", lambda **kwargs: events.append(("dlp", kwargs)))

    assert list(loader.next()) == [batch]
    assert events == [
        "fetch.start",
        ("sleep", 0.125),
        "getitem",
        ("dlp", {"step": 1}),
        ("ai", {"step": 1}),
        "fetch.stop",
        ("dlp", {"epoch": 2}),
        ("ai", {"epoch": 2}),
    ]


def test_synthetic_zero_batches_do_not_open_fetch(monkeypatch):
    import logging
    from types import SimpleNamespace
    from dlio_benchmark.data_loader import synthetic_data_loader as module

    loader = module.SyntheticDataLoader.__new__(module.SyntheticDataLoader)
    loader._args = SimpleNamespace(my_rank=0, iter_time=0)
    loader.logger = logging.getLogger("DLIO")
    loader.num_batches = 0
    loader.epoch_number = 1
    events = []
    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "start", lambda: events.append("fetch.start"))
    monkeypatch.setattr(module.dft_ai.dataloader.fetch, "stop", lambda: events.append("fetch.stop"))
    monkeypatch.setattr(module.dft_ai, "update", lambda **kwargs: events.append(("ai", kwargs)))
    monkeypatch.setattr(module.dlp, "update", lambda **kwargs: events.append(("dlp", kwargs)))

    assert list(loader.next()) == []
    assert events == [("dlp", {"epoch": 2}), ("ai", {"epoch": 2})]


@pytest.mark.parametrize("framework_type", list(FrameworkType))
def test_framework_singleton_rejects_model_change(framework_type, monkeypatch):
    from types import SimpleNamespace

    if framework_type is FrameworkType.PYTORCH:
        from dlio_benchmark.framework.torch_framework import TorchFramework as framework_cls
    else:
        from dlio_benchmark.framework.tf_framework import TFFramework as framework_cls

    existing = SimpleNamespace(model_type=Model.DEFAULT)
    instance_attribute = f"_{framework_cls.__name__}__instance"
    monkeypatch.setattr(framework_cls, instance_attribute, existing)

    assert framework_cls.get_instance(False, Model.DEFAULT) is existing
    assert framework_cls.get_instance(False, Model.SLEEP) is existing
    with pytest.raises(ValueError, match="already initialized"):
        framework_cls.get_instance(False, Model.BERT)


@pytest.mark.parametrize("shuffle_field", ["file_shuffle", "sample_shuffle"])
def test_load_mem_rejects_only_epoch_dependent_shuffling(shuffle_field):
    from dlio_benchmark.common.enumerations import DataLoaderType, FormatType, Shuffle

    args = ConfigArguments.__new__(ConfigArguments)
    args.format = FormatType.NPZ
    args.data_loader = DataLoaderType.LOAD_MEM
    args.do_train = True
    args.epochs = 2
    args.seed_change_epoch = True
    setattr(args, shuffle_field, Shuffle.SEED)
    args.computation_time = {"mean": 0}
    args.do_checkpoint = False
    args.comm_size = 1
    args.num_files_train = 0
    args.num_files_eval = 0
    args.file_list_train = []
    args.file_list_eval = []

    with pytest.raises(ValueError, match="epoch-dependent"):
        args.validate()

    args.seed_change_epoch = False
    args.validate()

    args.seed_change_epoch = True
    args.epochs = 1
    args.validate()


def test_load_mem_fixed_seed_keeps_first_epoch_file_order():
    from dlio_benchmark.common.enumerations import (
        DataLoaderSampler,
        DataLoaderType,
        Shuffle,
        StorageType,
    )

    args = _args()
    args.data_loader = DataLoaderType.LOAD_MEM
    args.data_loader_sampler = DataLoaderSampler.INDEX
    args.comm_size = 1
    args.my_rank = 0
    args.file_list_train = ["file_0", "file_1"]
    args.file_list_eval = []
    args.total_samples_train = 2
    args.total_samples_eval = 0
    args.train_sample_index_sum = 1
    args.eval_sample_index_sum = 0
    args.num_samples_per_file = 1
    args.read_threads = 0
    args.storage_type = StorageType.LOCAL_FS
    args.file_shuffle = Shuffle.SEED
    args.sample_shuffle = Shuffle.OFF
    args.seed = 123
    args.seed_change_epoch = False

    args.reconfigure(1)
    first_epoch_order = args.file_list_train.copy()
    args.reconfigure(2)

    assert args.file_list_train == first_epoch_order


def test_native_compute_rejects_multiple_ranks():
    from dlio_benchmark.common.enumerations import FormatType

    args = ConfigArguments.__new__(ConfigArguments)
    args.format = FormatType.NPZ
    args.do_train = True
    args.do_checkpoint = False
    args.compute = True
    args.model = Model.BERT
    args.comm_size = 2
    args.num_files_train = 0
    args.num_files_eval = 0
    args.file_list_train = []
    args.file_list_eval = []

    with pytest.raises(ValueError, match="multiple MPI ranks"):
        args.validate()

    args.comm_size = 1
    args.validate()


def test_native_synthetic_loader_trains_and_evaluates(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    args.total_samples_train = 8
    args.batch_size = 4
    args.comm_size = 1
    args.my_rank = 0
    args.resized_image = np.zeros(15, dtype=np.float32)
    monkeypatch.setattr(args, "compute", True)
    monkeypatch.setattr(args, "model", Model.BERT)
    monkeypatch.setattr(args, "iter_time", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader.synthetic_data_loader import SyntheticDataLoader

    loader = SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)
    inputs, target = next(iter(loader.next()))
    assert inputs.shape == (4, 15)
    assert target.shape == (4,)
    assert target.dtype == torch.int64
    assert torch.count_nonzero(inputs) == 0
    assert torch.count_nonzero(target) == 0

    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory
    from dlio_benchmark.utils.utility import DLIOMPI

    monkeypatch.setattr(DLIOMPI.get_instance(), "local_rank", lambda: 0)
    monkeypatch.setattr(
        TorchFramework, "_configure_tracing", staticmethod(lambda model: model)
    )
    model = torch.nn.Linear(15, 2)
    monkeypatch.setattr(ModelFactory, "create_model", lambda framework, model_type: model)
    framework = TorchFramework(False, Model.BERT)

    before = model.bias.detach().clone()
    framework.compute((inputs, target), 1, 1, 0)
    assert not torch.equal(model.bias, before)

    before_eval = [parameter.detach().clone() for parameter in model.parameters()]
    framework.evaluate((inputs, target), 1, 1, 0)
    for parameter, before in zip(model.parameters(), before_eval):
        assert torch.equal(parameter, before)
    framework.finalize()


def test_simulated_torch_does_not_select_cuda(monkeypatch):
    from unittest.mock import Mock

    torch = pytest.importorskip("torch")
    _args()
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.utils.utility import DLIOMPI

    set_device = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    monkeypatch.setattr(
        DLIOMPI.get_instance(), "local_rank",
        Mock(side_effect=AssertionError("simulated models must not select a local GPU")),
    )

    framework = TorchFramework(False, Model.DEFAULT)

    assert framework.device.type == "cpu"
    set_device.assert_not_called()
    framework.finalize()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("pin_memory", [False, True])
def test_synthetic_respects_configured_pin_memory(monkeypatch, native, pin_memory):
    torch = pytest.importorskip("torch")
    args = _args()
    args.total_samples_train = 8
    args.batch_size = 4
    args.comm_size = 1
    args.my_rank = 0
    args.resized_image = np.zeros((3, 5), dtype=np.float32)
    monkeypatch.setattr(args, "compute", native)
    monkeypatch.setattr(args, "model", Model.BERT if native else Model.DEFAULT)
    monkeypatch.setattr(args, "iter_time", 0)
    monkeypatch.setattr(args, "pin_memory", pin_memory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    pin_calls = []
    monkeypatch.setattr(
        torch.Tensor, "pin_memory",
        lambda tensor: pin_calls.append(tensor) or tensor,
    )

    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader.synthetic_data_loader import SyntheticDataLoader

    SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)

    expected_tensors = 2 if native else 1
    assert len(pin_calls) == (expected_tensors if pin_memory else 0)


def test_tensorflow_profiler_stop_retains_base_behavior():
    pytest.importorskip("tensorflow")
    from unittest.mock import Mock
    from dlio_benchmark.framework.tf_framework import TFFramework

    framework = TFFramework.__new__(TFFramework)
    framework.profiling = True
    framework.tensorboard = Mock()

    framework.stop_framework_profiler()

    framework.tensorboard.stop.assert_not_called()


def test_synthetic_defaults_to_iterative_sampling():
    from dlio_benchmark.common.enumerations import DataLoaderSampler, DataLoaderType

    args = ConfigArguments.__new__(ConfigArguments)
    args.comm_size = 1
    args.my_rank = 0
    args.data_loader = DataLoaderType.SYNTHETIC

    args.derive_configurations()

    assert args.data_loader_sampler is DataLoaderSampler.ITERATIVE


@pytest.mark.parametrize("loader_type", ["native_dali", "custom", "none"])
def test_unrelated_loader_sampler_defaults_remain_unset(loader_type):
    from dlio_benchmark.common.enumerations import DataLoaderType

    args = ConfigArguments.__new__(ConfigArguments)
    args.comm_size = 1
    args.my_rank = 0
    args.data_loader = DataLoaderType(loader_type)

    args.derive_configurations()

    assert args.data_loader_sampler is None


def test_native_compute_rejects_before_framework_construction(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from dlio_benchmark import main as main_module

    def configure_native(config_args, cfg):
        config_args.do_train = True
        config_args.compute = True
        config_args.model = Model.BERT

    fake_mpi = SimpleNamespace(comm=Mock(), rank=lambda: 0, size=lambda: 2)
    framework_factory = Mock(side_effect=AssertionError("framework must not be constructed"))
    monkeypatch.setattr(main_module, "LoadConfig", configure_native)
    monkeypatch.setattr(main_module.os, "makedirs", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module.DLIOMPI, "get_instance", lambda: fake_mpi)
    monkeypatch.setattr(main_module.FrameworkFactory, "get_framework", framework_factory)

    with pytest.raises(ValueError, match="multiple MPI ranks"):
        main_module.DLIOBenchmark({})

    framework_factory.assert_not_called()
