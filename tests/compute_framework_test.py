"""Single-rank compute contract before architecture registrations land."""

import numpy as np
import pytest

from dlio_benchmark.common.enumerations import FrameworkType, Model
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI


@pytest.fixture(autouse=True)
def reset_config_arguments():
    """Each test starts from a fresh config singleton."""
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

    # Evaluation runs forward and loss only, and leaves the mode as it was.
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


@pytest.mark.parametrize("backend", ["torch", "tensorflow"])
def test_default_and_missing_batch_keep_sleep_contract(monkeypatch, backend):
    pytest.importorskip(backend)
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


@pytest.mark.parametrize("backend", ["torch", "tensorflow"])
def test_native_compute_accepts_legacy_model_override(monkeypatch, backend):
    import logging
    from types import SimpleNamespace

    pytest.importorskip(backend)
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

    pytest.importorskip(backend)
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
    args.training_steps = 2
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


@pytest.mark.parametrize("rank", [0, 1])
def test_synthetic_loader_serves_training_steps_on_every_rank(monkeypatch, rank):
    """An uneven sample split must not give ranks different step counts."""
    torch = pytest.importorskip("torch")
    args = _args()
    monkeypatch.setattr(args, "total_samples_train", 5)
    monkeypatch.setattr(args, "batch_size", 2)
    monkeypatch.setattr(args, "comm_size", 2)
    monkeypatch.setattr(args, "my_rank", rank)
    monkeypatch.setattr(args, "training_steps", 1)
    monkeypatch.setattr(args, "iter_time", 0)
    args.resized_image = np.zeros((3, 5), dtype=np.uint8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader.synthetic_data_loader import SyntheticDataLoader

    loader = SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)
    assert len(list(loader.next())) == 1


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
    from dlio_benchmark.framework import torch_framework as module
    from dftracer.python.ai_common import dftracer as tracer
    from importlib import import_module
    dynamo = import_module("dftracer.python.dynamo")

    backend_calls = []
    compiled = []
    backend = object()
    from dlio_benchmark.framework import framework as base_module
    monkeypatch.setattr(module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(dynamo, "create_backend", lambda **kw: backend_calls.append(kw) or backend)
    monkeypatch.setattr(torch, "compile", lambda model, backend: compiled.append(backend) or model)

    model = torch.nn.Linear(3, 2)
    assert module.TorchFramework._configure_tracing(model) is model
    assert compiled == [backend]
    assert backend_calls == [{"name": "TorchFramework", "enable": True, "autograd": True}]

    events = []
    class FakeTracer:
        tick = 0
        def get_time(self):
            self.tick += 100
            return self.tick
        def log_event(self, name, category, start, duration):
            events.append((name, category, start, duration))

    monkeypatch.setattr(tracer, "get_instance", lambda: FakeTracer())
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
    # backward_pass starts where forward_pass ends
    assert events[1][2] == events[0][2] + events[0][3]


def test_base_train_step_calls_backend_hooks_in_order(monkeypatch):
    from dlio_benchmark.framework import framework as base_module

    calls = []

    class Backend(base_module.Framework):
        init_loader = get_type = start_framework_profiler = None
        stop_framework_profiler = trace_object = compute = None
        finalize = is_nativeio_available = None
        _prepare_inputs = _prepare_target = None

        @classmethod
        def _as_tensor(cls, value):
            return value

        def _forward(self, inputs, target):
            calls.append(("forward", inputs, target))
            return "prediction", "loss", "context"

        def _backward_and_step(self, loss, context):
            calls.append(("backward", loss, context))

        def _synchronize(self):
            calls.append(("sync",))

    Backend.__abstractmethods__ = frozenset()
    backend = Backend.__new__(Backend)

    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", False)
    assert backend._train_step("x", "y") == ("prediction", "loss")
    # Without DFTracer the step still waits for the device once, at the end.
    assert calls == [("forward", "x", "y"), ("backward", "loss", "context"), ("sync",)]

    events = []

    class FakeTracer:
        tick = 0
        def get_time(self):
            self.tick += 10
            return self.tick
        def log_event(self, name, category, start, duration):
            events.append(name)
            calls.append(("event", name))

    calls.clear()
    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(Backend, "_phase_tracer", staticmethod(lambda: FakeTracer()))
    backend._train_step("x", "y")
    assert calls == [
        ("sync",), ("forward", "x", "y"), ("sync",), ("event", "forward_pass"),
        ("backward", "loss", "context"), ("sync",), ("event", "backward_pass"),
    ]


def test_torch_simulated_compute_does_not_select_a_gpu(monkeypatch):
    torch = pytest.importorskip("torch")
    _args()
    from dlio_benchmark.framework.torch_framework import TorchFramework

    from dlio_benchmark.utils.utility import DLIOMPI

    def local_rank():
        raise AssertionError("simulated models must not look up a local GPU")

    selected = []
    monkeypatch.setattr(DLIOMPI.get_instance(), "local_rank", local_rank)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    for model_type in (Model.DEFAULT, Model.SLEEP):
        framework = TorchFramework(False, model_type)
        assert framework.device.type == "cpu"
    assert selected == []



def test_unknown_native_model_is_rejected_but_legacy_name_sleeps():
    from dlio_benchmark.utils.config import LoadConfig

    args = _args()
    with pytest.raises(ValueError, match="Unsupported workload.model.name"):
        LoadConfig(args, {"train": {"compute": True}, "model": {"name": "legacy"}})
    LoadConfig(args, {"train": {"compute": False}, "model": {"name": "legacy"}})
    assert args.model is Model.SLEEP
    from dlio_benchmark.utils.config import GetConfig
    assert GetConfig(args, "model.name") == "legacy"
    with pytest.raises(ValueError, match="Unsupported workload.model.name"):
        LoadConfig(args, {"train": {"compute": True}})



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
    for value in (-1, float("inf"), float("nan"), True, False):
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


def test_synthetic_defaults_to_iterative_sampling_and_others_are_unchanged():
    from dlio_benchmark.common.enumerations import DataLoaderSampler, DataLoaderType

    def derived(loader_type):
        args = ConfigArguments.__new__(ConfigArguments)
        args.comm_size = 1
        args.my_rank = 0
        args.data_loader = loader_type
        args.data_loader_sampler = None
        args.data_loader_classname = None
        args.derive_configurations()
        return args.data_loader_sampler

    assert derived(DataLoaderType.SYNTHETIC) is DataLoaderSampler.ITERATIVE
    for loader_type in (DataLoaderType.NATIVE_DALI, DataLoaderType.CUSTOM, DataLoaderType.NONE):
        assert derived(loader_type) is None


def test_iter_time_defaults_to_zero():
    assert ConfigArguments.iter_time == 0.0


def _validate_args(**fields):
    """A ConfigArguments with class defaults that validate() accepts, plus fields."""
    from dlio_benchmark.common.enumerations import FormatType

    args = ConfigArguments.__new__(ConfigArguments)
    args.format = FormatType.NPZ
    args.do_train = False
    args.do_checkpoint = False
    args.comm_size = 1
    args.num_files_train = 0
    args.num_files_eval = 0
    args.file_list_train = []
    args.file_list_eval = []
    for name, value in fields.items():
        setattr(args, name, value)
    return args


@pytest.mark.parametrize("loader_type", ["pytorch", "load_mem"])
def test_tfrecord_rejects_torch_backed_loaders(loader_type):
    from dlio_benchmark.common.enumerations import DataLoaderType, FormatType

    args = _validate_args(format=FormatType.TFRECORD, data_loader=DataLoaderType(loader_type))
    with pytest.raises(Exception, match="tfrecord is not implemented"):
        args.validate()


def test_simulated_train_allows_missing_computation_time():
    from dlio_benchmark.utils.config import LoadConfig

    args = _validate_args()
    LoadConfig(args, {"train": {}})
    args.do_train = True
    assert args.computation_time == {}
    args.validate()

    args.compute = True
    with pytest.raises(Exception, match="workload.train.computation_time"):
        args.validate()


@pytest.mark.parametrize("shuffle_field", ["file_shuffle", "sample_shuffle"])
def test_load_mem_rejects_only_epoch_dependent_shuffling(shuffle_field):
    from dlio_benchmark.common.enumerations import DataLoaderType, Shuffle

    args = _validate_args(data_loader=DataLoaderType.LOAD_MEM, do_train=True, epochs=2,
                          seed_change_epoch=True, computation_time={"mean": 0})
    setattr(args, shuffle_field, Shuffle.SEED)
    with pytest.raises(ValueError, match="epoch-dependent"):
        args.validate()

    args.seed_change_epoch = False
    args.validate()

    args.seed_change_epoch = True
    args.epochs = 1
    args.validate()


def test_native_compute_rejects_multiple_ranks():
    args = _validate_args(do_train=True, compute=True, model=Model.BERT, comm_size=2)
    with pytest.raises(ValueError, match="multiple MPI ranks"):
        args.validate()

    args.comm_size = 1
    args.validate()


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


def test_load_mem_fixed_seed_keeps_first_epoch_file_order():
    from dlio_benchmark.common.enumerations import (
        DataLoaderSampler, DataLoaderType, Shuffle, StorageType,
    )

    args = _args()
    args.data_loader = DataLoaderType.LOAD_MEM
    args.data_loader_sampler = DataLoaderSampler.INDEX
    args.comm_size = 1
    args.my_rank = 0
    args.file_list_train = [f"file_{i}" for i in range(6)]
    args.file_list_eval = []
    args.total_samples_train = 6
    args.total_samples_eval = 0
    args.train_sample_index_sum = 15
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

    # Other loaders keep reshuffling.
    args.data_loader = DataLoaderType.PYTORCH
    args.reconfigure(3)
    assert args.file_list_train != first_epoch_order


def test_native_synthetic_loader_yields_inputs_and_class_zero_targets(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    args.total_samples_train = 8
    args.batch_size = 4
    args.training_steps = 2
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
    assert inputs.dtype == torch.float32
    assert target.shape == (4,)
    assert target.dtype == torch.int64
    assert torch.count_nonzero(inputs) == 0
    assert torch.count_nonzero(target) == 0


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
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: pin_calls.append(tensor) or tensor)
    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader.synthetic_data_loader import SyntheticDataLoader

    SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0)
    expected_tensors = 2 if native else 1
    assert len(pin_calls) == (expected_tensors if pin_memory else 0)


@pytest.mark.parametrize("framework_type", list(FrameworkType))
def test_framework_singleton_rejects_model_change(framework_type, monkeypatch):
    from types import SimpleNamespace

    from dlio_benchmark.framework.framework_factory import FrameworkFactory

    if framework_type is FrameworkType.PYTORCH:
        pytest.importorskip("torch")
        from dlio_benchmark.framework.torch_framework import TorchFramework as framework_cls
    else:
        pytest.importorskip("tensorflow")
        from dlio_benchmark.framework.tf_framework import TFFramework as framework_cls

    existing = SimpleNamespace(model_type=Model.DEFAULT)
    monkeypatch.setattr(framework_cls, f"_{framework_cls.__name__}__instance", existing)

    assert framework_cls.get_instance(False) is existing
    assert framework_cls.get_instance(False, Model.DEFAULT) is existing
    assert framework_cls.get_instance(False, Model.SLEEP) is existing
    with pytest.raises(ValueError, match="already initialized"):
        framework_cls.get_instance(False, Model.BERT)

    native_existing = SimpleNamespace(model_type=Model.BERT)
    monkeypatch.setattr(framework_cls, f"_{framework_cls.__name__}__instance", native_existing)
    # Omitting model (e.g. DataStorage.__init__) reuses the active singleton.
    assert framework_cls.get_instance(False) is native_existing
    assert FrameworkFactory.get_framework(framework_type, False) is native_existing
    assert framework_cls.get_instance(False, Model.BERT) is native_existing
    with pytest.raises(ValueError, match="already initialized"):
        framework_cls.get_instance(False, Model.SLEEP)


def test_native_synthetic_batches_train_and_evaluate(monkeypatch):
    torch = pytest.importorskip("torch")
    args = _args()
    args.total_samples_train = 8
    args.batch_size = 4
    args.training_steps = 2
    args.comm_size = 1
    args.my_rank = 0
    args.resized_image = np.zeros(15, dtype=np.float32)
    monkeypatch.setattr(args, "compute", True)
    monkeypatch.setattr(args, "model", Model.BERT)
    monkeypatch.setattr(args, "iter_time", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from dlio_benchmark.common.enumerations import DatasetType, FormatType
    from dlio_benchmark.data_loader.synthetic_data_loader import SyntheticDataLoader
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    batch = next(iter(SyntheticDataLoader(FormatType.SYNTHETIC, DatasetType.TRAIN, 0).next()))
    monkeypatch.setattr(TorchFramework, "_configure_tracing", staticmethod(lambda model: model))
    model = torch.nn.Linear(15, 2)
    monkeypatch.setattr(ModelFactory, "create_model", lambda framework, model_type: model)
    framework = TorchFramework(False, Model.BERT)

    before = model.bias.detach().clone()
    framework.compute(batch, 1, 1, 0)
    assert not torch.equal(model.bias, before)

    before_eval = [parameter.detach().clone() for parameter in model.parameters()]
    framework.evaluate(batch, 1, 1, 0)
    for parameter, previous in zip(model.parameters(), before_eval):
        assert torch.equal(parameter, previous)
    framework.finalize()


def test_eval_loop_calls_evaluate_not_compute(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from dlio_benchmark import main as main_module

    framework = Mock()
    framework.get_loader.return_value = SimpleNamespace(next=lambda: iter(["b1", "b2"]))
    bench = main_module.DLIOBenchmark.__new__(main_module.DLIOBenchmark)
    bench.framework = framework
    bench.stats = Mock()
    bench.num_samples = 1
    bench.num_files_eval = 4
    bench.batch_size_eval = 2
    bench.comm_size = 1
    bench.eval_time = 0.5

    assert bench._eval(1) == 2
    assert framework.evaluate.call_count == 2
    framework.compute.assert_not_called()


def test_tensorflow_profiler_stop_keeps_upstream_behavior():
    pytest.importorskip("tensorflow")
    from unittest.mock import Mock
    from dlio_benchmark.framework.tf_framework import TFFramework

    framework = TFFramework.__new__(TFFramework)
    framework.profiling = True
    framework.tensorboard = Mock()
    framework.stop_framework_profiler()
    framework.tensorboard.stop.assert_not_called()


def test_evaluation_waits_for_device_work():
    from dlio_benchmark.framework import framework as base_module

    calls = []

    class Backend(base_module.Framework):
        init_loader = get_type = start_framework_profiler = None
        stop_framework_profiler = trace_object = compute = None
        is_nativeio_available = None

        def _prepare_inputs(self, inputs):
            return inputs

        def _prepare_target(self, target):
            return target

        def _eval_step(self, inputs, target):
            calls.append(("eval", inputs, target))
            return "prediction", "loss"

        def _synchronize(self):
            calls.append(("sync",))

    backend = Backend.__new__(Backend)
    backend._model = object()
    assert backend.evaluate_model(1, ("x", "y"), 0) == ("prediction", "loss")
    assert calls == [("eval", "x", "y"), ("sync",)]


@pytest.mark.parametrize("gpus", [[], ["GPU:0"]])
def test_tensorflow_synchronize_waits_only_with_a_gpu(monkeypatch, gpus):
    tf = pytest.importorskip("tensorflow")
    from dlio_benchmark.framework.tf_framework import TFFramework

    synced = []
    monkeypatch.setattr(tf.config, "list_logical_devices", lambda kind=None: gpus)
    monkeypatch.setattr(tf.test.experimental, "sync_devices", lambda: synced.append(True))
    TFFramework.__new__(TFFramework)._synchronize()
    assert synced == ([True] if gpus else [])


def test_framework_subclass_written_for_the_earlier_api_still_works(monkeypatch):
    """A subclass that implements only main's abstract methods and calls
    model(batch, computation_time) keeps working, and evaluation still goes
    through its compute()."""
    _args()
    from dlio_benchmark.framework import framework as base_module

    slept = []
    computed = []
    monkeypatch.setattr(base_module, "sleep", slept.append)

    class Legacy(base_module.Framework):
        def init_loader(self, format_type, epoch, data_loader=None):
            pass

        def get_type(self):
            return "legacy"

        def start_framework_profiler(self):
            pass

        def stop_framework_profiler(self):
            pass

        def trace_object(self, string, step, r):
            pass

        def compute(self, batch, epoch_number, step, computation_time):
            computed.append((batch, epoch_number, step, computation_time))
            return self.model(batch, computation_time)

        def get_loader(self, dataset_type):
            return None

        def is_nativeio_available(self):
            return False

    framework = Legacy()
    assert framework.compute("batch", 1, 1, 0.25) is None
    assert framework.evaluate("batch", 1, 2, 0.5) is None
    assert computed == [("batch", 1, 1, 0.25), ("batch", 1, 2, 0.5)]
    assert slept == [0.25, 0.5]
    assert framework.model(1, "batch", 0.75) is None
    assert slept[-1] == 0.75
    with pytest.raises(TypeError, match="model\\(\\) takes"):
        framework.model("batch")
    assert framework.finalize() is None


@pytest.mark.parametrize("backend", ["pytorch", "tensorflow"])
def test_dlio_benchmark_native_runs_end_to_end_with_storage_factory(monkeypatch, tmp_path, backend):
    """DLIOBenchmark(cfg) must not fail when DataStorage re-queries the singleton."""
    torch = pytest.importorskip("torch")
    if backend == "tensorflow":
        tf = pytest.importorskip("tensorflow")
        from dlio_benchmark.framework.tf_framework import TFFramework as framework_cls

        model = tf.keras.Sequential([
            tf.keras.Input(shape=(2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(2),
        ])
        initial_weights = [v.numpy().copy() for v in model.trainable_variables]
    else:
        from dlio_benchmark.framework.torch_framework import TorchFramework as framework_cls

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(
            framework_cls, "_configure_tracing", staticmethod(lambda m: m)
        )
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))
        initial_weights = [p.detach().clone() for p in model.parameters()]

    # Earlier tests can leave the MPI singleton in the DataLoader-worker state,
    # where DLIOBenchmark cannot use the communicator; start from a parent one.
    from dlio_benchmark.utils.utility import MPIState
    if DLIOMPI.get_instance().mpi_state == MPIState.CHILD_INITIALIZED:
        DLIOMPI.reset()
    _args()
    from dlio_benchmark import main as main_module
    from dlio_benchmark.model.model_factory import ModelFactory

    monkeypatch.setattr(framework_cls, f"_{framework_cls.__name__}__instance", None)
    monkeypatch.setattr(main_module, "dftracer_initialize", False)
    monkeypatch.setattr(main_module, "dftracer_finalize", False)
    monkeypatch.setattr(ModelFactory, "create_model", lambda fw, m: model)

    cfg = {
        "framework": backend,
        "model": {"name": "bert"},
        "train": {"compute": True, "epochs": 1},
        "workflow": {"train": True, "generate_data": False, "evaluation": False},
        "dataset": {
            "num_files_train": 6,
            "num_files_eval": 0,
            "num_samples_per_file": 1,
            "record_length_bytes": 4,
            "data_folder": str(tmp_path / "data"),
        },
        "reader": {"data_loader": "synthetic", "batch_size": 2, "read_threads": 4},
        "storage": {"storage_type": "local_fs", "storage_root": str(tmp_path)},
        "output": {"folder": str(tmp_path / "out")},
    }
    bench = main_module.DLIOBenchmark(cfg)
    assert bench.storage.framework is bench.framework
    bench.initialize()
    bench.run()
    assert bench.framework.storage.framework is bench.framework
    # Synthetic inputs are zeros, so only the bias receives a gradient; check
    # that training updated some parameter rather than the first-layer weights.
    if backend == "tensorflow":
        assert any(not np.array_equal(v.numpy(), w)
                   for v, w in zip(model.trainable_variables, initial_weights))
    else:
        assert any(not torch.equal(p, w) for p, w in zip(model.parameters(), initial_weights))
    bench.finalize()


@pytest.mark.parametrize("do_eval", [False, True])
def test_synthetic_o1_reconfigure_avoids_zero_division_with_high_read_threads(monkeypatch, do_eval):
    """SYNTHETIC keeps file lists empty and works when samples_per_proc < read_threads."""
    import logging
    from types import SimpleNamespace
    from dlio_benchmark.common.enumerations import DataLoaderType, FormatType
    from dlio_benchmark.utils import config as config_module

    comm_size = 4
    reduced_train = 0
    reduced_eval = 0
    for rank in range(comm_size):
        args = ConfigArguments.__new__(ConfigArguments)
        args.logger = logging.getLogger("DLIO")
        args.data_loader = DataLoaderType.SYNTHETIC
        args.format = FormatType.NPZ
        args.do_train = True
        args.do_eval = do_eval
        args.do_checkpoint = False
        args.compute = False
        args.comm_size = comm_size
        args.my_rank = rank
        args.num_files_train = 8
        args.num_files_eval = 8
        args.num_samples_per_file = 1
        args.batch_size = 1
        args.batch_size_eval = 1
        args.read_threads = 4  # samples_per_proc (2) < read_threads (4)
        args.record_length = 4
        args.derive_configurations([], [])
        assert args.file_list_train == []
        assert args.file_list_eval == []
        assert args.num_files_train == 8
        assert args.num_files_eval == (8 if do_eval else 0)
        assert args.training_steps == 2
        assert args.eval_steps == (2 if do_eval else 0)
        args.validate()
        expected_train_local = args._rank_sample_sum(args.total_samples_train)
        expected_eval_local = args._rank_sample_sum(args.total_samples_eval)
        reduced_train += expected_train_local
        reduced_eval += expected_eval_local

        seen = []
        totals = iter([args.train_sample_index_sum, args.eval_sample_index_sum])
        fake_mpi = SimpleNamespace(
            reduce=lambda val: seen.append(val) or next(totals)
        )
        monkeypatch.setattr(config_module.DLIOMPI, "get_instance", lambda: fake_mpi)
        args.reconfigure(1)
        assert seen == [expected_train_local, expected_eval_local]
        assert args.train_file_map == {}
        assert args.val_file_map == {}

    assert reduced_train == 8 * 7 // 2
    assert reduced_eval == (8 * 7 // 2 if do_eval else 0)


def test_non_training_workflows_skip_native_model_and_reject_checkpoint_early(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from dlio_benchmark import main as main_module

    # Multi-rank generate_only must not fail validation or request a native model.
    seen_models = []

    def configure_generate_only(config_args, cfg):
        config_args.do_train = False
        config_args.do_eval = True
        config_args.generate_data = True
        config_args.generate_only = True
        config_args.do_checkpoint = False
        config_args.compute = True
        config_args.model = Model.BERT
        config_args.output_folder = str(tmp_path / "gen")
        config_args.logfile_path = str(tmp_path / "gen" / "dlio.log")

    fake_mpi = SimpleNamespace(comm=Mock(), rank=lambda: 0, size=lambda: 4, nnodes=lambda: 1)
    monkeypatch.setattr(main_module, "LoadConfig", configure_generate_only)
    monkeypatch.setattr(main_module, "dftracer_initialize", False)
    monkeypatch.setattr(main_module.DLIOMPI, "get_instance", lambda: fake_mpi)
    monkeypatch.setattr(
        main_module.FrameworkFactory, "get_framework",
        staticmethod(lambda fw, prof, model=None, communication=None: seen_models.append(model) or Mock()),
    )
    monkeypatch.setattr(main_module.StorageFactory, "get_storage", lambda *a, **kw: Mock())
    monkeypatch.setattr(main_module, "StatsCounter", Mock)
    main_module.DLIOBenchmark({})
    assert seen_models == [Model.DEFAULT]

    # Native checkpointing must be rejected before FrameworkFactory.get_framework().
    ConfigArguments.reset()
    framework_factory = Mock(side_effect=AssertionError("framework must not be constructed"))
    monkeypatch.setattr(main_module.FrameworkFactory, "get_framework", framework_factory)

    def configure_checkpoint(config_args, cfg):
        config_args.do_train = False
        config_args.do_checkpoint = True
        config_args.checkpoint_only = True
        config_args.compute = True
        config_args.model = Model.BERT
        config_args.output_folder = str(tmp_path / "ckpt")

    monkeypatch.setattr(main_module, "LoadConfig", configure_checkpoint)
    monkeypatch.setattr(
        main_module.DLIOMPI, "get_instance",
        lambda: SimpleNamespace(comm=Mock(), rank=lambda: 0, size=lambda: 1),
    )
    with pytest.raises(ValueError, match="Checkpointing native model instances"):
        main_module.DLIOBenchmark({})
    framework_factory.assert_not_called()

    # Multi-rank eval-only (without generate_only/checkpoint_only) is rejected early.
    ConfigArguments.reset()

    def configure_eval_only(config_args, cfg):
        config_args.do_train = False
        config_args.do_eval = True
        config_args.generate_only = False
        config_args.checkpoint_only = False
        config_args.compute = True
        config_args.model = Model.BERT
        config_args.output_folder = str(tmp_path / "eval")

    monkeypatch.setattr(main_module, "LoadConfig", configure_eval_only)
    monkeypatch.setattr(
        main_module.DLIOMPI, "get_instance",
        lambda: SimpleNamespace(comm=Mock(), rank=lambda: 0, size=lambda: 2),
    )
    with pytest.raises(ValueError, match="multiple MPI ranks"):
        main_module.DLIOBenchmark({})
    framework_factory.assert_not_called()


def test_torch_cuda_device_selection_respects_visible_count_and_model_check(monkeypatch):
    torch = pytest.importorskip("torch")
    _args()
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    selected = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    monkeypatch.setattr(TorchFramework, "_configure_tracing", staticmethod(lambda m: m))

    # Unregistered model must fail before mutating active CUDA device.
    with pytest.raises(ValueError, match="Unsupported model type"):
        TorchFramework(False, Model.BERT)
    assert selected == []

    class DummyModel:
        def to(self, device):
            self.moved_to = device
            return self

        def parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    monkeypatch.setattr(ModelFactory, "create_model", lambda fw, m: DummyModel())

    # Single visible GPU (e.g. Slurm --gpus-per-task=1) selects device 0 regardless of local_rank.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(DLIOMPI.get_instance(), "local_rank", lambda: 3)
    fw = TorchFramework(False, Model.BERT)
    assert fw.gpu_id == 0
    assert fw.device == torch.device("cuda", 0)
    assert selected == [0]

    # Out-of-range local_rank with multiple visible GPUs raises a clear ValueError.
    selected.clear()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(DLIOMPI.get_instance(), "local_rank", lambda: 2)
    with pytest.raises(ValueError, match="visible CUDA device count"):
        TorchFramework(False, Model.BERT)
    assert selected == []


def test_torch_phase_events_synchronize_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    from dlio_benchmark.framework.torch_framework import TorchFramework

    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", synced.append)

    fw = TorchFramework.__new__(TorchFramework)
    fw.device = torch.device("cpu")
    fw._synchronize()
    assert synced == []

    cuda_device = torch.device("cuda", 0)
    fw.device = cuda_device
    fw._synchronize()
    assert synced == [cuda_device]


def test_tensorflow_trace_phase_events(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    args = _args()
    from dlio_benchmark.framework import framework as base_module
    from dlio_benchmark.framework.tf_framework import TFFramework
    from dftracer.python.ai_common import dftracer as tracer

    events = []

    class FakeTracer:
        tick = 0

        def get_time(self):
            self.tick += 100
            return self.tick

        def log_event(self, name, category, start, duration):
            events.append((name, category, start, duration))

    monkeypatch.setattr(base_module, "DFTRACER_ENABLE", True)
    monkeypatch.setattr(tracer, "get_instance", lambda: FakeTracer())
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(3,)),
        tf.keras.layers.Dense(2),
    ])
    framework = TFFramework.__new__(TFFramework)
    framework.args = args
    framework._model = model
    framework._has_gpu = False
    framework._configure_training(Model.BERT)
    framework._train_batch(
        (np.ones((4, 3), dtype=np.float32), np.zeros(4, dtype=np.int32))
    )
    assert [event[0] for event in events] == ["forward_pass", "backward_pass"]
    assert all(event[1] == "TFFramework" and event[3] > 0 for event in events)
    assert events[1][2] == events[0][2] + events[0][3]
