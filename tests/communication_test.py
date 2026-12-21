"""Communication behavior that does not depend on ResNet or UNet."""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_inherited_backend(monkeypatch):
    """Clusters may export TORCH_DISTRIBUTED_BACKEND; tests choose their own."""
    monkeypatch.delenv("TORCH_DISTRIBUTED_BACKEND", raising=False)


def _rank0_bcast(value, root=0):
    """MPI bcast as seen from rank 0: every rank receives rank 0's value."""
    return value


def _free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _run_mpi_sync(backend, force_cpu):
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun is unavailable")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_free_port())
    env["TORCH_DISTRIBUTED_BACKEND"] = backend
    env["DLIO_COMM_TEST_BACKEND"] = backend
    if force_cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    command = [
        "mpirun", "-n", "2", sys.executable,
        "-m", "tests.communication_mpi_worker",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_mpi_gloo_sync():
    _run_mpi_sync("gloo", force_cpu=True)


def test_mpi_nccl_sync():
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices are required for the NCCL smoke test")
    _run_mpi_sync("nccl", force_cpu=False)


def _initialize_mpi():
    from dlio_benchmark.utils.utility import DLIOMPI

    mpi = DLIOMPI.get_instance()
    try:
        mpi.size()
    except Exception:
        mpi.initialize()
    return mpi


def _torch_stub():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    _initialize_mpi()
    from dlio_benchmark.framework.torch_framework import TorchFramework

    framework = object.__new__(TorchFramework)
    framework.args = SimpleNamespace(logger=Mock())
    framework.device = torch.device("cpu")
    framework.gpu_id = 0
    framework.communication = True
    framework._distributed_initialized_here = False
    return framework


def test_disabled_communication_never_initializes_process_group(monkeypatch):
    import torch
    import torch.distributed as distributed

    framework = _torch_stub()
    monkeypatch.setattr(
        distributed, "init_process_group",
        lambda *args, **kwargs: pytest.fail("unexpected process group"),
    )
    module = torch.nn.Linear(1, 1)
    assert framework._configure_distributed(module, False) is module
    framework.finalize()


def test_one_rank_direct_construction_disables_communication(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.utils.utility import DLIOMPI

    framework = _torch_stub()
    monkeypatch.setattr(
        DLIOMPI, "get_instance", staticmethod(lambda: SimpleNamespace(size=lambda: 1))
    )
    monkeypatch.setattr(
        distributed, "init_process_group",
        lambda *args, **kwargs: pytest.fail("unexpected process group"),
    )
    module = torch.nn.Linear(1, 1)
    assert framework._configure_distributed(module, True) is module
    assert framework.communication is False
    framework.args.logger.warning.assert_called_once()
    framework.finalize()


def test_compatible_external_group_is_not_destroyed(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.utils.utility import DLIOMPI

    framework = _torch_stub()
    mpi = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    destroy = Mock()
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)
    monkeypatch.setattr(
        torch.nn.parallel, "DistributedDataParallel", lambda module: module
    )
    module = torch.nn.Linear(1, 1)
    assert framework._configure_distributed(module, True) is module
    framework.finalize()
    destroy.assert_not_called()


def test_incompatible_external_group_is_rejected(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.utils.utility import DLIOMPI

    framework = _torch_stub()
    mpi = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 3)
    destroy = Mock()
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)
    with pytest.raises(ValueError, match="world size"):
        framework._configure_distributed(torch.nn.Linear(1, 1), True)
    framework.finalize()
    destroy.assert_not_called()


def test_owned_group_is_destroyed_if_ddp_wrap_fails(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.utils.utility import DLIOMPI

    framework = _torch_stub()
    comm = Mock()
    comm.bcast.side_effect = _rank0_bcast
    mpi = SimpleNamespace(size=lambda: 2, rank=lambda: 0, comm=lambda: comm)
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23455")
    initialized = False

    def init_group(**kwargs):
        nonlocal initialized
        initialized = True

    def destroy_group():
        nonlocal initialized
        initialized = False

    monkeypatch.setattr(distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(distributed, "init_process_group", init_group)
    destroy = Mock(side_effect=destroy_group)
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)

    def bad_wrapper(module):
        raise RuntimeError("DDP wrap failed")

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", bad_wrapper)
    with pytest.raises(RuntimeError, match="DDP wrap failed"):
        framework._configure_distributed(torch.nn.Linear(1, 1), True)
    assert not initialized
    assert not framework._distributed_initialized_here
    destroy.assert_called_once()


@pytest.mark.parametrize("communication", [False, True])
def test_tensorflow_native_model_rejects_multiple_ranks(monkeypatch, communication):
    from types import SimpleNamespace

    _initialize_mpi()
    from dlio_benchmark.utils.config import ConfigArguments
    ConfigArguments.get_instance()
    from dlio_benchmark.framework.tf_framework import TFFramework
    from dlio_benchmark.common.enumerations import Model
    from dlio_benchmark.utils.utility import DLIOMPI

    monkeypatch.setattr(
        DLIOMPI, "get_instance", staticmethod(lambda: SimpleNamespace(size=lambda: 2, rank=lambda: 0))
    )
    with pytest.raises(NotImplementedError, match="one MPI rank"):
        TFFramework(False, Model.BERT, communication)


@pytest.mark.parametrize("model_type", ["sleep", "default"])
def test_non_native_compute_never_initializes_ddp(monkeypatch, model_type):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace

    from dlio_benchmark.common.enumerations import Model
    from dlio_benchmark.utils.config import ConfigArguments
    from dlio_benchmark.utils.utility import DLIOMPI

    _initialize_mpi()
    ConfigArguments.get_instance()
    from dlio_benchmark.framework.torch_framework import TorchFramework

    mpi = SimpleNamespace(size=lambda: 2, rank=lambda: 0, local_rank=lambda: 0)
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        distributed, "init_process_group",
        lambda **kwargs: pytest.fail("unexpected process group"),
    )
    framework = TorchFramework(False, Model(model_type), communication=True)
    assert framework.native_model is None
    assert framework._training_model is None
    framework.finalize()


def test_owned_group_is_destroyed_if_training_setup_fails(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.common.enumerations import Model
    from dlio_benchmark.utils.config import ConfigArguments
    from dlio_benchmark.utils.utility import DLIOMPI

    _initialize_mpi()
    ConfigArguments.get_instance()
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    comm = Mock()
    comm.bcast.side_effect = _rank0_bcast
    mpi = SimpleNamespace(
        size=lambda: 2, rank=lambda: 0, local_rank=lambda: 0, comm=lambda: comm
    )
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23456")
    initialized = False

    def init_group(**kwargs):
        nonlocal initialized
        initialized = True

    def destroy_group():
        nonlocal initialized
        initialized = False

    monkeypatch.setattr(distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(distributed, "init_process_group", init_group)
    destroy = Mock(side_effect=destroy_group)
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)
    monkeypatch.setattr(
        torch.nn.parallel, "DistributedDataParallel", lambda module: module
    )
    monkeypatch.setattr(
        ModelFactory, "create_model", lambda framework, model_type: torch.nn.Linear(1, 1)
    )

    def fail_training(self, model_type):
        raise RuntimeError("optimizer setup failed")

    monkeypatch.setattr(TorchFramework, "_configure_training", fail_training)
    with pytest.raises(RuntimeError, match="optimizer setup failed"):
        TorchFramework(False, Model.BERT, communication=True)
    assert not initialized
    destroy.assert_called_once()


def test_tracing_wraps_ddp_training_model(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.common.enumerations import Model
    from dlio_benchmark.utils.config import ConfigArguments
    from dlio_benchmark.utils.utility import DLIOMPI

    _initialize_mpi()
    ConfigArguments.get_instance()
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    mpi = SimpleNamespace(size=lambda: 2, rank=lambda: 0, local_rank=lambda: 0)
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_backend", lambda: "gloo")
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    destroy = Mock()
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)
    monkeypatch.setattr(
        ModelFactory, "create_model", lambda framework, model_type: torch.nn.Linear(1, 2)
    )

    class FakeDDP(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *args):
            return self.module(*args)

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", FakeDDP)
    traced = []

    def trace_model(model):
        traced.append(model)
        return SimpleNamespace(module=model)

    monkeypatch.setattr(TorchFramework, "_configure_tracing", staticmethod(trace_model))
    framework = TorchFramework(False, Model.BERT, communication=True)
    assert isinstance(framework._training_model, FakeDDP)
    assert traced == [framework._training_model]
    assert framework._model.module is framework._training_model
    assert list(framework._optimizer.param_groups[0]["params"]) == list(
        framework._training_model.parameters()
    )
    framework.finalize()
    destroy.assert_not_called()


def test_benchmark_failure_releases_framework_group(monkeypatch):
    from unittest.mock import Mock

    _initialize_mpi()
    from dlio_benchmark import main as module

    benchmark = Mock()
    benchmark.run.side_effect = RuntimeError("training failed")
    monkeypatch.setattr(module, "DLIOBenchmark", lambda config: benchmark)
    with pytest.raises(RuntimeError, match="training failed"):
        module.run_benchmark.__wrapped__({"workload": {}})
    benchmark.framework.finalize.assert_called_once()
    benchmark.finalize.assert_not_called()


def test_storage_request_without_model_reuses_communicating_framework(monkeypatch):
    """DataStorage asks for the framework with no model and no communication flag;
    it must get the DDP framework DLIOBenchmark built, unchanged."""
    from dlio_benchmark.common.enumerations import FrameworkType, Model
    from dlio_benchmark.framework.framework_factory import FrameworkFactory
    from dlio_benchmark.framework.torch_framework import TorchFramework

    _initialize_mpi()
    existing = object.__new__(TorchFramework)
    existing.model_type = Model.BERT
    existing.communication = True
    monkeypatch.setattr(TorchFramework, "_TorchFramework__instance", existing)

    assert FrameworkFactory.get_framework(FrameworkType.PYTORCH, False) is existing
    assert existing.communication is True
    with pytest.raises(ValueError, match="cannot reuse"):
        FrameworkFactory.get_framework(FrameworkType.PYTORCH, False, Model.RESNET, True)


@pytest.mark.parametrize("communication", [True, False])
def test_benchmark_passes_communication_to_the_framework(monkeypatch, tmp_path, communication):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark import main as main_module
    from dlio_benchmark.common.enumerations import DataLoaderType, FrameworkType, Model
    from dlio_benchmark.utils.config import ConfigArguments

    requests = []

    def configure(config_args, cfg):
        config_args.framework = FrameworkType.PYTORCH
        config_args.data_loader = DataLoaderType.PYTORCH
        config_args.do_train = True
        config_args.do_checkpoint = False
        config_args.compute = True
        config_args.model = Model.BERT
        config_args.communication = communication
        config_args.output_folder = str(tmp_path / "out")
        config_args.logfile_path = str(tmp_path / "out" / "dlio.log")

    fake_mpi = SimpleNamespace(comm=Mock(), rank=lambda: 0, size=lambda: 2, nnodes=lambda: 1)
    monkeypatch.setattr(main_module, "LoadConfig", configure)
    monkeypatch.setattr(main_module, "dftracer_initialize", False)
    monkeypatch.setattr(main_module.DLIOMPI, "get_instance", lambda: fake_mpi)
    monkeypatch.setattr(
        main_module.FrameworkFactory, "get_framework",
        staticmethod(lambda fw, prof, model=None, communication=None:
                     requests.append((fw, model, communication)) or Mock()),
    )
    monkeypatch.setattr(main_module.StorageFactory, "get_storage", lambda *a, **kw: Mock())
    monkeypatch.setattr(main_module, "StatsCounter", Mock)
    ConfigArguments.reset()
    try:
        if communication:
            main_module.DLIOBenchmark({})
            assert requests == [(FrameworkType.PYTORCH, Model.BERT, True)]
        else:
            # Two ranks without communication would train two separate models.
            with pytest.raises(ValueError, match="needs workload.train.communication=true"):
                main_module.DLIOBenchmark({})
            assert requests == []
    finally:
        ConfigArguments.reset()


# --- Review follow-ups: simulated all-reduce barrier, constructor cleanup,
# --- and conflicting communication modes.


def _train_harness(gradient_sync, steps=3):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.main import DLIOBenchmark

    benchmark = object.__new__(DLIOBenchmark)
    framework = Mock()
    framework.gradient_sync = gradient_sync
    framework.get_loader.return_value = SimpleNamespace(
        next=lambda: iter([object() for _ in range(steps)])
    )
    benchmark.framework = framework
    benchmark.comm = Mock()
    benchmark.stats = Mock()
    benchmark.logger = Mock()
    benchmark.args = SimpleNamespace(computation_time=0.0, my_rank=0)
    benchmark.computation_time = 0.0
    benchmark.num_samples = steps
    benchmark.num_files_train = 1
    benchmark.batch_size = 1
    benchmark.comm_size = 1
    benchmark.total_training_steps = 0
    benchmark.do_checkpoint = False
    return benchmark


@pytest.mark.parametrize(
    "gradient_sync, barriers",
    [(False, 3 + 1), (True, 1)],
    ids=["simulated-all-reduce-per-step", "ddp-epoch-only"],
)
def test_train_barrier_simulates_all_reduce_only_without_gradient_sync(gradient_sync, barriers):
    benchmark = _train_harness(gradient_sync)
    benchmark._train(epoch=1)
    assert benchmark.framework.compute.call_count == 3
    # Per-step barriers stand in for the all-reduce; the epoch barrier stays.
    assert benchmark.comm.barrier.call_count == barriers


def test_train_keeps_barrier_for_frameworks_without_the_flag():
    """A Framework subclass written for main, or a Mock, keeps the simulated barrier."""
    benchmark = _train_harness(gradient_sync=None)
    del benchmark.framework.gradient_sync
    benchmark._train(epoch=1)
    assert benchmark.comm.barrier.call_count == 3 + 1


def test_ddp_wrap_sets_gradient_sync_and_owned_teardown_clears_it(monkeypatch):
    import torch
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.utils.utility import DLIOMPI

    framework = _torch_stub()
    assert framework.gradient_sync is False
    comm = Mock()
    comm.bcast.side_effect = _rank0_bcast
    mpi = SimpleNamespace(size=lambda: 2, rank=lambda: 0, comm=lambda: comm)
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23456")
    initialized = False

    def init_group(**kwargs):
        nonlocal initialized
        initialized = True

    def destroy_group():
        nonlocal initialized
        initialized = False

    monkeypatch.setattr(distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(distributed, "init_process_group", init_group)
    monkeypatch.setattr(distributed, "destroy_process_group", Mock(side_effect=destroy_group))
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", lambda module: module)

    framework._configure_distributed(torch.nn.Linear(1, 1), True)
    assert framework.gradient_sync is True
    framework.finalize()
    assert framework.gradient_sync is False


def _benchmark_with_failing_storage(monkeypatch, tmp_path, framework):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark import main as main_module
    from dlio_benchmark.common.enumerations import DataLoaderType, FrameworkType, Model
    from dlio_benchmark.utils.config import ConfigArguments

    def configure(config_args, cfg):
        config_args.framework = FrameworkType.PYTORCH
        config_args.data_loader = DataLoaderType.PYTORCH
        config_args.do_train = True
        config_args.do_checkpoint = False
        config_args.compute = True
        config_args.model = Model.BERT
        config_args.communication = True
        config_args.output_folder = str(tmp_path / "out")
        config_args.logfile_path = str(tmp_path / "out" / "dlio.log")

    def failing_storage(*args, **kwargs):
        raise RuntimeError("storage unavailable")

    fake_mpi = SimpleNamespace(comm=Mock(), rank=lambda: 0, size=lambda: 2, nnodes=lambda: 1)
    monkeypatch.setattr(main_module, "LoadConfig", configure)
    monkeypatch.setattr(main_module, "dftracer_initialize", False)
    monkeypatch.setattr(main_module.DLIOMPI, "get_instance", lambda: fake_mpi)
    monkeypatch.setattr(
        main_module.FrameworkFactory, "get_framework",
        staticmethod(lambda fw, prof, model=None, communication=None: framework),
    )
    monkeypatch.setattr(main_module.StorageFactory, "get_storage", failing_storage)
    ConfigArguments.reset()
    try:
        with pytest.raises(RuntimeError, match="storage unavailable"):
            main_module.DLIOBenchmark({})
    finally:
        ConfigArguments.reset()


@pytest.mark.parametrize("owned", [True, False], ids=["owned-group", "external-group"])
def test_constructor_failure_after_framework_releases_only_an_owned_group(monkeypatch, tmp_path, owned):
    import torch.distributed as distributed
    from unittest.mock import Mock

    framework = _torch_stub()
    framework._distributed_initialized_here = owned
    framework.gradient_sync = True
    alive = True

    def destroy_group():
        nonlocal alive
        alive = False

    destroy = Mock(side_effect=destroy_group)
    monkeypatch.setattr(distributed, "is_initialized", lambda: alive)
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)

    _benchmark_with_failing_storage(monkeypatch, tmp_path, framework)

    if owned:
        destroy.assert_called_once()
        assert not alive
    else:
        destroy.assert_not_called()
        assert alive


def test_constructor_failure_keeps_the_original_error_if_teardown_fails(monkeypatch, tmp_path):
    from unittest.mock import Mock

    framework = Mock()
    framework.finalize.side_effect = RuntimeError("teardown failed")
    _benchmark_with_failing_storage(monkeypatch, tmp_path, framework)
    framework.finalize.assert_called_once()


def _existing_framework(monkeypatch, framework_type, requested, effective=None):
    """Install a stand-in singleton built for BERT with the given communication mode."""
    from types import SimpleNamespace

    from dlio_benchmark.common.enumerations import FrameworkType, Model
    from dlio_benchmark.utils.utility import DLIOMPI

    _initialize_mpi()
    monkeypatch.setattr(
        DLIOMPI, "get_instance",
        staticmethod(lambda: SimpleNamespace(size=lambda: 2, rank=lambda: 0)),
    )
    if framework_type == FrameworkType.PYTORCH:
        from dlio_benchmark.framework.torch_framework import TorchFramework as cls
        attribute = "_TorchFramework__instance"
    else:
        from dlio_benchmark.framework.tf_framework import TFFramework as cls
        attribute = "_TFFramework__instance"
    existing = object.__new__(cls)
    existing.model_type = Model.BERT
    existing._communication_requested = requested
    existing.communication = requested if effective is None else effective
    monkeypatch.setattr(cls, attribute, existing)
    return existing


@pytest.mark.parametrize("framework_name", ["pytorch", "tensorflow"])
@pytest.mark.parametrize("existing, requested", [(True, False), (False, True)])
def test_same_model_with_a_conflicting_communication_mode_is_rejected(
    monkeypatch, framework_name, existing, requested
):
    from dlio_benchmark.common.enumerations import FrameworkType, Model
    from dlio_benchmark.framework.framework_factory import FrameworkFactory

    framework_type = FrameworkType(framework_name)
    _existing_framework(monkeypatch, framework_type, existing)
    with pytest.raises(ValueError, match=f"communication={existing}; cannot reuse it with communication={requested}"):
        FrameworkFactory.get_framework(framework_type, False, Model.BERT, requested)
    # Model-less callers with an explicit conflicting mode are refused too.
    with pytest.raises(ValueError, match="cannot reuse it with communication"):
        FrameworkFactory.get_framework(framework_type, False, None, requested)


@pytest.mark.parametrize("communication", [True, False])
def test_matching_and_unspecified_requests_reuse_the_framework(monkeypatch, communication):
    from dlio_benchmark.common.enumerations import FrameworkType, Model
    from dlio_benchmark.framework.framework_factory import FrameworkFactory

    existing = _existing_framework(monkeypatch, FrameworkType.PYTORCH, communication)
    get = FrameworkFactory.get_framework
    assert get(FrameworkType.PYTORCH, False, Model.BERT, communication) is existing
    # DataStorage asks with neither a model nor a mode.
    assert get(FrameworkType.PYTORCH, False) is existing
    assert get(FrameworkType.PYTORCH, False, Model.BERT) is existing


def test_one_rank_framework_still_serves_its_requested_mode(monkeypatch):
    """One rank turns communication off, but a repeat of the original request is not a conflict."""
    from dlio_benchmark.common.enumerations import FrameworkType, Model
    from dlio_benchmark.framework.framework_factory import FrameworkFactory

    existing = _existing_framework(monkeypatch, FrameworkType.PYTORCH, requested=True, effective=False)
    assert FrameworkFactory.get_framework(FrameworkType.PYTORCH, False, Model.BERT, True) is existing


# --- Second review: singleton lifecycle, rendezvous defaults, backend names,
# --- cleanup that itself fails, and runs that build no native model.


def _unset_env(monkeypatch, name):
    # setenv first so monkeypatch restores the variable's absence afterwards,
    # even though the code under test sets it.
    monkeypatch.setenv(name, "unset-by-test")
    monkeypatch.delenv(name)


def _fake_process_group(monkeypatch, destroy_error=None):
    """Let a process group be created and destroyed in-process."""
    import torch.distributed as distributed
    from types import SimpleNamespace
    from unittest.mock import Mock

    state = SimpleNamespace(initialized=False, init_kwargs=None)

    def init_group(**kwargs):
        state.initialized = True
        state.init_kwargs = kwargs

    def destroy_group():
        if destroy_error is not None:
            raise destroy_error
        state.initialized = False

    state.destroy = Mock(side_effect=destroy_group)
    monkeypatch.setattr(distributed, "is_initialized", lambda: state.initialized)
    monkeypatch.setattr(distributed, "init_process_group", init_group)
    monkeypatch.setattr(distributed, "destroy_process_group", state.destroy)
    return state


def _two_rank_mpi(monkeypatch, rank=0, rank0_values=None):
    """A two-rank MPI world; on a non-zero rank, bcast yields ``rank0_values``."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark.utils.utility import DLIOMPI

    comm = Mock()
    if rank == 0:
        comm.bcast.side_effect = _rank0_bcast
    else:
        comm.bcast.side_effect = lambda value, root=0: rank0_values
    mpi = SimpleNamespace(
        size=lambda: 2, rank=lambda: rank, local_rank=lambda: rank, comm=lambda: comm
    )
    monkeypatch.setattr(DLIOMPI, "get_instance", staticmethod(lambda: mpi))
    return comm


def _native_torch_framework_class(monkeypatch):
    """TorchFramework with a one-weight native model, CPU only and no tracing."""
    import torch

    from dlio_benchmark.utils.config import ConfigArguments

    _initialize_mpi()
    ConfigArguments.get_instance()
    from dlio_benchmark.framework.torch_framework import TorchFramework
    from dlio_benchmark.model.model_factory import ModelFactory

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        ModelFactory, "create_model", lambda framework, model_type: torch.nn.Linear(1, 1)
    )
    monkeypatch.setattr(TorchFramework, "_configure_tracing", staticmethod(lambda model: model))
    return TorchFramework


@pytest.mark.parametrize("second_communication", [True, False], ids=["same-mode", "changed-mode"])
def test_finalize_releases_the_singleton(monkeypatch, second_communication):
    """After finalize, the next benchmark in the process gets a new framework,
    not a DDP model bound to the destroyed process group."""
    import torch

    from dlio_benchmark.common.enumerations import Model

    TorchFramework = _native_torch_framework_class(monkeypatch)
    monkeypatch.setattr(TorchFramework, "_TorchFramework__instance", None)
    _two_rank_mpi(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23457")
    group = _fake_process_group(monkeypatch)
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", lambda module: module)

    first = TorchFramework.get_instance(False, Model.BERT, True)
    assert first.gradient_sync is True
    assert group.initialized
    first.finalize()
    group.destroy.assert_called_once()
    assert TorchFramework._TorchFramework__instance is None

    # Neither a repeat of the request nor a different mode reuses or rejects
    # the finalized framework.
    second = TorchFramework.get_instance(False, Model.BERT, second_communication)
    assert second is not first
    assert second.gradient_sync is second_communication
    assert group.initialized is second_communication
    second.finalize()
    assert TorchFramework._TorchFramework__instance is None
    assert not group.initialized


def test_finalize_of_another_framework_keeps_the_singleton(monkeypatch):
    from dlio_benchmark.framework.torch_framework import TorchFramework

    framework = _torch_stub()
    existing = object.__new__(TorchFramework)
    monkeypatch.setattr(TorchFramework, "_TorchFramework__instance", existing)
    framework.finalize()
    assert TorchFramework._TorchFramework__instance is existing


@pytest.mark.parametrize("unset", ["missing", "empty", "blank"])
def test_rendezvous_falls_back_to_rank0_hostname_and_default_port(monkeypatch, unset):
    import socket

    import torch

    framework = _torch_stub()
    comm = _two_rank_mpi(monkeypatch)
    for name in ("MASTER_ADDR", "MASTER_PORT"):
        if unset == "missing":
            _unset_env(monkeypatch, name)
        else:
            monkeypatch.setenv(name, "" if unset == "empty" else "  ")
    monkeypatch.setattr(socket, "gethostname", lambda: "rank0-host")
    group = _fake_process_group(monkeypatch)
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", lambda module: module)

    framework._configure_distributed(torch.nn.Linear(1, 1), True)

    comm.bcast.assert_called_once_with(("rank0-host", "2345"), root=0)
    assert os.environ["MASTER_ADDR"] == "rank0-host"
    assert os.environ["MASTER_PORT"] == "2345"
    assert group.init_kwargs == {"backend": "gloo", "rank": 0, "world_size": 2}
    framework.finalize()


def test_rank0_rendezvous_values_override_other_ranks(monkeypatch):
    """A rank whose own MASTER_ADDR differs (or is unset) still meets rank 0."""
    import torch

    framework = _torch_stub()
    comm = _two_rank_mpi(monkeypatch, rank=1, rank0_values=("10.0.0.1", "29500"))
    monkeypatch.setenv("MASTER_ADDR", "rank1-only-address")
    _unset_env(monkeypatch, "MASTER_PORT")
    group = _fake_process_group(monkeypatch)
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", lambda module: module)

    framework._configure_distributed(torch.nn.Linear(1, 1), True)

    # Non-zero ranks contribute nothing to the broadcast.
    comm.bcast.assert_called_once_with(None, root=0)
    assert os.environ["MASTER_ADDR"] == "10.0.0.1"
    assert os.environ["MASTER_PORT"] == "29500"
    assert group.init_kwargs["rank"] == 1
    framework.finalize()


@pytest.mark.parametrize("configured", ["NCCL", " nccl ", "Nccl"])
def test_backend_variable_ignores_case_and_spaces(monkeypatch, configured):
    """get_backend() reports lowercase names, while PyTorch accepts NCCL."""
    import torch
    import torch.distributed as distributed
    from unittest.mock import Mock

    framework = _torch_stub()
    framework.device = torch.device("cuda", 0)
    _two_rank_mpi(monkeypatch)
    monkeypatch.setenv("TORCH_DISTRIBUTED_BACKEND", configured)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_backend", lambda: "nccl")
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    destroy = Mock()
    monkeypatch.setattr(distributed, "destroy_process_group", destroy)
    monkeypatch.setattr(
        torch.nn.parallel, "DistributedDataParallel", lambda module, **kwargs: module
    )
    module = torch.nn.Linear(1, 1)
    assert framework._configure_distributed(module, True) is module
    framework.finalize()
    destroy.assert_not_called()


@pytest.mark.parametrize("variable", [None, "", "  "], ids=["unset", "empty", "blank"])
@pytest.mark.parametrize("device, expected", [("cpu", "gloo"), ("cuda", "nccl")])
def test_backend_defaults_follow_the_device(monkeypatch, variable, device, expected):
    import torch

    framework = _torch_stub()
    framework.device = torch.device("cuda", 0) if device == "cuda" else torch.device("cpu")
    _two_rank_mpi(monkeypatch)
    if variable is not None:
        monkeypatch.setenv("TORCH_DISTRIBUTED_BACKEND", variable)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23458")
    group = _fake_process_group(monkeypatch)
    wrapped = []
    monkeypatch.setattr(
        torch.nn.parallel, "DistributedDataParallel",
        lambda module, **kwargs: wrapped.append(kwargs) or module,
    )

    framework._configure_distributed(torch.nn.Linear(1, 1), True)

    assert group.init_kwargs["backend"] == expected
    if device == "cuda":
        assert wrapped == [{"device_ids": [0], "output_device": 0}]
    else:
        assert wrapped == [{}]
    framework.finalize()


def test_failed_cleanup_after_a_ddp_wrap_error_keeps_the_original_error(monkeypatch):
    import torch

    framework = _torch_stub()
    _two_rank_mpi(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23459")
    group = _fake_process_group(monkeypatch, destroy_error=RuntimeError("destroy failed"))

    def bad_wrapper(module):
        raise RuntimeError("DDP wrap failed")

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", bad_wrapper)
    with pytest.raises(RuntimeError, match="DDP wrap failed"):
        framework._configure_distributed(torch.nn.Linear(1, 1), True)
    group.destroy.assert_called_once()
    assert not framework._distributed_initialized_here
    framework.args.logger.warning.assert_called_once()
    assert "destroy failed" in framework.args.logger.warning.call_args.args[0]


def test_failed_cleanup_after_an_init_error_keeps_the_original_error(monkeypatch):
    import torch
    import torch.distributed as distributed

    framework = _torch_stub()
    _two_rank_mpi(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23460")
    group = _fake_process_group(monkeypatch, destroy_error=RuntimeError("destroy failed"))

    def failing_init(**kwargs):
        # A partly created group is left behind, as a failed rendezvous can.
        group.initialized = True
        raise RuntimeError("rendezvous failed")

    monkeypatch.setattr(distributed, "init_process_group", failing_init)
    with pytest.raises(RuntimeError, match="rendezvous failed"):
        framework._configure_distributed(torch.nn.Linear(1, 1), True)
    group.destroy.assert_called_once()
    assert not framework._distributed_initialized_here
    framework.args.logger.warning.assert_called_once()


def test_failed_cleanup_after_a_training_setup_error_keeps_the_original_error(monkeypatch):
    import torch

    from dlio_benchmark.common.enumerations import Model

    TorchFramework = _native_torch_framework_class(monkeypatch)
    monkeypatch.setattr(TorchFramework, "_TorchFramework__instance", None)
    _two_rank_mpi(monkeypatch)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "23461")
    group = _fake_process_group(monkeypatch, destroy_error=RuntimeError("destroy failed"))
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", lambda module: module)

    def fail_training(self, model_type):
        raise RuntimeError("optimizer setup failed")

    monkeypatch.setattr(TorchFramework, "_configure_training", fail_training)
    with pytest.raises(RuntimeError, match="optimizer setup failed"):
        TorchFramework(False, Model.BERT, communication=True)
    group.destroy.assert_called_once()


def _framework_requests(monkeypatch, tmp_path, world_size, **fields):
    """Build a DLIOBenchmark for native BERT with communication and record get_framework calls."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from dlio_benchmark import main as main_module
    from dlio_benchmark.common.enumerations import DataLoaderType, FrameworkType, Model
    from dlio_benchmark.utils.config import ConfigArguments

    requests = []

    def configure(config_args, cfg):
        config_args.framework = FrameworkType.PYTORCH
        config_args.data_loader = DataLoaderType.PYTORCH
        config_args.do_train = True
        config_args.do_checkpoint = False
        config_args.compute = True
        config_args.model = Model.BERT
        config_args.communication = True
        config_args.output_folder = str(tmp_path / "out")
        config_args.logfile_path = str(tmp_path / "out" / "dlio.log")
        for name, value in fields.items():
            setattr(config_args, name, value)

    fake_mpi = SimpleNamespace(
        comm=Mock(), rank=lambda: 0, size=lambda: world_size, nnodes=lambda: 1
    )
    monkeypatch.setattr(main_module, "LoadConfig", configure)
    monkeypatch.setattr(main_module, "dftracer_initialize", False)
    monkeypatch.setattr(main_module.DLIOMPI, "get_instance", lambda: fake_mpi)
    monkeypatch.setattr(
        main_module.FrameworkFactory, "get_framework",
        staticmethod(lambda fw, prof, model=None, communication=None:
                     requests.append((fw, model, communication)) or Mock()),
    )
    monkeypatch.setattr(main_module.StorageFactory, "get_storage", lambda *a, **kw: Mock())
    monkeypatch.setattr(main_module, "StatsCounter", Mock)
    ConfigArguments.reset()
    try:
        benchmark = main_module.DLIOBenchmark({})
    finally:
        ConfigArguments.reset()
    return benchmark, requests


def test_one_rank_benchmark_turns_communication_off_before_building_the_framework(
    monkeypatch, tmp_path
):
    """LoadConfig keeps the YAML value; DLIOBenchmark normalizes it against MPI."""
    from dlio_benchmark.common.enumerations import FrameworkType, Model

    benchmark, requests = _framework_requests(monkeypatch, tmp_path, world_size=1)
    assert requests == [(FrameworkType.PYTORCH, Model.BERT, False)]
    assert benchmark.args.communication is False


def test_data_generation_requests_no_communication(monkeypatch, tmp_path):
    """A generate-only run of a native-compute YAML builds no model, so it asks
    for no communication and logs no warning about it."""
    from dlio_benchmark.common.enumerations import FrameworkType, Model

    _, requests = _framework_requests(
        monkeypatch, tmp_path, world_size=2, generate_only=True, generate_data=False
    )
    assert requests == [(FrameworkType.PYTORCH, Model.DEFAULT, False)]
