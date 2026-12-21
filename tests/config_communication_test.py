from unittest.mock import Mock

from dlio_benchmark.utils.config import ConfigArguments, LoadConfig


def _config_arguments(world_size):
    args = object.__new__(ConfigArguments)
    args.comm_size = world_size
    args.communication = False
    args.logger = Mock()
    return args


def test_validate_communication_disables_communication_for_one_rank():
    args = _config_arguments(world_size=1)
    LoadConfig(args, {"train": {"communication": True}})

    args.validate_communication()

    assert args.communication is False
    args.logger.warning.assert_called_once()
    assert "MPI world size is 1" in args.logger.warning.call_args.args[0]


def test_validate_communication_preserves_communication_for_multiple_ranks():
    args = _config_arguments(world_size=2)
    LoadConfig(args, {"train": {"communication": True}})

    args.validate_communication()

    assert args.communication is True
    args.logger.warning.assert_not_called()


def test_validate_communication_keeps_disabled_communication_off():
    args = _config_arguments(world_size=2)
    LoadConfig(args, {"train": {"communication": False}})

    args.validate_communication()

    assert args.communication is False
    args.logger.warning.assert_not_called()


def test_load_config_on_one_rank_keeps_the_configured_value():
    """dlio_benchmark_query loads the config on one rank; it must report the YAML value."""
    from dlio_benchmark.utils.config import GetConfig

    args = _config_arguments(world_size=1)

    LoadConfig(args, {"train": {"communication": True}})

    assert args.communication is True
    assert GetConfig(args, "train.communication") == "True"
    args.logger.warning.assert_not_called()


def _native_args(**fields):
    """ConfigArguments for a native PyTorch run that validate() accepts, plus fields."""
    from dlio_benchmark.common.enumerations import DataLoaderType, FormatType, FrameworkType, Model

    args = object.__new__(ConfigArguments)
    args.logger = Mock()
    args.format = FormatType.NPZ
    args.framework = FrameworkType.PYTORCH
    args.data_loader = DataLoaderType.PYTORCH
    args.do_train = True
    args.do_checkpoint = False
    args.compute = True
    args.model = Model.BERT
    args.comm_size = 2
    args.communication = False
    args.num_files_train = 0
    args.num_files_eval = 0
    args.file_list_train = []
    args.file_list_eval = []
    for name, value in fields.items():
        setattr(args, name, value)
    return args


def test_native_pytorch_on_several_ranks_needs_communication():
    import pytest

    args = _native_args(communication=False)
    with pytest.raises(ValueError, match="needs workload.train.communication=true"):
        args.validate()

    args.communication = True
    args.validate()
    assert args.communication is True


def test_native_tensorflow_on_several_ranks_is_rejected_even_with_communication():
    import pytest
    from dlio_benchmark.common.enumerations import DataLoaderType, FrameworkType

    args = _native_args(
        framework=FrameworkType.TENSORFLOW,
        data_loader=DataLoaderType.TENSORFLOW,
        communication=True,
    )
    with pytest.raises(ValueError, match="only with PyTorch"):
        args.validate_native_compute()


def test_native_checkpointing_stays_rejected_with_communication():
    import pytest

    args = _native_args(communication=True, do_checkpoint=True)
    with pytest.raises(ValueError, match="Checkpointing native model instances"):
        args.validate_native_compute()


def test_one_rank_native_compute_needs_no_communication():
    args = _native_args(comm_size=1)
    args.validate()


def test_validate_turns_communication_off_on_one_rank():
    args = _native_args(comm_size=1, communication=True)
    args.validate()
    assert args.communication is False
    args.logger.warning.assert_called_once()


def test_get_config_reports_communication():
    from dlio_benchmark.utils.config import GetConfig

    args = _config_arguments(world_size=2)
    LoadConfig(args, {"train": {"communication": True}})
    # GetConfig returns every value as a string.
    assert GetConfig(args, "train.communication") == "True"
