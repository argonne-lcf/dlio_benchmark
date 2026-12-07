"""
   Copyright (c) 2025, UChicago Argonne, LLC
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
import json
import logging
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import setuptools
import yaml

from dlio_benchmark.auto_config import timing
from dlio_benchmark.auto_config.cli import main


FRAGMENT = """
train:
  computation_time:
    type: lognormal
    mean: -2.0
    sigma: 0.4
    max_bound: 0.1
reader:
  preprocess_time:
    type: weibull
    shape: 1.7
    scale: 0.01
    max_bound: 0.05
"""


def _resolve_executable(monkeypatch):
    monkeypatch.setattr(
        timing.shutil, "which", lambda executable: "/venv/bin/dftracer_gen_dlio_config"
    )


def _mock_success(monkeypatch, document=FRAGMENT):
    calls = []
    _resolve_executable(monkeypatch)

    def fake_run(command, **kwargs):
        output = timing.Path(command[command.index("--output") + 1])
        output.write_text(document)
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    return calls


def test_auto_config_extra_is_optional_and_pinned(monkeypatch):
    setup_path = Path(__file__).resolve().parents[1] / "setup.py"
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))

    runpy.run_path(str(setup_path), run_name="__main__")

    extras = captured["extras_require"]
    requirement = "dftracer-utils==0.0.14; python_version >= '3.8'"
    assert extras["auto-config"] == [requirement]
    assert requirement not in extras.get("test", [])
    assert requirement not in captured["install_requires"]


def test_python_mode_never_invokes_native_adapter(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise AssertionError("native adapter must not run in python mode")

    monkeypatch.setattr(timing, "_run_dftracer_utils", fail)
    for backend_args in ({}, {"backend": "python"}):
        result = timing.resolve_timing_overrides(tmp_path, **backend_args)
        assert result.computation_time is None
        assert result.preprocess_time is None


def test_native_command_uses_pinned_directory_interface(monkeypatch, tmp_path):
    calls = _mock_success(monkeypatch)
    event_map = tmp_path / "events.yaml"
    event_map.write_text("fetch_block: {cat: dataloader, name: fetch.block}\n")

    result = timing.resolve_timing_overrides(
        tmp_path,
        backend="dftracer-utils",
        event_map=str(event_map),
    )

    assert len(calls) == 1
    command, kwargs = calls[0]
    assert isinstance(command, list)
    assert command[:3] == [
        "/venv/bin/dftracer_gen_dlio_config", "--directory", str(tmp_path)
    ]
    assert command[command.index("--event-map") + 1] == str(event_map)
    assert "--output" in command
    assert kwargs == {
        "capture_output": True,
        "text": True,
        "check": False,
        "timeout": 60,
    }
    assert result.computation_time["type"] == "lognormal"
    assert result.computation_time["max_bound"] == 0.1
    assert result.preprocess_time["type"] == "weibull"


def test_auto_mode_falls_back_on_native_failure_with_warning(
    monkeypatch, tmp_path, caplog
):
    def fail(*args, **kwargs):
        raise timing.TimingBackendError("native fit failed")

    monkeypatch.setattr(timing, "_run_dftracer_utils", fail)
    with caplog.at_level(logging.WARNING, logger=timing.__name__):
        result = timing.resolve_timing_overrides(tmp_path, backend="auto")

    assert result.computation_time is None
    assert result.preprocess_time is None
    assert "using Python timing inference" in caplog.text
    assert "native fit failed" in caplog.text


def test_auto_mode_does_not_hide_unexpected_exceptions(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("programming error")

    monkeypatch.setattr(timing, "_run_dftracer_utils", fail)
    with pytest.raises(RuntimeError, match="programming error"):
        timing.resolve_timing_overrides(tmp_path, backend="auto")


def test_strict_mode_propagates_native_failure(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise timing.TimingBackendError("native fit failed")

    monkeypatch.setattr(timing, "_run_dftracer_utils", fail)
    with pytest.raises(timing.TimingBackendError, match="native fit failed"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


def test_unknown_backend_is_rejected_before_native_execution(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise AssertionError("unknown backend must not invoke native code")

    monkeypatch.setattr(timing, "_run_dftracer_utils", fail)
    with pytest.raises(ValueError, match="Unknown timing backend: other"):
        timing.resolve_timing_overrides(tmp_path, backend="other")


def test_missing_executable_has_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setattr(timing.shutil, "which", lambda executable: None)
    with pytest.raises(timing.TimingBackendError, match="auto-config"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


@pytest.mark.parametrize("backend", ["dftracer-utils", "auto"])
def test_temporary_directory_creation_failure_respects_backend_mode(
    monkeypatch, tmp_path, caplog, backend
):
    _resolve_executable(monkeypatch)

    def fail_creation(*args, **kwargs):
        raise OSError("no temporary space")

    monkeypatch.setattr(timing.tempfile, "TemporaryDirectory", fail_creation)
    if backend == "dftracer-utils":
        with pytest.raises(timing.TimingBackendError) as exc_info:
            timing.resolve_timing_overrides(tmp_path, backend=backend)
        assert "temporary directory" in str(exc_info.value)
        assert "no temporary space" in str(exc_info.value)
    else:
        with caplog.at_level(logging.WARNING, logger=timing.__name__):
            result = timing.resolve_timing_overrides(tmp_path, backend=backend)
        assert result.computation_time is None
        assert result.preprocess_time is None
        assert "using Python timing inference" in caplog.text
        assert "no temporary space" in caplog.text


@pytest.mark.parametrize("backend", ["dftracer-utils", "auto"])
def test_temporary_directory_boundary_propagates_programming_errors(
    monkeypatch, tmp_path, backend
):
    _resolve_executable(monkeypatch)

    def fail_run(*args, **kwargs):
        raise RuntimeError("programming error inside temporary directory")

    monkeypatch.setattr(timing.subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match="programming error inside temporary directory"):
        timing.resolve_timing_overrides(tmp_path, backend=backend)


def test_temporary_directory_boundary_preserves_backend_error(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)
    original_error = timing.TimingBackendError("existing backend error")

    def fail_run(*args, **kwargs):
        raise original_error

    monkeypatch.setattr(timing.subprocess, "run", fail_run)
    with pytest.raises(timing.TimingBackendError) as exc_info:
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")
    assert exc_info.value is original_error


def test_selected_executable_is_resolved_with_which(monkeypatch, tmp_path):
    selected = str(tmp_path / "custom-dftracer")
    resolved = str(tmp_path / "resolved-dftracer")
    selections = []
    monkeypatch.setattr(
        timing.shutil,
        "which",
        lambda executable: selections.append(executable) or resolved,
    )
    monkeypatch.setattr(
        timing.subprocess,
        "run",
        lambda command, **kwargs: (_ for _ in ()).throw(OSError("stop after resolve")),
    )

    with pytest.raises(timing.TimingBackendError, match="stop after resolve"):
        timing.resolve_timing_overrides(
            tmp_path, backend="dftracer-utils", executable=selected
        )
    assert selections == [selected]


def test_missing_event_map_is_rejected_before_invocation(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)

    def fail(*args, **kwargs):
        raise AssertionError("native executable must not run with a missing event map")

    monkeypatch.setattr(timing.subprocess, "run", fail)
    event_map = tmp_path / "missing-events.yaml"
    with pytest.raises(timing.TimingBackendError) as exc_info:
        timing.resolve_timing_overrides(
            tmp_path, backend="dftracer-utils", event_map=str(event_map)
        )
    assert str(event_map) in str(exc_info.value)


def test_timeout_has_actionable_error_and_uses_sixty_seconds(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)

    def fake_run(command, **kwargs):
        assert kwargs["timeout"] == 60
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], stderr="native details")

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    with pytest.raises(timing.TimingBackendError) as exc_info:
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")
    assert "60" in str(exc_info.value)
    assert "timed out" in str(exc_info.value)


def test_os_error_becomes_actionable_backend_error(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)
    monkeypatch.setattr(
        timing.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError("permission denied")
        )
    )
    with pytest.raises(timing.TimingBackendError, match="permission denied"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


def test_nonzero_exit_is_actionable_and_bounds_diagnostics(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)
    stderr = "discard-this-prefix" + "x" * 2500

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 17, stdout="", stderr=stderr)

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    with pytest.raises(timing.TimingBackendError) as exc_info:
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")

    message = str(exc_info.value)
    assert "exited with 17" in message
    assert "discard-this-prefix" not in message
    assert message.endswith("x" * 2000)


def test_missing_output_is_actionable(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    with pytest.raises(timing.TimingBackendError, match="did not write"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


def test_output_read_error_is_actionable(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)

    def fake_run(command, **kwargs):
        output = timing.Path(command[command.index("--output") + 1])
        output.write_text(FRAGMENT)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def fail_read(*args, **kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    monkeypatch.setattr(timing.Path, "read_text", fail_read)
    with pytest.raises(timing.TimingBackendError, match="permission denied"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


def test_malformed_yaml_is_actionable(monkeypatch, tmp_path):
    _mock_success(monkeypatch, "train: [\n")
    with pytest.raises(timing.TimingBackendError, match="native timing YAML"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


@pytest.mark.parametrize("backend", ["dftracer-utils", "auto"])
@pytest.mark.parametrize(
    ("document", "parser_error"),
    [
        pytest.param("train: 2026-99-99\n", ValueError, id="invalid-timestamp"),
        pytest.param("[" * 2000 + "]" * 2000, RecursionError, id="deep-nesting"),
    ],
)
def test_yaml_parser_boundary_errors_respect_backend_mode(
    monkeypatch, tmp_path, caplog, document, parser_error, backend
):
    _mock_success(monkeypatch, document)
    original_safe_load = timing.yaml.safe_load
    observed_errors = []

    def checked_safe_load(content):
        try:
            return original_safe_load(content)
        except (ValueError, RecursionError) as exc:
            observed_errors.append(exc)
            raise

    monkeypatch.setattr(timing.yaml, "safe_load", checked_safe_load)
    if backend == "dftracer-utils":
        with pytest.raises(timing.TimingBackendError) as exc_info:
            timing.resolve_timing_overrides(tmp_path, backend=backend)
        assert "Could not parse native timing YAML" in str(exc_info.value)
    else:
        with caplog.at_level(logging.WARNING, logger=timing.__name__):
            result = timing.resolve_timing_overrides(tmp_path, backend=backend)
        assert result.computation_time is None
        assert result.preprocess_time is None
        assert "using Python timing inference" in caplog.text
        assert "Could not parse native timing YAML" in caplog.text

    assert len(observed_errors) == 1
    assert isinstance(observed_errors[0], parser_error)


def test_oversized_output_is_rejected_before_yaml_parsing(monkeypatch, tmp_path):
    _resolve_executable(monkeypatch)

    def fake_run(command, **kwargs):
        output = timing.Path(command[command.index("--output") + 1])
        output.write_bytes(b"x" * 1_000_001)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def fail_yaml(*args, **kwargs):
        raise AssertionError("oversized output must not reach the YAML parser")

    monkeypatch.setattr(timing.subprocess, "run", fake_run)
    monkeypatch.setattr(timing.yaml, "safe_load", fail_yaml)
    with pytest.raises(timing.TimingBackendError, match="1,000,000"):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("- not-a-mapping\n", "must be a YAML mapping"),
        ("reader: {}\n", "lacks train.computation_time"),
        ("train:\n  computation_time: []\n", "lacks train.computation_time"),
        (
            "train:\n  computation_time: {type: exponential, scale: 1}\nreader: []\n",
            "reader section must be a mapping",
        ),
        (
            "train:\n  computation_time: {type: exponential, scale: 1}\n"
            "reader:\n  preprocess_time: 1\n",
            "reader.preprocess_time must be a mapping",
        ),
    ],
)
def test_native_yaml_structure_is_validated(monkeypatch, tmp_path, document, message):
    _mock_success(monkeypatch, document)
    with pytest.raises(timing.TimingBackendError, match=message):
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")


@pytest.mark.parametrize(
    ("mapping", "invalid_field"),
    [
        ({"type": "unsupported"}, "train.computation_time.type"),
        ({"type": "lognormal", "mean": -2.0}, "train.computation_time.sigma"),
        ({"type": "uniform", "min": "0", "max": 1}, "train.computation_time.min"),
        ({"type": "normal", "mean": 0, "stdev": -1}, "train.computation_time.stdev"),
        ({"type": "gamma", "shape": float("nan"), "scale": 1}, "train.computation_time.shape"),
        ({"type": "exponential", "scale": float("inf")}, "train.computation_time.scale"),
        ({"type": "poisson", "lam": -1}, "train.computation_time.lam"),
        ({"type": "weibull", "shape": 1, "scale": -1}, "train.computation_time.scale"),
        (
            {
                "type": "mixture",
                "n_components": 2,
                "components": [
                    {"weight": 1, "params": {"mean": 0, "stdev": 1}},
                ],
            },
            "train.computation_time.n_components",
        ),
        (
            {"type": "lognormal", "mean": -2, "sigma": 0.4, "max_bound": float("nan")},
            "train.computation_time.max_bound",
        ),
        ({"type": "mixture", "components": []}, "train.computation_time.components"),
        (
            {
                "type": "mixture",
                "components": [
                    {"weight": 0, "params": {"mean": 0, "stdev": 1}},
                    {"weight": 0, "params": {"mean": 1, "stdev": 1}},
                ],
            },
            "train.computation_time.components",
        ),
        (
            {
                "type": "mixture",
                "components": [
                    {"weight": -1, "params": {"mean": 0, "stdev": 1}},
                ],
            },
            "train.computation_time.components[0].weight",
        ),
        (
            {
                "type": "mixture",
                "components": [
                    {"weight": 1, "params": {"type": "lognormal", "mean": 0, "stdev": 1}},
                ],
            },
            "train.computation_time.components[0].params.type",
        ),
        (
            {
                "type": "mixture",
                "components": [{"weight": 1, "params": {"mean": 0}}],
            },
            "train.computation_time.components[0].params.stdev",
        ),
    ],
)
def test_malformed_timing_mapping_fails_during_analysis(
    monkeypatch, tmp_path, mapping, invalid_field
):
    document = yaml.safe_dump({"train": {"computation_time": mapping}})
    _mock_success(monkeypatch, document)
    with pytest.raises(timing.TimingBackendError) as exc_info:
        timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")
    assert invalid_field in str(exc_info.value)


def test_native_scientific_notation_is_normalized(monkeypatch, tmp_path):
    document = """\
train:
  computation_time:
    type: mixture
    n_components: 2
    components:
      - weight: 5.5e-1
        params:
          type: normal
          mean: 1.7816280154359182e-1
          stdev: 1e-06
      - weight: 4.5e-1
        params:
          type: normal
          mean: 1.8209468638049975e-1
          stdev: 1.854746239099595e-3
    max_bound: 1.837632685905835e-1
"""
    _mock_success(monkeypatch, document)

    result = timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")

    computation = result.computation_time
    assert computation["components"][0]["weight"] == 0.55
    assert computation["components"][0]["params"]["stdev"] == 1e-6
    assert computation["components"][1]["params"]["mean"] == 0.18209468638049975
    assert computation["max_bound"] == 0.1837632685905835


@pytest.mark.parametrize(
    "mapping",
    [
        {"type": "uniform", "min": -1.0, "max": 2.0},
        {"type": "normal", "mean": 0.1, "stdev": 0.0},
        {"type": "gamma", "shape": 2.0, "scale": 0.01},
        {"type": "exponential", "scale": 0.0},
        {"type": "poisson", "lam": 0},
        {"type": "lognormal", "mean": -2.0, "sigma": 0.4},
        {"type": "weibull", "shape": 1.7, "scale": 0.01},
        {
            "type": "mixture",
            "n_components": 2,
            "components": [
                {"weight": 0.25, "params": {"type": "normal", "mean": 0.001, "stdev": 0.0001}},
                {"weight": 4.0, "params": {"type": "normal", "mean": 0.004, "stdev": 0.0002}},
            ],
            "max_bound": 0.006,
        },
        {
            "type": "mixture",
            "components": [
                {"weight": 1, "params": {"mean": 0.001, "stdev": 0.0001}},
            ],
        },
    ],
)
def test_valid_native_mappings_are_preserved_unchanged(monkeypatch, tmp_path, mapping):
    document = yaml.safe_dump({"train": {"computation_time": mapping}}, sort_keys=False)
    _mock_success(monkeypatch, document)
    result = timing.resolve_timing_overrides(tmp_path, backend="dftracer-utils")
    assert result.computation_time == mapping
    assert result.preprocess_time is None


def test_real_subprocess_supports_explicit_executable_path(tmp_path):
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    executable = tmp_path / "fake_dftracer_gen_dlio_config"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import argparse\n"
        "from pathlib import Path\n"
        f"FRAGMENT = {FRAGMENT!r}\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--directory', required=True)\n"
        "parser.add_argument('--output', required=True)\n"
        "parser.add_argument('--event-map')\n"
        "args = parser.parse_args()\n"
        "assert Path(args.directory).is_dir()\n"
        "Path(args.output).write_text(FRAGMENT)\n"
    )
    executable.chmod(0o755)

    result = timing.resolve_timing_overrides(
        trace_dir,
        backend="dftracer-utils",
        executable=str(executable),
    )

    assert result.computation_time == {
        "type": "lognormal", "mean": -2.0, "sigma": 0.4, "max_bound": 0.1
    }
    assert result.preprocess_time == {
        "type": "weibull", "shape": 1.7, "scale": 0.01, "max_bound": 0.05
    }


def test_analyze_merges_native_timing_into_complete_config(monkeypatch, tmp_path):
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    (trace_dir / "trace.pfw").write_text(json.dumps({
        "name": "open", "cat": "POSIX", "ph": "X", "ts": 1, "dur": 1,
        "pid": 1, "tid": 1, "args": {"filename": str(tmp_path / "sample.npy")},
    }) + "\n")
    output = tmp_path / "config.yaml"
    calls = []

    def fake_resolve(trace_dir, backend, executable, event_map):
        calls.append((trace_dir, backend, executable, event_map))
        return timing.TimingOverrides(
            computation_time={"type": "lognormal", "mean": -2.0, "sigma": 0.4},
            preprocess_time={"type": "weibull", "shape": 1.7, "scale": 0.01},
        )

    monkeypatch.setattr(timing, "resolve_timing_overrides", fake_resolve)
    monkeypatch.setattr(sys, "argv", [
        "python -m dlio_benchmark.auto_config",
        "analyze",
        "--trace-dir", str(trace_dir),
        "--output", str(output),
        "--timing-backend", "dftracer-utils",
    ])

    assert main() == 0
    config = yaml.safe_load(output.read_text())
    assert config["dataset"]["format"] == "npy"
    assert config["train"]["computation_time"]["type"] == "lognormal"
    assert config["reader"]["preprocess_time"]["type"] == "weibull"
    assert calls[0][1:] == ("dftracer-utils", "dftracer_gen_dlio_config", None)
