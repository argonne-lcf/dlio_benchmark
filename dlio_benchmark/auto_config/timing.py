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
from __future__ import annotations

import logging
import math
import numbers
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

_SUBPROCESS_TIMEOUT_SECONDS = 60
_MAX_OUTPUT_BYTES = 1_000_000
_DIAGNOSTIC_CHARS = 2000
_REQUIRED_PARAMETERS = {
    "uniform": ("min", "max"),
    "normal": ("mean", "stdev"),
    "gamma": ("shape", "scale"),
    "exponential": ("scale",),
    "poisson": ("lam",),
    "lognormal": ("mean", "sigma"),
    "weibull": ("shape", "scale"),
}
_NON_NEGATIVE_PARAMETERS = {"stdev", "shape", "scale", "lam", "sigma"}
# PyYAML implements YAML 1.1 and leaves exponent-only scalars such as "1e-06"
# as strings, although dftracer-utils emits them for small floating-point values.
_SCIENTIFIC_NUMBER = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+$"
)


class TimingBackendError(RuntimeError):
    """A requested native timing fit could not be completed."""


@dataclass
class TimingOverrides:
    computation_time: Optional[Dict[str, Any]] = None
    preprocess_time: Optional[Dict[str, Any]] = None


def _diagnostic_excerpt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value).strip()[-_DIAGNOSTIC_CHARS:]


def _finite_number(
    mapping: Dict[str, Any],
    parameter: str,
    field_name: str,
    *,
    non_negative: bool = False,
) -> float:
    full_name = f"{field_name}.{parameter}"
    value = mapping.get(parameter)
    scientific_string = (
        isinstance(value, str) and _SCIENTIFIC_NUMBER.fullmatch(value) is not None
    )
    if isinstance(value, bool) or not isinstance(value, numbers.Real) and not scientific_string:
        raise TimingBackendError(f"{full_name} must be a finite numeric value")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise TimingBackendError(f"{full_name} must be a finite numeric value") from exc
    if not math.isfinite(numeric):
        raise TimingBackendError(f"{full_name} must be a finite numeric value")
    if non_negative and numeric < 0.0:
        raise TimingBackendError(f"{full_name} must be non-negative")
    return numeric


def _validate_normal_component(
    component: Dict[str, Any], field_name: str
) -> float:
    if "weight" not in component:
        raise TimingBackendError(f"{field_name}.weight is required")
    weight = _finite_number(component, "weight", field_name, non_negative=True)
    component["weight"] = weight
    params = component.get("params")
    if not isinstance(params, dict):
        raise TimingBackendError(f"{field_name}.params must be a mapping")
    if params.get("type", "normal") != "normal":
        raise TimingBackendError(
            f"{field_name}.params.type must be 'normal' in a Gaussian mixture"
        )
    for parameter in ("mean", "stdev"):
        if parameter not in params:
            raise TimingBackendError(f"{field_name}.params.{parameter} is required")
        params[parameter] = _finite_number(
            params,
            parameter,
            f"{field_name}.params",
            non_negative=parameter == "stdev",
        )
    return weight


def _validate_timing_mapping(mapping: Dict[str, Any], field_name: str) -> None:
    distribution = mapping.get("type")
    if distribution == "mixture":
        components = mapping.get("components")
        if not isinstance(components, list) or not components:
            raise TimingBackendError(
                f"{field_name}.components must be a non-empty list"
            )
        if "n_components" in mapping:
            count = mapping["n_components"]
            if isinstance(count, bool) or not isinstance(count, numbers.Integral):
                raise TimingBackendError(f"{field_name}.n_components must be an integer")
            if count != len(components):
                raise TimingBackendError(
                    f"{field_name}.n_components must match the components list length"
                )
        weights = []
        for index, component in enumerate(components):
            component_field = f"{field_name}.components[{index}]"
            if not isinstance(component, dict):
                raise TimingBackendError(f"{component_field} must be a mapping")
            weights.append(_validate_normal_component(component, component_field))
        try:
            total_weight = math.fsum(weights)
        except OverflowError as exc:
            raise TimingBackendError(
                f"{field_name}.components weights must have a finite positive sum"
            ) from exc
        if not math.isfinite(total_weight) or total_weight <= 0.0:
            raise TimingBackendError(
                f"{field_name}.components weights must have a finite positive sum"
            )
    else:
        if not isinstance(distribution, str) or distribution not in _REQUIRED_PARAMETERS:
            raise TimingBackendError(
                f"{field_name}.type has unsupported timing distribution {distribution!r}"
            )
        for parameter in _REQUIRED_PARAMETERS[distribution]:
            if parameter not in mapping:
                raise TimingBackendError(f"{field_name}.{parameter} is required")
            mapping[parameter] = _finite_number(
                mapping,
                parameter,
                field_name,
                non_negative=parameter in _NON_NEGATIVE_PARAMETERS,
            )

    if "max_bound" in mapping:
        mapping["max_bound"] = _finite_number(
            mapping, "max_bound", field_name, non_negative=True
        )


def _run_dftracer_utils(
    trace_dir: Path,
    executable: str,
    event_map: Optional[str],
) -> TimingOverrides:
    if event_map is not None and not Path(event_map).is_file():
        raise TimingBackendError(f"Timing event map is not a file: {event_map}")

    resolved = shutil.which(executable)
    if resolved is None:
        raise TimingBackendError(
            f"Cannot find {executable!r}. Install the optional dependency with "
            "python -m pip install 'dlio_benchmark[auto-config]' or provide "
            "--dftracer-utils-executable."
        )

    try:
        with tempfile.TemporaryDirectory(prefix="dlio-auto-config-") as temporary_dir:
            output = Path(temporary_dir) / "timing.yaml"
            command = [
                resolved,
                "--directory",
                str(trace_dir),
                "--output",
                str(output),
            ]
            if event_map is not None:
                command.extend(["--event-map", str(event_map)])

            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=_SUBPROCESS_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired as exc:
                details = _diagnostic_excerpt(exc.stderr or exc.stdout)
                suffix = f": {details}" if details else ""
                raise TimingBackendError(
                    f"dftracer_gen_dlio_config timed out after "
                    f"{_SUBPROCESS_TIMEOUT_SECONDS} seconds{suffix}"
                ) from exc
            except OSError as exc:
                raise TimingBackendError(
                    f"Could not execute {resolved}: {_diagnostic_excerpt(exc)}"
                ) from exc

            if completed.returncode != 0:
                details = _diagnostic_excerpt(
                    completed.stderr or completed.stdout
                ) or "no diagnostic output"
                raise TimingBackendError(
                    f"dftracer_gen_dlio_config exited with {completed.returncode}: {details}"
                )
            if not output.is_file():
                raise TimingBackendError("dftracer_gen_dlio_config did not write its YAML output")

            try:
                output_size = output.stat().st_size
            except OSError as exc:
                raise TimingBackendError(
                    f"Could not inspect native timing YAML: {_diagnostic_excerpt(exc)}"
                ) from exc
            if output_size > _MAX_OUTPUT_BYTES:
                raise TimingBackendError(
                    f"Native timing YAML is {output_size} bytes; the limit is "
                    f"{_MAX_OUTPUT_BYTES:,} bytes"
                )

            try:
                document = output.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise TimingBackendError(
                    f"Could not read native timing YAML: {_diagnostic_excerpt(exc)}"
                ) from exc
            try:
                payload = yaml.safe_load(document)
            except (yaml.YAMLError, ValueError, RecursionError) as exc:
                raise TimingBackendError(
                    f"Could not parse native timing YAML: {_diagnostic_excerpt(exc)}"
                ) from exc
    except OSError as exc:
        raise TimingBackendError(
            f"Could not use temporary directory: {_diagnostic_excerpt(exc)}"
        ) from exc

    if not isinstance(payload, dict):
        raise TimingBackendError("native timing output must be a YAML mapping")
    train = payload.get("train")
    if not isinstance(train, dict) or not isinstance(train.get("computation_time"), dict):
        raise TimingBackendError("native timing output lacks train.computation_time")

    reader = payload.get("reader", {})
    if not isinstance(reader, dict):
        raise TimingBackendError("native timing reader section must be a mapping")
    preprocess_time = reader.get("preprocess_time")
    if preprocess_time is not None and not isinstance(preprocess_time, dict):
        raise TimingBackendError("native reader.preprocess_time must be a mapping")

    computation_time = train["computation_time"]
    _validate_timing_mapping(computation_time, "train.computation_time")
    if preprocess_time is not None:
        _validate_timing_mapping(preprocess_time, "reader.preprocess_time")

    return TimingOverrides(
        computation_time=computation_time,
        preprocess_time=preprocess_time,
    )


def resolve_timing_overrides(
    trace_dir: Path,
    backend: str = "python",
    executable: str = "dftracer_gen_dlio_config",
    event_map: Optional[str] = None,
) -> TimingOverrides:
    """Return native timing mappings, or empty mappings for Python inference.

    Only auto mode catches native failures. Strict dftracer-utils mode reports
    them to the caller instead of silently changing the requested provenance.
    """
    if backend == "python":
        return TimingOverrides()
    if backend not in ("auto", "dftracer-utils"):
        raise ValueError(f"Unknown timing backend: {backend}")

    try:
        return _run_dftracer_utils(Path(trace_dir), executable, event_map)
    except TimingBackendError as exc:
        if backend == "dftracer-utils":
            raise
        logger.warning("Native timing fit unavailable; using Python timing inference: %s", exc)
        return TimingOverrides()
