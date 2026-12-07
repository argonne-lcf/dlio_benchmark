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

import ast
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from .confidence import Confidence, ParameterEstimate
from .extractor import DLIOSchema, SchemaExtractor, _confidence_from_count
from .parser import TraceEvent

_DEFAULT_MAX_NODES = 250_000
_DEFAULT_MAX_FILE_BYTES = 1024 * 1024 * 1024
_JSON_CHUNK_CHARS = 1024 * 1024


class ChakraConfigError(Exception):
    """A Chakra trace cannot provide a safe, complete DLIO configuration."""


def _checked_path(path, max_file_bytes: int) -> Path:
    trace_path = Path(path)
    if not trace_path.is_file():
        raise ChakraConfigError(f"Chakra trace not found or not readable: {trace_path}")
    if max_file_bytes < 1:
        raise ChakraConfigError("max_file_bytes must be positive")
    size = trace_path.stat().st_size
    if size > max_file_bytes:
        raise ChakraConfigError(
            f"Chakra trace {trace_path} exceeds byte limit "
            f"({size} > {max_file_bytes}); raise max_file_bytes explicitly"
        )
    return trace_path


def _load_et_nodes(path: Path, max_nodes: int) -> list[dict]:
    try:
        from google.protobuf.json_format import MessageToDict
        from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
        from chakra.src.third_party.utils.protolib import decodeMessage
    except ImportError as exc:
        raise ChakraConfigError(
            "Reading binary Chakra .et requires Chakra's Python bindings; "
            "install Chakra or run chakra_jsonizer and pass the .json output"
        ) from exc

    nodes = []
    try:
        with path.open("rb") as trace:
            metadata = GlobalMetadata()
            if not decodeMessage(trace, metadata):
                raise ChakraConfigError(f"Chakra metadata missing in {path}")
            while True:
                node = Node()
                if not decodeMessage(trace, node):
                    break
                if len(nodes) >= max_nodes:
                    raise ChakraConfigError(
                        f"Chakra trace {path} exceeds node limit ({max_nodes}); "
                        "raise max_nodes explicitly"
                    )
                nodes.append(MessageToDict(node))
    except ChakraConfigError:
        raise
    except (OSError, ValueError) as exc:
        raise ChakraConfigError(f"Could not decode Chakra trace {path}: {exc}") from exc
    return nodes


def _json_objects(path: Path) -> Iterator[tuple[object, int]]:
    decoder = json.JSONDecoder()
    buffer = ""
    buffer_pos = 0
    with path.open("r", encoding="utf-8") as trace:
        while True:
            chunk = trace.read(_JSON_CHUNK_CHARS)
            eof = not chunk
            buffer += chunk
            while True:
                stripped = buffer.lstrip()
                buffer_pos += len(buffer) - len(stripped)
                buffer = stripped
                if not buffer:
                    break
                try:
                    obj, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ChakraConfigError(
                            f"Malformed Chakra JSON in {path} at position "
                            f"{buffer_pos + exc.pos}: {exc.msg}"
                        ) from exc
                    break
                yield obj, buffer_pos
                buffer = buffer[end:]
                buffer_pos += end
            if eof:
                break


def _load_json_nodes(path: Path, max_nodes: int) -> list[dict]:
    nodes = []
    first_object = True
    for obj, position in _json_objects(path):
        if not isinstance(obj, dict):
            raise ChakraConfigError(
                f"Expected a Chakra JSON object in {path} at position {position}"
            )
        wrapped_nodes = obj.get("nodes")
        if first_object and wrapped_nodes is None and not {"id", "type"} <= set(obj):
            first_object = False
            continue  # GlobalMetadata emitted by chakra_jsonizer.
        first_object = False
        candidates = wrapped_nodes if wrapped_nodes is not None else [obj]
        if not isinstance(candidates, list):
            raise ChakraConfigError(f"Chakra 'nodes' is not a list in {path}")
        for node in candidates:
            if not isinstance(node, dict) or not {"id", "type"} <= set(node):
                raise ChakraConfigError(
                    f"Chakra node with id and type required in {path} "
                    f"at position {position}"
                )
            if len(nodes) >= max_nodes:
                raise ChakraConfigError(
                    f"Chakra trace {path} exceeds node limit ({max_nodes}); "
                    "raise max_nodes explicitly"
                )
            nodes.append(node)
    return nodes


def load_chakra_nodes(
    path,
    *,
    max_nodes: int = _DEFAULT_MAX_NODES,
    max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
) -> list[dict]:
    """Load one bounded Chakra .et or chakra_jsonizer JSON trace."""
    if max_nodes < 1:
        raise ChakraConfigError("max_nodes must be positive")
    trace_path = _checked_path(path, max_file_bytes)
    if trace_path.suffix.lower() == ".json":
        return _load_json_nodes(trace_path, max_nodes)
    return _load_et_nodes(trace_path, max_nodes)


def _attribute_value(node: dict, name: str, default=0):
    for attr in node.get("attr", []):
        if attr.get("name") != name:
            continue
        for key, value in attr.items():
            if key.endswith("Val"):
                return value
    return default


_FS_OPERATIONS = {
    "FS_OP_OPEN": "open",
    "FS_OP_CLOSE": "close",
    "FS_OP_READ": "read",
    "FS_OP_PREAD": "pread",
    "FS_OP_WRITE": "write",
    "FS_OP_PWRITE": "pwrite",
    1: "open",
    2: "close",
    3: "read",
    4: "pread",
    5: "write",
    6: "pwrite",
}


def chakra_storage_events(nodes: list[dict]) -> list[TraceEvent]:
    """Convert only path-bearing filesystem STORAGE_NODEs to TraceEvents."""
    events = []
    for node in nodes:
        if node.get("type") != "STORAGE_NODE":
            continue
        fs = node.get("storage", {}).get("fs")
        if not isinstance(fs, dict):
            continue
        name = _FS_OPERATIONS.get(fs.get("op"))
        if name is None:
            continue
        size = fs.get("sizeBytes")
        events.append(TraceEvent(
            name=name,
            cat="POSIX",
            ts=float(node.get("startTimeMicros", 0)),
            dur=float(node.get("durationMicros", 0)),
            pid=int(_attribute_value(node, "pid", 0)),
            tid=int(_attribute_value(node, "tid", 0)),
            filename=fs.get("pathname") or None,
            size=int(size) if size is not None else None,
        ))
    events.sort(key=lambda event: event.ts)
    return events


@dataclass
class ChakraDatasetSpec:
    """Dataset facts supplied by the operator when Chakra has no file I/O."""

    data_folder: Optional[str] = None
    format: Optional[str] = None
    num_files_train: Optional[int] = None
    num_samples_per_file: Optional[int] = None
    record_length: Optional[int] = None
    record_length_stdev: Optional[int] = None


_TENSOR_DTYPES = {
    "float": ("float32", 4),
    "double": ("float64", 8),
    "half": ("float16", 2),
    "bfloat16": ("bfloat16", 2),
    "long int": ("int64", 8),
    "long": ("int64", 8),
    "int": ("int32", 4),
    "short": ("int16", 2),
    "char": ("int8", 1),
    "byte": ("uint8", 1),
    "bool": ("bool", 1),
}
_CONVOLUTION_OPS = {"aten::conv2d", "aten::convolution", "aten::_convolution"}


def _user_estimate(value, source: str) -> ParameterEstimate:
    return ParameterEstimate(value=value, confidence=Confidence.HIGH, source=source)


def _step_regions(nodes: list[dict]) -> list[list[dict]]:
    regions = []
    current = None
    for node in nodes:
        if node.get("name", "").startswith("ProfilerStep#"):
            if current is not None:
                regions.append(current)
            current = []
        elif current is not None:
            current.append(node)
    if current is not None:
        regions.append(current)
    if not regions:
        raise ChakraConfigError(
            "Chakra trace has no ProfilerStep# regions; recapture with "
            "torch.profiler.schedule() so per-step computation can be extracted"
        )
    return regions


def _timing_estimates(
    regions: list[list[dict]],
    allow_host_only_timing: bool,
    notes: list[str],
) -> tuple[ParameterEstimate, ParameterEstimate]:
    samples_us = []
    gpu_regions = 0
    host_regions = 0
    missing_cpu_attr = 0
    for region in regions:
        comp_nodes = [node for node in region if node.get("type") == "COMP_NODE"]
        missing_cpu_attr += sum(
            not any(attr.get("name") == "is_cpu_op" for attr in node.get("attr", []))
            for node in comp_nodes
        )
        gpu_nodes = [
            node for node in comp_nodes
            if _attribute_value(node, "is_cpu_op", True) is False
        ]
        if gpu_nodes:
            gpu_regions += 1
            selected = gpu_nodes
        else:
            host_regions += 1
            selected = comp_nodes
        samples_us.append(sum(float(node.get("durationMicros", 0)) for node in selected))

    if host_regions and not allow_host_only_timing:
        raise ChakraConfigError(
            f"Chakra timing has {host_regions} host-only regions without GPU "
            "nodes; use a CUPTI-complete trace or explicitly pass "
            "--allow-host-only-timing"
        )
    if missing_cpu_attr:
        notes.append(
            f"Chakra timing treated {missing_cpu_attr} COMP_NODEs with missing "
            "is_cpu_op attributes as host operations"
        )
    if not any(sample > 0 for sample in samples_us):
        raise ChakraConfigError("Chakra ProfilerStep# regions contain no positive durations")

    samples_s = [sample / 1e6 for sample in samples_us]
    mean = statistics.mean(samples_s)
    stdev = statistics.pstdev(samples_s) if len(samples_s) > 1 else 0.0
    conf = _confidence_from_count(len(samples_s), stdev / mean if mean else 0.0)
    notes.append(
        f"Chakra computation timing used {len(samples_s)} ProfilerStep# regions: "
        f"{gpu_regions} GPU-covered and {host_regions} host-only regions; "
        "values are sums of exclusive COMP_NODE durations, not wall-clock steps"
    )
    if host_regions:
        notes.append(
            "Chakra host-only timing measures recorded CPU host/launch activity, "
            "not GPU wall time"
        )
    return (
        ParameterEstimate(mean, conf, f"mean of {len(samples_s)} Chakra step sums"),
        ParameterEstimate(stdev, conf, "population stdev of Chakra step sums"),
    )


def _tensor_dtype(type_name) -> tuple[Optional[str], Optional[int]]:
    if not isinstance(type_name, str) or not type_name.startswith("Tensor("):
        return None, None
    inner = type_name[len("Tensor("):].split(")", 1)[0].strip().lower()
    return _TENSOR_DTYPES.get(inner, (None, None))


def _convolution_tensors(regions: list[list[dict]], notes: list[str]):
    observations = []
    skipped = 0
    for region in regions:
        candidates = [node for node in region if node.get("name") in _CONVOLUTION_OPS]
        if not candidates:
            continue
        # The first convolution consumes the step's model input in the initial
        # supported PyTorch CNN slice. Global shape frequency instead selects
        # frequently repeated internal activations (ResNet: [32,256,14,14]).
        try:
            inputs = candidates[0].get("inputs", {})
            shapes = ast.literal_eval(inputs["shapes"])
            types = ast.literal_eval(inputs["types"])
            shape = shapes[0]
            if (not isinstance(shape, (list, tuple)) or not 2 <= len(shape) <= 5
                    or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
                           for dim in shape)):
                raise ValueError("dynamic or invalid input shape")
            dtype, itemsize = _tensor_dtype(types[0])
        except (KeyError, IndexError, TypeError, ValueError, SyntaxError):
            skipped += 1
            continue
        observations.append((tuple(shape), dtype, itemsize))
    if skipped:
        notes.append(
            f"Skipped {skipped} convolutional shape records with missing, "
            "malformed, or dynamic Chakra inputs"
        )
    if not observations:
        return None, None, None

    shape_counts = Counter(observation[0] for observation in observations)
    largest_count = max(shape_counts.values())
    tied_shapes = sorted(shape for shape, count in shape_counts.items()
                         if count == largest_count)
    shape = tied_shapes[0]
    dtypes = Counter(
        (dtype, itemsize) for observed_shape, dtype, itemsize in observations
        if observed_shape == shape and dtype is not None
    )
    dtype = None
    itemsize = None
    if dtypes:
        largest_dtype_count = max(dtypes.values())
        dtype, itemsize = sorted(
            candidate for candidate, count in dtypes.items()
            if count == largest_dtype_count
        )[0]
    return shape, dtype, itemsize


def _positive(value, field_name: str) -> None:
    if value is not None and value <= 0:
        raise ChakraConfigError(f"{field_name} must be positive")


def build_chakra_schema(
    nodes: list[dict],
    *,
    dataset: ChakraDatasetSpec,
    data_roots: Optional[list[str]] = None,
    batch_size: Optional[int] = None,
    epochs: Optional[int] = None,
    allow_host_only_timing: bool = False,
    trace_name: str = "<memory>",
) -> DLIOSchema:
    """Build a DLIO schema without inferring facts absent from Chakra."""
    if not nodes:
        raise ChakraConfigError("Chakra trace contains no nodes")
    for value, name in (
        (batch_size, "batch_size"), (epochs, "epochs"),
        (dataset.num_files_train, "num_files_train"),
        (dataset.num_samples_per_file, "num_samples_per_file"),
        (dataset.record_length, "record_length"),
    ):
        _positive(value, name)
    if dataset.record_length_stdev is not None and dataset.record_length_stdev < 0:
        raise ChakraConfigError("record_length_stdev must be non-negative")

    events = chakra_storage_events(nodes)
    schema = SchemaExtractor(data_roots=data_roots).extract(events)
    had_storage_record_length = schema.record_length is not None
    schema.source_notes.append(f"Source Chakra trace: {trace_name}")
    if not events:
        schema.source_notes.append(
            "Chakra has no filesystem STORAGE_NODE events; dataset fields are "
            "CLI/synthetic choices, not Chakra file-I/O observations"
        )
    ignored_storage = sum(
        node.get("type") == "STORAGE_NODE"
        and _FS_OPERATIONS.get(node.get("storage", {}).get("fs", {}).get("op")) is None
        for node in nodes
    )
    if ignored_storage:
        schema.source_notes.append(
            f"Ignored {ignored_storage} Chakra storage nodes without supported "
            "filesystem path operations"
        )

    regions = _step_regions(nodes)
    (schema.computation_time_mean,
     schema.computation_time_stdev) = _timing_estimates(
        regions, allow_host_only_timing, schema.source_notes,
    )

    shape, tensor_dtype, itemsize = _convolution_tensors(regions, schema.source_notes)
    inferred_batch = shape[0] if shape is not None else None
    if batch_size is not None and inferred_batch is not None and batch_size != inferred_batch:
        raise ChakraConfigError(
            f"Explicit --batch-size {batch_size} conflicts with modal Chakra "
            f"input batch {inferred_batch}"
        )
    selected_batch = batch_size or inferred_batch
    if selected_batch is None and schema.batch_size is None:
        raise ChakraConfigError(
            "Could not infer batch size from a supported convolutional Chakra "
            "input; provide --batch-size"
        )
    if selected_batch is not None:
        if batch_size is not None:
            schema.batch_size = _user_estimate(batch_size, "operator --batch-size")
        else:
            confidence = Confidence.MEDIUM if len(regions) >= 2 else Confidence.LOW
            schema.batch_size = ParameterEstimate(
                inferred_batch, confidence,
                "modal leading dimension of supported convolutional Chakra inputs",
            )

    if any(node.get("name", "").startswith(("aten::", "torch::")) for node in nodes):
        schema.framework = ParameterEstimate(
            "pytorch", Confidence.HIGH, "PyTorch ATen operators in Chakra trace",
        )

    overrides = (
        ("data_folder", dataset.data_folder, "--data-folder"),
        ("format", dataset.format, "--format"),
        ("num_files_train", dataset.num_files_train, "--num-files-train"),
        ("num_samples_per_file", dataset.num_samples_per_file,
         "--num-samples-per-file"),
        ("record_length", dataset.record_length, "--record-length"),
        ("record_length_stdev", dataset.record_length_stdev,
         "--record-length-stdev"),
    )
    for field_name, value, option in overrides:
        if value is not None:
            setattr(schema, field_name, _user_estimate(value, f"operator {option}"))

    if epochs is not None:
        schema.epochs = _user_estimate(epochs, "operator --epochs")
    elif schema.epochs is None:
        schema.epochs = ParameterEstimate(
            1, Confidence.LOW, "DLIO default; Chakra has no epoch markers",
        )
    if schema.num_samples_per_file is None:
        schema.num_samples_per_file = ParameterEstimate(
            1, Confidence.LOW,
            "DLIO default; Chakra does not identify samples per file",
        )

    can_use_tensor_record = (
        schema.format is not None and schema.format.value in ("npy", "npz")
        and schema.record_length is None and not had_storage_record_length
        and shape is not None and tensor_dtype is not None
    )
    if can_use_tensor_record:
        dims = list(shape[1:])
        record_length = math.prod(dims) * itemsize
        confidence = Confidence.MEDIUM if len(regions) >= 2 else Confidence.LOW
        schema.record_dims = ParameterEstimate(
            dims, confidence, "modal Chakra input shape with batch dimension removed",
        )
        schema.record_element_type = ParameterEstimate(
            tensor_dtype, confidence, "dtype of modal Chakra input tensor",
        )
        schema.record_length = ParameterEstimate(
            record_length, confidence,
            "decoded NPY/NPZ tensor bytes: product(record_dims) * element size",
        )

    missing = []
    for field_name, option in (
        ("data_folder", "--data-folder"),
        ("format", "--format"),
        ("num_files_train", "--num-files-train"),
        ("record_length", "--record-length"),
    ):
        if getattr(schema, field_name) is None:
            missing.append(option)
    if missing:
        raise ChakraConfigError(
            "Chakra trace does not provide a complete DLIO dataset; provide "
            + ", ".join(missing)
            + " (NPY/NPZ can infer record_length from a supported input tensor)"
        )
    return schema
