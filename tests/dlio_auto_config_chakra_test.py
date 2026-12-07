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
import sys

import pytest
import yaml

from dlio_benchmark.auto_config.chakra import (
    ChakraConfigError,
    ChakraDatasetSpec,
    build_chakra_schema,
    chakra_storage_events,
    load_chakra_nodes,
)
from dlio_benchmark.auto_config.cli import main
from dlio_benchmark.auto_config.confidence import Confidence, ParameterEstimate
from dlio_benchmark.auto_config.extractor import DLIOSchema
from dlio_benchmark.auto_config.generator import generate_yaml


def _json_trace(path, nodes):
    metadata = {"attr": [{"name": "schema", "stringVal": "test"}]}
    path.write_text("".join(json.dumps(obj) for obj in [metadata] + nodes))
    return path


def test_jsonizer_stream_and_storage_events(tmp_path):
    nodes = [
        {"id": "1", "name": "ProfilerStep#1", "type": "COMP_NODE"},
        {"id": "2", "name": "open", "type": "STORAGE_NODE",
         "startTimeMicros": "100", "durationMicros": "5",
         "storage": {"fs": {"op": "FS_OP_OPEN", "pathname": "/data/a.npy"}}},
        {"id": "3", "name": "read", "type": "STORAGE_NODE",
         "startTimeMicros": "110", "durationMicros": "10",
         "attr": [{"name": "tid", "int64Val": "7"}],
         "storage": {"fs": {"op": "FS_OP_READ", "pathname": "/data/a.npy",
                              "sizeBytes": "65536"}}},
    ]
    path = _json_trace(tmp_path / "trace.json", nodes)

    assert load_chakra_nodes(path) == nodes
    events = chakra_storage_events(nodes)
    assert [(event.name, event.ts, event.dur, event.size) for event in events] == [
        ("open", 100.0, 5.0, None), ("read", 110.0, 10.0, 65536)
    ]
    assert events[1].tid == 7
    assert events[1].filename == "/data/a.npy"


def test_json_object_with_nodes_is_accepted(tmp_path):
    nodes = [{"id": "1", "name": "ProfilerStep#1", "type": "COMP_NODE"}]
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"nodes": nodes}))
    assert load_chakra_nodes(path) == nodes


def test_missing_trace_is_actionable(tmp_path):
    with pytest.raises(ChakraConfigError, match="not found"):
        load_chakra_nodes(tmp_path / "missing.et")


def test_malformed_json_has_path_and_position(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{}{"id":')
    with pytest.raises(ChakraConfigError, match=r"broken\.json.*position"):
        load_chakra_nodes(path)


def test_node_and_file_limits_do_not_truncate(tmp_path):
    nodes = [
        {"id": "1", "name": "one", "type": "COMP_NODE"},
        {"id": "2", "name": "two", "type": "COMP_NODE"},
    ]
    path = _json_trace(tmp_path / "trace.json", nodes)
    with pytest.raises(ChakraConfigError, match="node limit"):
        load_chakra_nodes(path, max_nodes=1)
    with pytest.raises(ChakraConfigError, match="byte limit"):
        load_chakra_nodes(path, max_file_bytes=10)


def test_unknown_storage_ops_are_not_reclassified():
    nodes = [
        {"id": "1", "name": "sync", "type": "STORAGE_NODE",
         "storage": {"fs": {"op": "FS_OP_FSYNC", "pathname": "/data/a.npy"}}},
        {"id": "2", "name": "fault", "type": "STORAGE_NODE",
         "storage": {"page": {"op": "PAGE_OP_READAHEAD_SYNC"}}},
    ]
    assert chakra_storage_events(nodes) == []


def test_binary_et_round_trip(tmp_path):
    et_def = pytest.importorskip("chakra.schema.protobuf.et_def_pb2")
    protolib = pytest.importorskip("chakra.src.third_party.utils.protolib")
    path = tmp_path / "trace.et"
    with path.open("wb") as trace:
        protolib.encodeMessage(trace, et_def.GlobalMetadata(version="test"))
        protolib.encodeMessage(trace, et_def.Node(
            id=1, name="aten::conv2d", type=et_def.COMP_NODE,
            duration_micros=42,
        ))

    nodes = load_chakra_nodes(path)
    assert len(nodes) == 1
    assert nodes[0]["name"] == "aten::conv2d"
    assert nodes[0]["type"] == "COMP_NODE"
    assert nodes[0]["durationMicros"] == "42"


def _comp(node_id, name, duration, cpu=True, shapes=None, types=None):
    node = {"id": str(node_id), "name": name, "type": "COMP_NODE",
            "durationMicros": str(duration),
            "attr": [{"name": "is_cpu_op", "boolVal": cpu}]}
    if shapes is not None:
        node["inputs"] = {"shapes": repr(shapes), "types": repr(types)}
    return node


def _resnet_step(start_id, step, host_us, gpu_us=None, shape=None):
    shape = shape or [32, 3, 224, 224]
    result = [
        _comp(start_id, f"ProfilerStep#{step}", 0),
        _comp(start_id + 1, "aten::conv2d", host_us,
              shapes=[shape, [64, 3, 7, 7]],
              types=["Tensor(float)", "Tensor(float)"]),
    ]
    if gpu_us is not None:
        result.append(_comp(start_id + 2, "kernel", gpu_us, cpu=False))
    return result


def _npy_dataset(**overrides):
    values = dict(data_folder="./data/chakra_npy", format="npy",
                  num_files_train=320, num_samples_per_file=1)
    values.update(overrides)
    return ChakraDatasetSpec(**values)


def test_gpu_timing_batch_and_tensor_record():
    nodes = (_resnet_step(1, 1, 1000, gpu_us=40_000)
             + _resnet_step(4, 2, 1000, gpu_us=60_000))
    schema = build_chakra_schema(nodes, dataset=_npy_dataset(), epochs=1)

    assert schema.batch_size.value == 32
    assert schema.record_dims.value == [3, 224, 224]
    assert schema.record_element_type.value == "float32"
    assert schema.record_length.value == 602112
    assert schema.framework.value == "pytorch"
    assert schema.computation_time_mean.value == pytest.approx(0.05)
    assert schema.computation_time_stdev.value == pytest.approx(0.01)
    assert any("GPU" in note and "exclusive" in note for note in schema.source_notes)
    assert any("no filesystem STORAGE_NODE" in note for note in schema.source_notes)


def test_host_only_requires_opt_in_and_has_population_stdev():
    nodes = _resnet_step(1, 1, 30_000) + _resnet_step(3, 2, 50_000)
    with pytest.raises(ChakraConfigError, match="--allow-host-only-timing"):
        build_chakra_schema(nodes, dataset=_npy_dataset(), epochs=1)

    schema = build_chakra_schema(
        nodes, dataset=_npy_dataset(), epochs=1, allow_host_only_timing=True,
    )
    assert schema.computation_time_mean.value == pytest.approx(0.04)
    assert schema.computation_time_stdev.value == pytest.approx(0.01)
    assert any("not GPU wall time" in note for note in schema.source_notes)


def test_mixed_gpu_coverage_uses_per_region_opt_in_host_fallback():
    nodes = _resnet_step(1, 1, 1000, gpu_us=40_000) + _resnet_step(4, 2, 50_000)
    with pytest.raises(ChakraConfigError, match="host-only regions"):
        build_chakra_schema(nodes, dataset=_npy_dataset(), epochs=1)

    schema = build_chakra_schema(
        nodes, dataset=_npy_dataset(), epochs=1, allow_host_only_timing=True,
    )
    assert schema.computation_time_mean.value == pytest.approx(0.045)
    assert schema.computation_time_stdev.value == pytest.approx(0.005)
    assert any("1 GPU-covered and 1 host-only" in note for note in schema.source_notes)


def test_one_sample_has_zero_stdev_and_low_confidence():
    schema = build_chakra_schema(
        _resnet_step(1, 1, 30_000), dataset=_npy_dataset(), epochs=1,
        allow_host_only_timing=True,
    )
    assert schema.computation_time_stdev.value == 0.0
    assert schema.computation_time_mean.confidence == Confidence.LOW


def test_missing_profiler_steps_is_actionable():
    nodes = [_comp(1, "aten::conv2d", 100, shapes=[[32, 3, 224, 224]],
                   types=["Tensor(float)"])]
    with pytest.raises(ChakraConfigError, match="ProfilerStep#"):
        build_chakra_schema(nodes, dataset=_npy_dataset())


def test_missing_dataset_fields_are_reported_together():
    nodes = _resnet_step(1, 1, 100) + _resnet_step(3, 2, 200)
    with pytest.raises(ChakraConfigError) as error:
        build_chakra_schema(nodes, dataset=ChakraDatasetSpec(),
                            allow_host_only_timing=True)
    message = str(error.value)
    for option in ("--data-folder", "--format", "--num-files-train", "--record-length"):
        assert option in message


def test_non_convolutional_trace_requires_batch_override():
    nodes = [
        _comp(1, "ProfilerStep#1", 0),
        _comp(2, "aten::add", 100, shapes=[[16, 128], [16, 128]],
              types=["Tensor(float)", "Tensor(float)"]),
    ]
    with pytest.raises(ChakraConfigError, match="--batch-size"):
        build_chakra_schema(nodes, dataset=_npy_dataset(record_length=2048),
                            allow_host_only_timing=True)
    schema = build_chakra_schema(
        nodes, dataset=_npy_dataset(record_length=2048), batch_size=16,
        allow_host_only_timing=True,
    )
    assert schema.batch_size.value == 16
    assert schema.record_length.value == 2048
    assert schema.record_dims is None


def test_npy_tensor_bytes_do_not_replace_encoded_jpeg_size():
    nodes = _resnet_step(1, 1, 100)
    with pytest.raises(ChakraConfigError, match="--record-length"):
        build_chakra_schema(nodes, dataset=_npy_dataset(format="jpeg"),
                            allow_host_only_timing=True)


def test_shape_ties_malformed_shapes_and_batch_conflict_are_deterministic():
    nodes = [comp for shape in ([64, 3, 224, 224], [32, 3, 224, 224])
             for comp in _resnet_step(1 if shape[0] == 64 else 4,
                                      1 if shape[0] == 64 else 2, 100,
                                      shape=shape)]
    bad = _comp(99, "aten::conv2d", 0, shapes=[[32, "unknown"]],
                types=["Tensor(float)"])
    del bad["attr"]
    nodes.insert(1, bad)

    schema = build_chakra_schema(nodes, dataset=_npy_dataset(), epochs=1,
                                 allow_host_only_timing=True)
    assert schema.batch_size.value == 32
    assert schema.computation_time_mean.value == pytest.approx(0.0001)
    assert any("Skipped 1 convolutional shape" in note for note in schema.source_notes)
    assert any("missing is_cpu_op" in note for note in schema.source_notes)
    with pytest.raises(ChakraConfigError, match="64.*32|32.*64"):
        build_chakra_schema(nodes, dataset=_npy_dataset(), batch_size=64,
                            allow_host_only_timing=True)


def test_first_convolution_per_step_identifies_input_not_internal_activations():
    nodes = []
    node_id = 1
    for step in range(2):
        nodes.extend(_resnet_step(node_id, step, 100))
        node_id += 3
        for _ in range(3):
            nodes.append(_comp(
                node_id, "aten::conv2d", 100,
                shapes=[[32, 256, 14, 14], [64, 256, 1, 1]],
                types=["Tensor(float)", "Tensor(float)"],
            ))
            node_id += 1

    schema = build_chakra_schema(
        nodes, dataset=_npy_dataset(), epochs=1, allow_host_only_timing=True,
    )
    assert schema.record_dims.value == [3, 224, 224]
    assert schema.record_length.value == 602112


def test_storage_inventory_is_preserved_over_tensor_derived_size():
    nodes = _resnet_step(1, 1, 100) + [
        {"id": "10", "name": "open", "type": "STORAGE_NODE",
         "startTimeMicros": "1", "durationMicros": "1",
         "storage": {"fs": {"op": "FS_OP_OPEN",
                              "pathname": "/data/train/sample.npy"}}},
        {"id": "11", "name": "read", "type": "STORAGE_NODE",
         "startTimeMicros": "2", "durationMicros": "1",
         "storage": {"fs": {"op": "FS_OP_READ", "sizeBytes": "128",
                              "pathname": "/data/train/sample.npy"}}},
    ]
    schema = build_chakra_schema(nodes, dataset=ChakraDatasetSpec(),
                                 allow_host_only_timing=True)
    assert schema.format.value == "npy"
    assert schema.data_folder.value == "/data/train"
    assert schema.num_files_train.value == 1
    assert schema.record_length.value == 128
    assert schema.record_dims is None
    assert not any("no filesystem STORAGE_NODE" in note for note in schema.source_notes)


def _high(value, source="test"):
    return ParameterEstimate(value, Confidence.HIGH, source)


def test_generator_emits_tensor_fields_notes_and_real_booleans(tmp_path, monkeypatch):
    schema = DLIOSchema(
        framework=_high("pytorch"), data_folder=_high("./data"),
        format=_high("npy"), num_files_train=_high(1),
        record_length=_high(602112), record_dims=_high([3, 224, 224]),
        record_element_type=_high("float32"), batch_size=_high(32), epochs=_high(1),
        source_notes=["ordinary provenance", "second line\n# remains a comment"],
    )
    output = tmp_path / "generated.yaml"
    generate_yaml(schema, str(output), generate_data=True)
    text = output.read_text()
    cfg = yaml.safe_load(text)

    assert cfg["dataset"]["record_dims"] == [3, 224, 224]
    assert cfg["dataset"]["record_element_type"] == "float32"
    assert cfg["workflow"]["generate_data"] is True
    assert "# second line" in text
    assert "# remains a comment" in text
    assert "\nremains a comment" not in text
    monkeypatch.setattr(sys, "argv", [
        "auto_config", "validate", "--config", str(output),
    ])
    assert main() == 0

    default_output = tmp_path / "default.yaml"
    generate_yaml(schema, str(default_output))
    assert yaml.safe_load(default_output.read_text())["workflow"]["generate_data"] is False


def _cli_args(trace, output, *extra):
    return [
        "auto_config", "analyze-chakra", "--trace", str(trace),
        "--output", str(output), "--name", "resnet50_chakra",
        "--data-folder", "./data/chakra_npy", "--format", "npy",
        "--num-files-train", "320", "--num-samples-per-file", "1",
        "--epochs", "1", *extra,
    ]


def test_analyze_chakra_cli_generates_complete_npy_config(tmp_path, monkeypatch):
    nodes = _resnet_step(1, 1, 30_000) + _resnet_step(3, 2, 50_000)
    trace = _json_trace(tmp_path / "trace.json", nodes)
    output = tmp_path / "dlio.yaml"
    monkeypatch.setattr(sys, "argv", _cli_args(
        trace, output, "--generate-data", "--allow-host-only-timing",
    ))

    assert main() == 0
    cfg = yaml.safe_load(output.read_text())
    assert cfg["model"]["name"] == "resnet50_chakra"
    assert cfg["framework"] == "pytorch"
    assert cfg["workflow"]["generate_data"] is True
    assert cfg["dataset"]["format"] == "npy"
    assert cfg["dataset"]["num_files_train"] == 320
    assert cfg["dataset"]["record_length"] == 602112
    assert cfg["dataset"]["record_dims"] == [3, 224, 224]
    assert cfg["dataset"]["record_element_type"] == "float32"
    assert cfg["reader"]["batch_size"] == 32
    assert cfg["train"]["epochs"] == 1
    assert cfg["train"]["computation_time"]["mean"] == pytest.approx(0.04)
    assert cfg["train"]["computation_time"]["stdev"] == pytest.approx(0.01)
    assert "not GPU wall time" in output.read_text()


def test_analyze_chakra_rejects_host_timing_without_output(tmp_path, monkeypatch):
    nodes = _resnet_step(1, 1, 30_000) + _resnet_step(3, 2, 50_000)
    trace = _json_trace(tmp_path / "trace.json", nodes)
    output = tmp_path / "should_not_exist.yaml"
    monkeypatch.setattr(sys, "argv", _cli_args(trace, output))

    assert main() == 1
    assert not output.exists()


@pytest.mark.parametrize("option,value", [
    ("--num-files-train", "0"),
    ("--num-samples-per-file", "0"),
    ("--record-length", "0"),
    ("--batch-size", "0"),
    ("--epochs", "0"),
])
def test_analyze_chakra_rejects_non_positive_numbers(
        tmp_path, monkeypatch, option, value):
    trace = _json_trace(tmp_path / "trace.json", _resnet_step(1, 1, 100))
    output = tmp_path / "should_not_exist.yaml"
    args = _cli_args(trace, output, "--allow-host-only-timing", option, value)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not output.exists()
