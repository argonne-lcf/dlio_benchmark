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

"""
CLI entry point for dlio_benchmark.auto_config.

Sub-commands:
  run       -- instrument a workload and generate a DLIO config
  analyze         -- parse existing .pfw traces and generate a DLIO config
  analyze-chakra -- generate a config from Chakra .et or jsonizer .json
  validate       -- check that a DLIO config YAML is well-formed
  compare   -- compare an original trace against a DLIO replay trace

Examples:
  python -m dlio_benchmark.auto_config run \\
      --command "python train.py --epochs 1" \\
      --data-roots /data/imagenet \\
      --output dlio_imagenet.yaml

  python -m dlio_benchmark.auto_config analyze \\
      --trace-dir ./traces \\
      --data-roots /data/imagenet \\
      --output dlio_imagenet.yaml

  python -m dlio_benchmark.auto_config analyze \\
      --trace-dir ./traces --data-roots /data/imagenet \\
      --timing-backend auto --output dlio_imagenet.yaml

  python -m dlio_benchmark.auto_config validate \\
      --config dlio_imagenet.yaml

  python -m dlio_benchmark.auto_config compare \\
      --original-trace ./traces_original \\
      --dlio-trace ./traces_dlio \\
      --data-roots /data/imagenet
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _generate_config(args: argparse.Namespace, events: list) -> int:
    from .extractor import SchemaExtractor
    from .generator import generate_yaml
    from .timing import TimingBackendError, resolve_timing_overrides

    schema = SchemaExtractor(data_roots=args.data_roots).extract(events)
    try:
        timing = resolve_timing_overrides(
            trace_dir=args.trace_dir,
            backend=args.timing_backend,
            executable=args.dftracer_utils_executable,
            event_map=args.timing_event_map,
        )
    except TimingBackendError as exc:
        logger.error("Timing extraction failed: %s", exc)
        return 1

    generate_yaml(
        schema,
        args.output,
        workload_name=args.name,
        computation_time=timing.computation_time,
        preprocess_time=timing.preprocess_time,
    )
    logger.info("Config written to %s", args.output)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .instrument import DFTracerInstrumenter
    from .parser import parse_traces

    instrumenter = DFTracerInstrumenter(
        data_roots=args.data_roots,
        output_dir=args.trace_dir,
    )
    pfw_files = instrumenter.run(args.command)
    if not pfw_files:
        logger.error("No trace files produced. Is dftracer installed?")
        return 1

    events = parse_traces(pfw_files, data_roots=args.data_roots)
    return _generate_config(args, events)


def _cmd_analyze(args: argparse.Namespace) -> int:
    from .parser import find_trace_files, parse_traces

    pfw_files = find_trace_files(args.trace_dir)
    if not pfw_files:
        logger.error(f"No .pfw or .pfw.gz files found in {args.trace_dir}")
        return 1

    events = parse_traces(pfw_files, data_roots=args.data_roots)
    return _generate_config(args, events)


def _cmd_analyze_chakra(args: argparse.Namespace) -> int:
    from .chakra import (
        ChakraConfigError,
        ChakraDatasetSpec,
        build_chakra_schema,
        load_chakra_nodes,
    )
    from .generator import generate_yaml

    dataset = ChakraDatasetSpec(
        data_folder=args.data_folder,
        format=args.format,
        num_files_train=args.num_files_train,
        num_samples_per_file=args.num_samples_per_file,
        record_length=args.record_length,
        record_length_stdev=args.record_length_stdev,
    )
    try:
        nodes = load_chakra_nodes(args.trace)
        schema = build_chakra_schema(
            nodes,
            dataset=dataset,
            data_roots=args.data_roots,
            batch_size=args.batch_size,
            epochs=args.epochs,
            allow_host_only_timing=args.allow_host_only_timing,
            trace_name=str(args.trace),
        )
    except ChakraConfigError as exc:
        logger.error("Chakra extraction failed: %s", exc)
        return 1

    if args.generate_data:
        schema.source_notes.append(
            "workflow.generate_data=True is an operator-selected synthetic "
            "dataset choice, not a reconstruction of the original encoded data"
        )
    generate_yaml(
        schema,
        args.output,
        workload_name=args.name,
        generate_data=args.generate_data,
    )
    logger.info("Config written to %s", args.output)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    import yaml

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        return 1
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as e:
        logger.error(f"YAML parse error: {e}")
        return 1

    errors = []
    # Check required top-level sections
    for section in ("dataset", "reader", "train"):
        if section not in cfg:
            errors.append(f"Missing required section: {section}")

    # Check dataset sub-fields
    ds = cfg.get("dataset", {})
    for field in ("format", "num_files_train", "record_length"):
        if field not in ds:
            errors.append(f"dataset.{field} is missing")

    if errors:
        for e in errors:
            logger.error(f"  {e}")
        return 1

    logger.info(f"Config {config_path} is valid")
    if "dataset" in cfg:
        logger.info(f"  format:           {cfg['dataset'].get('format')}")
        logger.info(f"  num_files_train:  {cfg['dataset'].get('num_files_train')}")
        logger.info(f"  record_length:    {cfg['dataset'].get('record_length')}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from .parser import find_trace_files, parse_traces
    from .compare import compare_traces

    orig_files = find_trace_files(args.original_trace)
    dlio_files  = find_trace_files(args.dlio_trace)

    if not orig_files:
        logger.error(f"No trace files in {args.original_trace}")
        return 1
    if not dlio_files:
        logger.error(f"No trace files in {args.dlio_trace}")
        return 1

    orig_events = parse_traces(orig_files, data_roots=args.data_roots)
    dlio_events  = parse_traces(dlio_files, data_roots=args.data_roots)

    report = compare_traces(orig_events, dlio_events)
    print(report.summary())

    if args.output:
        Path(args.output).write_text(report.summary() + "\n")
        logger.info(f"Report saved to {args.output}")

    return 0 if report.overall_score >= 0.7 else 1


def _add_timing_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--timing-backend",
        choices=("python", "auto", "dftracer-utils"),
        default="python",
        help="python: existing inference only; auto: native fit with fallback; "
             "dftracer-utils: require the native fit (default: python)",
    )
    parser.add_argument(
        "--dftracer-utils-executable",
        default="dftracer_gen_dlio_config",
        help="Native executable from dftracer-utils==0.0.14",
    )
    parser.add_argument(
        "--timing-event-map",
        default=None,
        metavar="YAML",
        help="Optional fetch_block/fetch_iter/preprocess/item event mapping",
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m dlio_benchmark.auto_config",
        description="Auto-generate DLIO configs from dftracer or Chakra workload traces",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # -- run --
    run = sub.add_parser("run", help="Instrument a workload and generate a DLIO config")
    run.add_argument("--command", required=True, help="Shell command to instrument")
    run.add_argument("--data-roots", nargs="+", required=True, metavar="DIR",
                     help="Dataset root directories to trace")
    run.add_argument("--trace-dir", default="./auto_config_traces",
                     help="Directory to write .pfw trace files (default: ./auto_config_traces)")
    run.add_argument("--output", default="dlio_auto.yaml", help="Output YAML path")
    run.add_argument("--name", default="auto_generated", help="Workload name in config")
    _add_timing_arguments(run)

    # -- analyze --
    analyze = sub.add_parser("analyze", help="Parse existing traces and generate a DLIO config")
    analyze.add_argument("--trace-dir", required=True, help="Directory containing .pfw files")
    analyze.add_argument("--data-roots", nargs="+", default=None, metavar="DIR",
                         help="Dataset root directories (for filtering)")
    analyze.add_argument("--output", default="dlio_auto.yaml", help="Output YAML path")
    analyze.add_argument("--name", default="auto_generated", help="Workload name in config")
    _add_timing_arguments(analyze)

    # -- analyze-chakra --
    chakra = sub.add_parser(
        "analyze-chakra",
        help="Generate a DLIO config from a Chakra .et or jsonizer .json trace",
        description="Local operator CLI for bounded Chakra trace analysis",
    )
    chakra.add_argument("--trace", required=True,
                        help="Chakra .et or chakra_jsonizer .json trace")
    chakra.add_argument("--data-roots", nargs="+", default=None, metavar="DIR",
                        help="Dataset roots used to filter filesystem storage nodes")
    chakra.add_argument("--output", default="dlio_auto.yaml", help="Output YAML path")
    chakra.add_argument("--name", default="auto_generated", help="Workload name")
    chakra.add_argument("--data-folder", default=None,
                        help="Dataset folder when file I/O is absent or overridden")
    chakra.add_argument("--format", default=None,
                        choices=("jpeg", "png", "npy", "npz", "hdf5",
                                 "tfrecord", "csv", "indexed_binary"),
                        help="DLIO dataset format (explicit for storage-free traces)")
    chakra.add_argument("--num-files-train", type=_positive_int, default=None)
    chakra.add_argument("--num-samples-per-file", type=_positive_int, default=None)
    chakra.add_argument("--record-length", type=_positive_int, default=None,
                        metavar="BYTES",
                        help="Encoded record size; inferred only for tensor NPY/NPZ")
    chakra.add_argument("--record-length-stdev", type=_nonnegative_int, default=None,
                        metavar="BYTES")
    chakra.add_argument("--batch-size", type=_positive_int, default=None,
                        help="Required for unsupported non-convolutional shape inference")
    chakra.add_argument("--epochs", type=_positive_int, default=None,
                        help="Training epochs (default 1 with LOW-confidence annotation)")
    chakra.add_argument("--generate-data", action="store_true",
                        help="Generate the explicitly selected synthetic NPY/NPZ dataset")
    chakra.add_argument("--allow-host-only-timing", action="store_true",
                        help="Allow host/launch sums where no GPU nodes exist; not GPU wall time")

    # -- validate --
    validate = sub.add_parser("validate", help="Validate a DLIO YAML config")
    validate.add_argument("--config", required=True, help="Path to DLIO YAML config")

    # -- compare --
    compare = sub.add_parser("compare", help="Compare original vs DLIO replay trace")
    compare.add_argument("--original-trace", required=True, metavar="DIR",
                         help="Directory with original workload .pfw files")
    compare.add_argument("--dlio-trace", required=True, metavar="DIR",
                         help="Directory with DLIO replay .pfw files")
    compare.add_argument("--data-roots", nargs="+", default=None, metavar="DIR")
    compare.add_argument("--output", default=None, help="Save report to file")

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "run":      _cmd_run,
        "analyze":  _cmd_analyze,
        "analyze-chakra": _cmd_analyze_chakra,
        "validate": _cmd_validate,
        "compare":  _cmd_compare,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
