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
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .confidence import Confidence, ParameterEstimate
from .parser import TraceEvent

logger = logging.getLogger(__name__)

# File extension → DLIO format string
_EXT_MAP = {
    ".h5": "hdf5", ".hdf5": "hdf5",
    ".npy": "npy",
    ".npz": "npz",
    ".tfrecord": "tfrecord",
    ".jpg": "jpeg", ".jpeg": "jpeg",
    ".png": "png",
    ".csv": "csv",
    ".bin": "indexed_binary",
}

# Minimum read size to be considered a sample read (filters out metadata reads).
# Small image formats (PNG/JPEG) can be <512 bytes; use 32 bytes as the floor.
_MIN_SAMPLE_READ = 32  # bytes
_ONE_SAMPLE_FILE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class DLIOSchema:
    # Dataset
    format: ParameterEstimate[str] | None = None
    data_folder: ParameterEstimate[str] | None = None
    record_length: ParameterEstimate[int] | None = None
    record_length_stdev: ParameterEstimate[int] | None = None
    record_dims: ParameterEstimate[list[int]] | None = None
    record_element_type: ParameterEstimate[str] | None = None
    num_files_train: ParameterEstimate[int] | None = None
    num_samples_per_file: ParameterEstimate[int] | None = None
    # Reader
    batch_size: ParameterEstimate[int] | None = None
    read_threads: ParameterEstimate[int] | None = None
    prefetch_size: ParameterEstimate[int] | None = None
    file_shuffle: ParameterEstimate[str] | None = None
    sample_shuffle: ParameterEstimate[str] | None = None
    # Training
    framework: ParameterEstimate[str] | None = None
    computation_time_mean: ParameterEstimate[float] | None = None
    computation_time_stdev: ParameterEstimate[float] | None = None
    epochs: ParameterEstimate[int] | None = None
    # Checkpointing
    do_checkpoint: ParameterEstimate[bool] | None = None
    checkpoint_interval_epochs: ParameterEstimate[int] | None = None
    # Provenance for source-specific semantics that inline confidence comments
    # cannot express (for example host-only Chakra timing or CLI dataset data).
    source_notes: list[str] = field(default_factory=list)


def _confidence_from_count(n: int, cv: float = 0.0) -> Confidence:
    """Assign confidence based on observation count and coefficient of variation."""
    if n >= 100 and cv < 0.2:
        return Confidence.HIGH
    if n >= 10 and cv < 0.5:
        return Confidence.MEDIUM
    return Confidence.LOW


def _mode(values: list) -> tuple:
    """Return (mode_value, fraction_that_match)."""
    if not values:
        return None, 0.0
    c = Counter(values)
    mode_val, count = c.most_common(1)[0]
    return mode_val, count / len(values)


class SchemaExtractor:
    def __init__(self, data_roots: list[str] | None = None):
        # Store both the raw roots and their realpath equivalents so we match
        # Lustre paths (/lus/eagle/...) and NFS aliases (/eagle/...) equally.
        raw = [str(Path(r).resolve()) for r in (data_roots or [])]
        real = [os.path.realpath(r) for r in raw]
        self.data_roots = list(dict.fromkeys(raw + real))  # dedup, order-preserving

    def _in_data_roots(self, filename: str | None) -> bool:
        if not filename or not self.data_roots:
            return True  # no filter → accept everything
        # Synthetic fhash filenames (from preload traces) always pass through.
        # Check with 'in' in case resolve() prepended a CWD.
        if "__fhash__" in filename:
            return True
        # Preload traces may record different path aliases for the same filesystem
        fn_real = os.path.realpath(filename) if filename else filename
        return any(
            filename.startswith(root) or fn_real.startswith(root)
            for root in self.data_roots
        )

    def extract(self, events: list[TraceEvent]) -> DLIOSchema:
        schema = DLIOSchema()

        # POSIX preload traces: read() uses file descriptors, not paths, so
        # filename is often None. Accept all read events with a size — they are
        # all data reads during training.
        read_events = [
            e for e in events
            if e.name in ("read", "pread64", "pread") and e.is_io()
            and e.size and e.size >= _MIN_SAMPLE_READ
            and (e.filename is None or self._in_data_roots(e.filename))
        ]
        open_events = [
            e for e in events
            if e.name in ("open", "open64", "openat") and e.is_io()
            and self._in_data_roots(e.filename)
        ]
        write_events = [
            e for e in events
            if e.name in ("write", "pwrite64", "pwrite") and e.is_io()
            and not self._in_data_roots(e.filename)
        ]
        app_events = [e for e in events if e.is_app()]

        self._extract_format(schema, open_events)
        self._extract_record_length(schema, read_events, open_events)  # must run before file_inventory
        self._extract_file_inventory(schema, open_events, read_events)
        self._extract_samples_per_file(schema, read_events, open_events)
        self._extract_batch_and_threads(schema, read_events, app_events)
        self._extract_computation_time(schema, read_events)
        self._extract_shuffle(schema, open_events, read_events)
        self._extract_framework(schema, open_events, app_events)
        self._extract_epochs(schema, app_events, open_events)
        self._extract_checkpoint(schema, write_events, app_events)

        return schema

    # ------------------------------------------------------------------
    def _extract_format(self, schema: DLIOSchema, opens: list[TraceEvent]) -> None:
        exts = []
        for ev in opens:
            if ev.filename and "__fhash__" not in ev.filename:
                ext = Path(ev.filename).suffix.lower()
                if ext in _EXT_MAP:
                    exts.append(ext)
        if not exts:
            # fhash traces: can't determine format from hashes alone;
            # infer from data_roots path if possible
            if self.data_roots:
                root = self.data_roots[0]
                for ext, fmt in _EXT_MAP.items():
                    if ext.lstrip(".") in root.lower():
                        schema.format = ParameterEstimate(
                            value=fmt, confidence=Confidence.LOW,
                            source=f"format inferred from data_roots path ({root})"
                        )
                        # Also set data_folder from the data_root
                        schema.data_folder = ParameterEstimate(
                            value=root, confidence=Confidence.LOW,
                            source="data_roots path (fhash trace — verify)"
                        )
                        break
            return
        mode_ext, frac = _mode(exts)
        fmt = _EXT_MAP[mode_ext]
        conf = Confidence.HIGH if frac > 0.9 and len(exts) >= 5 else Confidence.MEDIUM
        schema.format = ParameterEstimate(
            value=fmt, confidence=conf,
            source=f"file extension '{mode_ext}' in {frac*100:.0f}% of {len(exts)} opens"
        )
        # Set data_folder as common prefix of opened data files
        data_files = [ev.filename for ev in opens
                      if ev.filename and Path(ev.filename).suffix.lower() in _EXT_MAP]
        if data_files:
            schema.data_folder = ParameterEstimate(
                value=str(Path(data_files[0]).parent), confidence=Confidence.MEDIUM,
                source="common parent of opened data files"
            )

    def _extract_file_inventory(self, schema: DLIOSchema, opens: list[TraceEvent],
                                 reads: list[TraceEvent] | None = None) -> None:
        # Primary: files with real extensions
        data_files = {
            ev.filename for ev in opens
            if ev.filename and Path(ev.filename).suffix.lower() in _EXT_MAP
        }
        if data_files:
            n = len(data_files)
            schema.num_files_train = ParameterEstimate(
                value=n, confidence=_confidence_from_count(n),
                source=f"{n} unique data files opened"
            )
            return

        # Fallback for fhash traces: use unique fhashes from reads whose size
        # matches the modal read size (data reads, not metadata/venv reads).
        if reads and schema.record_length:
            modal_size = schema.record_length.value
            # Accept reads within ±50% of modal size
            lo, hi = modal_size * 0.5, modal_size * 2.0
            data_reads = [e for e in reads if e.filename and e.size and lo <= e.size <= hi]
            data_fhashes = {e.filename for e in data_reads}
            n = len(data_fhashes)
            if n > 0:
                schema.num_files_train = ParameterEstimate(
                    value=n, confidence=Confidence.LOW,
                    source=f"{n} unique fhashes with data-range read sizes (~{modal_size}B)"
                )

    def _extract_record_length(self, schema: DLIOSchema, reads: list[TraceEvent],
                               opens: list[TraceEvent] | None = None) -> None:
        # Image files contain one sample, but decoders commonly issue several
        # reads per open. Reconstruct bytes per open instead of treating the
        # decoder's buffer size (often 4096) as the sample's record length.
        open_counts = Counter(
            ev.filename for ev in (opens or [])
            if ev.filename and Path(ev.filename).suffix.lower() in _ONE_SAMPLE_FILE_EXTENSIONS
        )
        image_sizes = []
        for filename, count in open_counts.items():
            total_bytes = sum(
                ev.size for ev in reads
                if ev.filename == filename and ev.size and ev.size >= _MIN_SAMPLE_READ
            )
            if count and total_bytes >= _MIN_SAMPLE_READ:
                image_sizes.append(total_bytes / count)

        sizes = image_sizes or [e.size for e in reads if e.size]
        if not sizes:
            return
        mode_size, frac = _mode(sizes)
        mean = statistics.mean(sizes)
        stdev = statistics.stdev(sizes) if len(sizes) > 1 else 0
        cv = stdev / mean if mean > 0 else 0
        conf = _confidence_from_count(len(sizes), cv)
        if image_sizes:
            value = int(round(statistics.median(sizes)))
            source = f"median bytes per open across {len(sizes)} image files"
        else:
            value = int(mode_size)
            source = f"mode of {len(sizes)} read sizes ({frac*100:.0f}% match)"
        schema.record_length = ParameterEstimate(
            value=value, confidence=conf, source=source
        )
        schema.record_length_stdev = ParameterEstimate(
            value=int(stdev), confidence=conf,
            source=f"stdev of sample sizes (cv={cv:.2f})"
        )

    def _extract_samples_per_file(self, schema: DLIOSchema,
                                   reads: list[TraceEvent],
                                   opens: list[TraceEvent] | None = None) -> None:
        image_files = {
            ev.filename for ev in (opens or [])
            if ev.filename and Path(ev.filename).suffix.lower() in _ONE_SAMPLE_FILE_EXTENSIONS
        }
        if image_files:
            schema.num_samples_per_file = ParameterEstimate(
                value=1, confidence=Confidence.HIGH,
                source=f"one sample per image file ({len(image_files)} files)"
            )
            return

        # Primary: count reads per file when filenames are available
        reads_per_file: dict[str, int] = defaultdict(int)

        for ev in reads:
            if ev.filename:
                reads_per_file[ev.filename] += 1

        if reads_per_file:
            counts = list(reads_per_file.values())
            median_count = int(statistics.median(counts))
            n = len(counts)
            schema.num_samples_per_file = ParameterEstimate(
                value=median_count, confidence=_confidence_from_count(n),
                source=f"median reads per file across {n} files"
            )
            return

        # Fallback for preload traces (read() has no filename): estimate from
        # total reads ÷ unique files opened in data_roots.
        if opens and schema.num_files_train and len(reads) > 0:
            n_files = schema.num_files_train.value
            if n_files > 0:
                # total reads / files_seen gives reads-per-file per epoch
                n_epochs = schema.epochs.value if schema.epochs else 1
                per_file = max(1, round(len(reads) / max(n_files, 1) / n_epochs))
                schema.num_samples_per_file = ParameterEstimate(
                    value=per_file,
                    confidence=Confidence.LOW,
                    source=f"estimated: {len(reads)} reads / {n_files} files / {n_epochs} epochs"
                )

    def _extract_batch_and_threads(self, schema: DLIOSchema, reads: list[TraceEvent],
                                    app_events: list[TraceEvent] | None = None) -> None:
        if len(reads) < 2:
            return

        # Thread count: distinct TIDs among data reads
        tids = {e.tid for e in reads}
        schema.read_threads = ParameterEstimate(
            value=len(tids),
            confidence=Confidence.HIGH if len(reads) > 20 else Confidence.MEDIUM,
            source=f"{len(tids)} distinct TIDs issued read calls"
        )

        # ── Batch size: read directly from dlio_config APP event ──────────────
        # DLTrainingTracer.emit_config() emits a 'dlio_config' event with the
        # exact batch_size from the DataLoader — no inference needed.
        config_events = [e for e in (app_events or []) if e.name == "dlio_config"]
        if config_events:
            ev = config_events[0]
            # PythonIOTracer stores in extra dict; native dftracer uses image_size
            # PythonIOTracer stores in extra; native dftracer stores as image_size
            bs = (ev.extra.get("batch_size")
                  or ev.extra.get("image_size")  # native dftracer Profile field
                  or ev.size)
            if bs and int(bs) > 0:
                schema.batch_size = ParameterEstimate(
                    value=int(bs), confidence=Confidence.HIGH,
                    source="dlio_config APP event (direct from DataLoader)"
                )
                return

        # ── Fallback: estimate from APP batch markers ─────────────────────────
        # Approximate — inflated by DataLoader prefetch (~1-2 extra reads/batch)
        batch_markers = [e for e in (app_events or []) if e.name == "batch"]
        n_epochs = schema.epochs.value if schema.epochs else 1

        if batch_markers and len(reads) >= len(batch_markers):
            batch_size = round(len(reads) / len(batch_markers))
            conf = Confidence.MEDIUM if len(batch_markers) >= 10 else Confidence.LOW
            schema.batch_size = ParameterEstimate(
                value=int(batch_size), confidence=conf,
                source=f"approx: {len(reads)} reads / {len(batch_markers)} batch markers (prefetch may inflate)"
            )
        else:
            # Fallback: burst detection on the merged read timeline
            timestamps = sorted(e.ts for e in reads)
            gaps = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
            if not gaps:
                return
            median_gap = statistics.median(gaps)
            burst_threshold = median_gap * 10
            burst_sizes, current = [], 1
            for g in gaps:
                if g > burst_threshold:
                    burst_sizes.append(current)
                    current = 1
                else:
                    current += 1
            burst_sizes.append(current)

            batch_mode, frac = _mode(burst_sizes)
            n = len(burst_sizes)
            conf = _confidence_from_count(n, 0.0 if frac > 0.8 else 0.5)
            schema.batch_size = ParameterEstimate(
                value=int(batch_mode), confidence=conf,
                source=f"modal burst size={batch_mode} ({frac*100:.0f}% of {n} bursts)"
            )

        if schema.batch_size and (app_events or len(reads) > 20):
            schema.prefetch_size = ParameterEstimate(
                value=2, confidence=Confidence.LOW,
                source="default estimate; overlap analysis requires epoch markers"
            )

    def _extract_computation_time(self, schema: DLIOSchema, reads: list[TraceEvent]) -> None:
        if not schema.batch_size or len(reads) < 4:
            return
        batch_size = schema.batch_size.value
        if batch_size == 0:
            return

        timestamps = sorted(e.ts for e in reads)
        gaps = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
        median_gap = statistics.median(gaps)
        burst_threshold = median_gap * 10

        # Collect inter-burst gaps (= computation time)
        compute_gaps_us = []
        i = 0
        in_burst = 0
        for j, g in enumerate(gaps):
            in_burst += 1
            if g > burst_threshold:
                compute_gaps_us.append(g)
                in_burst = 0

        if len(compute_gaps_us) < 2:
            return
        mean_us = statistics.mean(compute_gaps_us)
        stdev_us = statistics.stdev(compute_gaps_us) if len(compute_gaps_us) > 1 else 0
        cv = stdev_us / mean_us if mean_us > 0 else 0
        conf = _confidence_from_count(len(compute_gaps_us), cv)
        schema.computation_time_mean = ParameterEstimate(
            value=round(mean_us / 1e6, 4), confidence=conf,
            source=f"mean of {len(compute_gaps_us)} inter-burst gaps"
        )
        schema.computation_time_stdev = ParameterEstimate(
            value=round(stdev_us / 1e6, 4), confidence=conf,
            source=f"stdev of inter-burst gaps (cv={cv:.2f})"
        )

    def _extract_shuffle(self, schema: DLIOSchema, opens: list[TraceEvent], reads: list[TraceEvent]) -> None:
        # File shuffle: check if open order differs from sorted filename order
        opened_files = [ev.filename for ev in opens if ev.filename and Path(ev.filename).suffix.lower() in _EXT_MAP]
        # Repeated epochs must not make sequential input look shuffled merely
        # because all opens are compared against one globally sorted list.
        first_open_order = list(dict.fromkeys(opened_files))
        if len(first_open_order) >= 3:
            sorted_files = sorted(first_open_order)
            diffs = sum(1 for a, b in zip(first_open_order, sorted_files) if a != b)
            shuffled = diffs / len(first_open_order) > 0.3
            schema.file_shuffle = ParameterEstimate(
                value="seed" if shuffled else "off",
                confidence=Confidence.MEDIUM,
                source=f"{diffs}/{len(first_open_order)} files opened out of sorted order"
            )

        # Sample shuffle: check if read offsets within a single file are non-monotonic
        by_file: dict[str, list] = defaultdict(list)
        for ev in reads:
            if ev.filename:
                by_file[ev.filename].append(ev.ts)
        # Use read timestamps as proxy for offset ordering (dftracer may not expose offset)
        # Heuristic: if same file is read by multiple TIDs interleaved, sample shuffle likely
        multi_tid_files = sum(
            1 for f, ts_list in by_file.items()
            if len({e.tid for e in reads if e.filename == f}) > 1
        )
        if multi_tid_files > 0:
            schema.sample_shuffle = ParameterEstimate(
                value="seed",
                confidence=Confidence.LOW,
                source=f"{multi_tid_files} files read by multiple threads (shuffle inferred)"
            )
        else:
            schema.sample_shuffle = ParameterEstimate(
                value="off", confidence=Confidence.LOW,
                source="single-thread reads per file (shuffle status uncertain)"
            )

    def _extract_framework(self, schema: DLIOSchema, opens: list[TraceEvent], apps: list[TraceEvent]) -> None:
        # Check app-level event names
        app_names = " ".join(e.name for e in apps).lower()
        if "torch" in app_names or "pytorch" in app_names:
            schema.framework = ParameterEstimate("pytorch", Confidence.HIGH, "app event names")
            return
        if "tensorflow" in app_names or "tf." in app_names:
            schema.framework = ParameterEstimate("tensorflow", Confidence.HIGH, "app event names")
            return
        # Fall back to open filenames (site-packages paths)
        all_fnames = " ".join(ev.filename or "" for ev in opens).lower()
        if "torch" in all_fnames:
            schema.framework = ParameterEstimate("pytorch", Confidence.MEDIUM, "torch in opened paths")
        elif "tensorflow" in all_fnames:
            schema.framework = ParameterEstimate("tensorflow", Confidence.MEDIUM, "tensorflow in opened paths")
        else:
            schema.framework = ParameterEstimate("pytorch", Confidence.LOW, "default (not detected)")

    def _extract_epochs(self, schema: DLIOSchema, apps: list[TraceEvent], opens: list[TraceEvent]) -> None:
        epoch_events = [e for e in apps if "epoch" in e.name.lower()]
        if epoch_events:
            n_epochs = len({e.extra.get("epoch", i) for i, e in enumerate(epoch_events)})
            schema.epochs = ParameterEstimate(n_epochs, Confidence.HIGH, "epoch app markers")
        else:
            # Heuristic: count how many times the same file set is re-opened
            data_files = [ev.filename for ev in opens if ev.filename and Path(ev.filename).suffix.lower() in _EXT_MAP]
            if data_files:
                file_counts = Counter(data_files)
                max_repeats = max(file_counts.values())
                schema.epochs = ParameterEstimate(
                    max_repeats, Confidence.LOW,
                    f"max re-open count per file={max_repeats} (heuristic)"
                )

    def _extract_checkpoint(self, schema: DLIOSchema, writes: list[TraceEvent], apps: list[TraceEvent]) -> None:
        ckpt_app = [e for e in apps if "checkpoint" in e.name.lower() or "save" in e.name.lower()]
        if ckpt_app:
            schema.do_checkpoint = ParameterEstimate(True, Confidence.HIGH, "checkpoint app markers")
        elif writes:
            schema.do_checkpoint = ParameterEstimate(
                True, Confidence.MEDIUM,
                f"{len(writes)} write events outside data roots"
            )
        else:
            schema.do_checkpoint = ParameterEstimate(False, Confidence.MEDIUM, "no write events detected")
