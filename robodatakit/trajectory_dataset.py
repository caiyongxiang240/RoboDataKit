"""Publish and independently reopen a versioned training set of closed-loop decisions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .batch_store import digest
from .clean_tables import MANIFEST, MAP, pool, save_json
from .conversion import _compare
from .conversion_model import Dataset, validate
from .convert_lerobot import read_lerobot, write_lerobot
from .scenario_async import verify_latency
from .scenario_sensor import motion_csv
from .trajectory_alignment import FRONT, align_trajectories, alignment_counts
from .trajectory_split import split_sources, validate_splits
from .trajectory_windows import history_overlap, iter_windows, validate_windows, window_rows

FORMAT = "robodatakit.trajectories/1"
SIDECAR = Path("robodatakit") / "trajectories"


@dataclass(frozen=True)
class TrainingSet:
    """Reuse the verified dataset for repeated passes over either partition."""

    dataset: Dataset
    summary: dict
    train_stats: dict
    _windows: list
    _shape: dict

    def samples(self, split="train"):
        return iter_windows(self.dataset, self._windows, split=split, **self._shape)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sources(plan):
    spec = _json(plan)
    if not isinstance(spec, dict) or set(spec) != {"sources"} or not isinstance(spec["sources"], list):
        raise ValueError("expected a JSON object with a sources list")
    traces, sessions, motions = [], [], {}
    for row in spec["sources"]:
        if not isinstance(row, dict) or "trace" not in row or set(row) - {"trace", "motion", "session"}:
            raise ValueError("each source needs a trace and optional motion and session")
        trace = _json(plan.parent / row["trace"])
        motion = motion_csv(plan.parent / row["motion"]) if "motion" in row else None
        verify_latency(trace, motion=motion)
        if motion is not None:
            motions[trace["motion_sha256"]] = motion
        traces.append(trace)
        sessions.append(row.get("session"))
    return traces, sessions, motions


def _training_stats(root, records):
    """Pool each distinct training frame once, irrespective of overlap between windows."""
    episodes = pq.read_table(root / MANIFEST).to_pylist()
    result = {}
    for key in ("observation.state", "action", FRONT):
        stats = [
            {s: row[f"stats/{key}/{s}"] for s in ("count", "mean", "std", "min", "max")}
            for row, record in zip(episodes, records)
            if record["split"] == "train"
        ]
        result[key] = pool(stats)
    return result


def _summary(traces, records, version):
    groups = {}
    for split in ("train", "validation"):
        indices = [i for i, r in enumerate(records) if r["split"] == split]
        rows = [d for i in indices for d in traces[i]["decisions"]]
        groups[split] = dict(
            groups=len({records[i]["group_id"] for i in indices}),
            episodes=len(indices),
            windows=len(rows),
            actions=dict(sorted(Counter(d["action"] for d in rows).items())),
        )
    return dict(
        version=version,
        episodes=len(traces),
        windows=sum(len(t["decisions"]) for t in traces),
        splits=groups,
        alignment=alignment_counts(traces),
        commands=dict(sorted(Counter(d["status"] for t in traces for d in t["decisions"]).items())),
    )


def _save(root, traces, records, motions, partition, shape):
    data, frames = align_trajectories(traces, records)
    validate(data)
    windows = window_rows([len(ep.time) for ep in data.episodes], **shape)
    write_lerobot(root, data)
    folder = root / SIDECAR
    folder.mkdir()
    pq.write_table(frames, folder / "frames.parquet")
    pq.write_table(pa.Table.from_pylist(windows), folder / "windows.parquet")
    save_json(folder / "train_stats.json", _training_stats(root, records))
    for i, trace in enumerate(traces):
        raw = json.dumps(trace, allow_nan=False, separators=(",", ":")).encode()
        (folder / f"{i:06d}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
        motion = motions.get(trace["motion_sha256"])
        if motion is not None:
            np.save(folder / f"{i:06d}.npy", motion, allow_pickle=False)
    manifest = dict(format=FORMAT, partition=partition, shape=shape, sources=records)
    save_json(folder / "manifest.json", dict(manifest, version=digest(manifest)))


def build_trajectories(plan, output, *, history=4, horizon=6, validation_fraction=0.25, seed=25):
    """Verify source replays, group episodes, export, then publish only after a full readback."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    traces, sessions, motions = _sources(Path(plan))
    partition = dict(validation_fraction=validation_fraction, seed=seed)
    records = split_sources(traces, sessions, **partition)
    order = sorted(range(len(traces)), key=lambda i: records[i]["split"])
    shape = dict(history=history, horizon=horizon)
    with TemporaryDirectory(dir=output.parent, prefix=".robodatakit-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        _save(stage, [traces[i] for i in order], [records[i] for i in order], motions, partition, shape)
        summary = open_trajectories(stage).summary
        stage.rename(output)
    return summary


def _replay(folder, records):
    traces = []
    for i, record in enumerate(records):
        try:
            raw = gzip.decompress((folder / f"{i:06d}.json.gz").read_bytes())
        except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
            raise ValueError(f"episode {i} has a damaged source trace") from exc
        trace = json.loads(raw)
        if digest(trace) != record["source_id"]:
            raise ValueError(f"episode {i} does not match its source digest")
        motion = None
        if trace["motion_sha256"] is not None:
            motion = np.load(folder / f"{i:06d}.npy", allow_pickle=False)
        verify_latency(trace, motion=motion)
        traces.append(trace)
    return traces


def open_trajectories(root, *, version=None):
    """Check the source identities, causal decisions, splits, windows and every training value."""
    root = Path(root)
    folder = root / SIDECAR
    manifest = _json(folder / "manifest.json")
    if not isinstance(manifest, dict) or set(manifest) != {
        "version",
        "format",
        "shape",
        "partition",
        "sources",
    }:
        raise ValueError("invalid trajectory manifest")
    current = manifest.pop("version")
    if manifest["format"] != FORMAT or digest(manifest) != current or version not in (None, current):
        raise ValueError("trajectory version mismatch")
    records, shape = manifest["sources"], manifest["shape"]
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("expected a list of trajectory sources")
    traces = _replay(folder, records)
    validate_splits(traces, records, **manifest["partition"])
    if [r["split"] for r in records] != sorted(r["split"] for r in records):
        raise ValueError("training episodes must precede validation episodes")
    expected, frames = align_trajectories(traces, records)
    if not frames.equals(pq.read_table(folder / "frames.parquet")):
        raise ValueError("frame lineage or sensor timing differs from replay")
    windows = pq.read_table(folder / "windows.parquet").to_pylist()
    validate_windows(windows, [len(t["decisions"]) for t in traces], **shape)
    dataset = read_lerobot(root)
    _compare(expected, dataset, {})
    lineage = pq.read_table(root / MAP)
    for field, source in (("source_index", "index"), ("source_task_index", "task_index")):
        if not lineage[field].equals(lineage[source]):
            raise ValueError(f"invalid trajectory {field}")
    stats = _training_stats(root, records)
    stored = _json(folder / "train_stats.json")
    for field, values in stats.items():
        for name, value in values.items():
            actual = stored[field][name]
            if np.shape(value) != np.shape(actual) or not np.allclose(
                value, actual, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(f"incorrect training statistics for {field}/{name}")
    summary = _summary(traces, records, current)
    summary["matching_validation_histories"] = history_overlap(dataset, history=shape["history"])
    return TrainingSet(dataset, summary, stats, windows, shape)
