"""Small streaming validator. Keep only episode metadata and bounded examples."""

import json
import math
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .trajectory import TrajectoryMonitor, outside_interval

VECTORS = ("action", "observation.state")
COLUMNS = ("index", "episode_index", "frame_index", "timestamp", *VECTORS)
EPISODE = (
    "episode_index",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
    "length",
)
LAYOUT = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def natural(x):
    return type(x) is int and x >= 0


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector_type_matches(typ, feature):
    """LeRobot stores one-channel vectors as scalars. Older files also use lists."""
    dtype = pa.type_for_alias(feature["dtype"])
    if pa.types.is_list(typ) or pa.types.is_fixed_size_list(typ) or pa.types.is_large_list(typ):
        return typ.value_type == dtype
    return feature["shape"] == [1] and typ == dtype


def normalize_vectors(row, info):
    """Restore the channel axis of scalar state or action cells in a decoded row."""
    for key in VECTORS:
        if isinstance(row[key], float) and info["features"][key]["shape"] == [1]:
            row[key] = [row[key]]


def load_info(root):
    obj = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("codebase_version") != "v3.0":
        raise ValueError("expected LeRobot v3.0 in meta/info.json")
    if obj.get("data_path") != LAYOUT:
        raise ValueError(f"only the default layout is supported: {LAYOUT}")
    if not finite(obj.get("fps")) or obj["fps"] <= 0:
        raise ValueError("fps must be positive")
    for field in ("total_frames", "total_episodes"):
        if not natural(obj.get(field)) or not obj[field]:
            raise ValueError(f"{field} must be a positive integer")
    features = obj.get("features")
    for name in VECTORS:
        feature = features.get(name) if isinstance(features, dict) else None
        if not isinstance(feature, dict) or feature.get("dtype") not in ("float32", "float64"):
            raise ValueError(f"{name} must be declared as float32 or float64")
        shape = feature.get("shape")
        if not isinstance(shape, list) or len(shape) != 1 or not natural(shape[0]) or not shape[0]:
            raise ValueError(f"{name} must have a one-dimensional positive shape")
    return obj


class Audit:
    def __init__(self, root, tolerance, trajectory=None):
        self.root = root
        self.info = load_info(root)
        self.tolerance = tolerance
        self.episodes = {}
        self.seen = Counter()
        self.rules = Counter()
        self.examples = []
        self.rows = self.errors = self.warnings = 0
        self.motion = (
            TrajectoryMonitor(trajectory, self.info, tolerance, self.flag)
            if trajectory is not None
            else None
        )

    def flag(self, rule, detail, *, warn=False, **location):
        self.rules[rule] += 1
        self.errors += int(not warn)
        self.warnings += int(warn)
        if self.rules[rule] <= 10:
            self.examples.append(
                dict(rule=rule, severity="warning" if warn else "error", detail=detail, **location)
            )

    def read_manifest(self):
        sources = sorted((self.root / "meta/episodes").glob("chunk-*/file-*.parquet"))
        if not sources:
            raise ValueError("no meta/episodes/chunk-*/file-*.parquet found")
        for src in sources:
            with pq.ParquetFile(src) as pf:
                missing = set(EPISODE) - set(pf.schema_arrow.names)
                if missing:
                    raise ValueError(f"{src.name}: missing episode columns {sorted(missing)}")
                for row in pf.read(columns=list(EPISODE)).to_pylist():
                    if not all(natural(row[k]) for k in EPISODE):
                        raise ValueError(f"{src.name}: invalid episode metadata {row}")
                    ep, chunk, file_id, start, stop, length = (row[k] for k in EPISODE)
                    loc = dict(file=src.relative_to(self.root).as_posix(), episode=ep)
                    if ep in self.episodes:
                        self.flag("duplicate_episode", "repeated manifest ID", **loc)
                        continue
                    if not length or stop - start != length:
                        self.flag("invalid_span", f"[{start}, {stop}) length={length}", **loc)
                    relative = LAYOUT.format(chunk_index=chunk, file_index=file_id)
                    self.episodes[ep] = (start, stop, length, relative)
        if len(self.episodes) != self.info["total_episodes"]:
            self.flag(
                "episode_count", f"metadata={self.info['total_episodes']} manifest={len(self.episodes)}"
            )
        end = 0
        for n, (ep, (start, stop, _, path)) in enumerate(sorted(self.episodes.items())):
            if n != ep:
                self.flag("episode_order", f"expected episode ID {n}", episode=ep, file=path)
            if start != end:
                self.flag("span_gap_or_overlap", f"start={start}, expected={end}", episode=ep, file=path)
            end = stop
        if end != self.info["total_frames"]:
            self.flag("manifest_end", f"stop={end}, total_frames={self.info['total_frames']}")

    def vectors(self, row, loc):
        normalize_vectors(row, self.info)
        for name in VECTORS:
            expected = self.info["features"][name]["shape"][0]
            vector = row[name]
            if not isinstance(vector, list) or len(vector) != expected:
                actual = len(vector) if isinstance(vector, list) else "null or non-vector"
                self.flag("vector_shape", f"expected={expected}, actual={actual}", field=name, **loc)
            elif any(not finite(x) for x in vector):
                bad = [i for i, x in enumerate(vector) if not finite(x)]
                self.flag("non_finite", f"invalid components {bad}", field=name, **loc)

    def scan_file(self, path):
        interval = 1 / self.info["fps"]
        previous = None
        row_number = 0
        with pq.ParquetFile(self.root / path) as pf:
            schema = pf.schema_arrow
            missing = set(COLUMNS) - set(schema.names)
            if missing:
                self.flag("missing_column", str(sorted(missing)), file=path)
                return
            for name in VECTORS:
                typ = schema.field(name).type
                feature = self.info["features"][name]
                if not vector_type_matches(typ, feature):
                    self.flag(
                        "vector_type",
                        f"expected {feature['dtype']} vector, found {typ}",
                        field=name,
                        file=path,
                    )
            for batch in pf.iter_batches(batch_size=4096, columns=list(COLUMNS)):
                for row in batch.to_pylist():
                    loc = dict(file=path, row=row_number)
                    row_number += 1
                    self.rows += 1
                    ep, frame, t = row["episode_index"], row["frame_index"], row["timestamp"]
                    if not natural(ep) or ep not in self.episodes:
                        self.flag("unknown_episode", f"episode_index={ep}", **loc)
                        previous = None
                        if self.motion:
                            self.motion.reset()
                        continue
                    loc["episode"] = ep
                    if natural(frame):
                        loc["frame"] = frame
                    start, stop, _, expected_file = self.episodes[ep]
                    if path != expected_file:
                        self.flag("wrong_shard", f"expected {expected_file}", **loc)
                    self.seen[ep] += 1
                    same = previous is not None and previous[0] == ep
                    if not same and self.seen[ep] > 1:
                        self.flag("split_episode", "non-contiguous episode", **loc)
                    expected_frame = (
                        previous[1] + 1 if same and natural(previous[1]) else self.seen[ep] - 1
                    )
                    if not natural(frame) or frame != expected_frame:
                        self.flag("frame_sequence", f"expected={expected_frame}, got={frame}", **loc)
                    idx = row["index"]
                    bad_index = (
                        not natural(idx)
                        or not start <= idx < stop
                        or (natural(frame) and idx != start + frame)
                    )
                    if bad_index:
                        self.flag("global_index", f"index={idx}, span=[{start}, {stop})", **loc)
                    if not finite(t) or t < 0:
                        self.flag("invalid_time", f"timestamp={t}", **loc)
                    elif same and finite(previous[2]) and previous[2] >= 0:
                        delta = t - previous[2]
                        if delta <= 0:
                            self.flag("time_order", f"delta={delta:.7g}s", **loc)
                        elif outside_interval(delta, interval, self.tolerance):
                            self.flag(
                                "time_interval",
                                f"delta={delta:.7g}s, nominal={interval:.7g}s",
                                warn=True,
                                **loc,
                            )
                    self.vectors(row, loc)
                    if self.motion:
                        if bad_index or not natural(frame) or path != expected_file:
                            self.motion.reset()
                        else:
                            self.motion.push(row, loc)
                    previous = (ep, frame, t)
        if self.motion:
            self.motion.reset()  # End of file, not end of a 4096-row batch.

    def run(self):
        self.read_manifest()
        expected = {v[3] for v in self.episodes.values()}
        files = {
            p.relative_to(self.root).as_posix()
            for p in (self.root / "data").glob("chunk-*/file-*.parquet")
        }
        for path in sorted(expected - files):
            self.flag("missing_shard", "referenced file absent", file=path)
        for path in sorted(files):
            if path not in expected:
                self.flag("extra_shard", "not referenced by manifest", file=path)
            self.scan_file(path)
        for ep, (_, _, length, path) in sorted(self.episodes.items()):
            if self.seen[ep] != length:
                self.flag(
                    "episode_length", f"read={self.seen[ep]}, expected={length}", episode=ep, file=path
                )
        if self.rows != self.info["total_frames"]:
            self.flag("frame_count", f"read={self.rows}, expected={self.info['total_frames']}")
        report = dict(
            status="FAIL" if self.errors else "WARN" if self.warnings else "PASS",
            format=self.info["codebase_version"],
            fps=self.info["fps"],
            interval_tolerance=self.tolerance,
            episodes_seen=len(self.seen),
            rows_read=self.rows,
            errors=self.errors,
            warnings=self.warnings,
            counts=dict(sorted(self.rules.items())),
            examples=self.examples,
            max_examples_per_rule=10,
            scope="metadata and numeric frame tables",
            unchecked=["video", "cross_modal_sync", "task_labels", "physical_plausibility"],
        )
        if self.motion:
            report["trajectory"] = self.motion.summary()
        return report


def check(root, *, tolerance=0.2, trajectory=None):
    """Return a report. trajectory=None keeps v0.1; {} collects raw motion statistics."""
    if not finite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be between 0 and 1")
    return Audit(Path(root), tolerance, trajectory).run()
