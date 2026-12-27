"""Read each numeric shard once. Count missing/invalid frame slots before scoring."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .audit import Audit, COLUMNS, VECTORS, finite, natural, normalize_vectors, vector_type_matches
from .trajectory import outside_interval, _vector

FIELDS = [*COLUMNS, "task_index"]


def manifest(root, tolerance):
    audit = Audit(Path(root), tolerance)
    audit.read_manifest()
    if audit.errors:
        raise ValueError(f"ambiguous episode manifest: {dict(audit.rules)}; run check first")
    meta = {}
    for file in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(file) as pf:
            for row in pf.read(
                columns=[k for k in pf.schema_arrow.names if not k.startswith("stats/")]
            ).to_pylist():
                meta[row["episode_index"]] = row
    return audit.info, meta, {ep: loc[3] for ep, loc in audit.episodes.items()}


def _schema_error(schema, info):
    if not set(FIELDS) <= set(schema.names):
        return "A required numeric column is missing"
    for k in ("index", "frame_index", "episode_index", "task_index", "timestamp"):
        kind = schema.field(k).type
        if not (pa.types.is_floating(kind) if k == "timestamp" else pa.types.is_integer(kind)):
            return f"{k} has the wrong column type"
    for k in VECTORS:
        if not vector_type_matches(schema.field(k).type, info["features"][k]):
            return f"{k} has an array type inconsistent with the metadata"
    return None


def read_shards(root, info, files, selected):
    groups = defaultdict(list)
    for ep in selected:
        groups[files[ep]].append(ep)
    for file, ids in groups.items():
        rows = {ep: [] for ep in ids}
        error = None
        try:
            with pq.ParquetFile(root / file) as pf:
                error = _schema_error(pf.schema_arrow, info)
                if not error:
                    previous_ep = -1
                    for batch in pf.iter_batches(batch_size=4096, columns=FIELDS):
                        for row in batch.to_pylist():
                            ep = row["episode_index"]
                            if not natural(ep) or files.get(ep) != file:
                                error = "Shard contains an unknown or misplaced episode"
                            else:
                                if ep < previous_ep:
                                    error = "Episodes in this shard are interleaved or out of order"
                                previous_ep = ep
                                if ep in rows:
                                    normalize_vectors(row, info)
                                    rows[ep].append(row)
        except (OSError, ValueError, pa.ArrowInvalid) as exc:
            error = f"Cannot read numeric shard {file} ({type(exc).__name__})"
        for ep, data in rows.items():
            yield ep, data, error


def inspect_rows(rows, info, meta, tolerance, error=None):
    """A slot counts at most once. Surplus/duplicate rows also incur an extra-row cost."""
    n, start = meta["length"], meta["dataset_from_index"]
    dense, times = [None] * n, [None] * n
    reasons, examples, seen = Counter(), defaultdict(list), set()
    extra, prev = 0, -1
    duplicates = set()

    def mark(name, i):
        reasons[name] += 1
        if len(examples[name]) < 5:
            examples[name].append(i)

    for row in rows:
        i = row["frame_index"]
        if not natural(i) or i >= n:
            extra += 1
            mark("out_of_bounds", i if natural(i) else None)
            continue
        if i in seen:
            duplicates.add(i)
            extra += 1
            mark("duplicate", i)
            continue
        seen.add(i)
        problems = []
        if i < prev:
            problems.append("order")
        prev = i
        if not natural(row["index"]) or row["index"] != start + i:
            problems.append("index")
        if not natural(row["task_index"]) or (
            "total_tasks" in info and row["task_index"] >= info["total_tasks"]
        ):
            problems.append("task")
        t = row["timestamp"]
        if not finite(t) or t < 0:
            problems.append("timestamp")
        else:
            times[i] = t
        for key in VECTORS:
            if _vector(row[key], info["features"][key]["shape"][0]) is None:
                problems.append(key)
        for problem in problems:
            mark(problem, i)
        if not problems:
            dense[i] = row
    for i in duplicates:
        dense[i] = times[i] = None
    for i in range(n):
        if i not in seen:
            mark("missing", i)
    intervals = jitter = 0
    prev_t = None
    for i, t in enumerate(times):
        if t is None:
            continue
        if prev_t is not None and t <= prev_t:
            dense[i] = times[i] = None
            mark("time_order", i)
            continue
        prev_t = t
        if i and times[i - 1] is not None:
            intervals += 1
            if outside_interval(t - times[i - 1], 1 / info["fps"], tolerance):
                jitter += 1
                mark("jitter", i)
    invalid = sum(row is None for row in dense)
    fp = None
    if not (invalid or extra or error or jitter):
        # Task, relative clock, all positions and commands. File IDs and global offsets are ignored.
        identity = [
            [r["task_index"], r["timestamp"], r["observation.state"], r["action"]] for r in dense
        ]
        fp = hashlib.sha256(
            json.dumps(identity, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest()
    audit = dict(
        expected=n,
        received=len(rows),
        invalid=invalid,
        extra=extra,
        intervals=intervals,
        jitter=jitter,
        issues=dict(reasons),
        examples=dict(examples),
        error=error,
    )
    return dense, times, fp, audit
