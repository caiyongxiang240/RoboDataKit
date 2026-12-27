"""Rebuild standard LeRobot v3 numeric tables, task vocabulary, splits and statistics."""

from copy import deepcopy
import json
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .audit import COLUMNS, EPISODE, LAYOUT, finite, natural, vector_type_matches
from .replay import VIDEO_LAYOUT

DATA = LAYOUT.format(chunk_index=0, file_index=0)
MANIFEST = "meta/episodes/chunk-000/file-000.parquet"
TASKS = "meta/tasks.parquet"
MAP = "robodatakit/lineage.parquet"
REPORT = "robodatakit/report.json"


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def source_meta(root, info, *, allow_table_only=False):
    keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    if (keys and info.get("video_path") != VIDEO_LAYOUT) or not float(info["fps"]).is_integer():
        raise ValueError("expected standard video layout and integer dataset fps")
    if (not keys and not allow_table_only) or any(
        not k or "/" in k or "\\" in k or k in (".", "..") for k in keys
    ):
        raise ValueError("expected valid camera names")
    # Avoid carrying stale transition labels or embedded media into cropped demonstrations.
    fields = set(info["features"]) - set(keys)
    if fields != set(COLUMNS) | {"task_index"}:
        raise ValueError(
            "expected standard state/action, frame, episode, time, index and task "
            "columns. Extra features (e.g. next.done) need a specific cut policy."
        )
    manifest = {}
    for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(path) as pf:
            rows = pf.read(
                columns=[k for k in pf.schema_arrow.names if not k.startswith("stats/")]
            ).to_pylist()
        for row in rows:
            if not all(natural(row.get(k)) for k in EPISODE):
                raise ValueError("invalid episode manifest row")
            ep = row["episode_index"]
            if ep in manifest or not row["length"]:
                raise ValueError(f"duplicate or empty episode {ep}")
            manifest[ep] = row
    if sorted(manifest) != list(range(info["total_episodes"])):
        raise ValueError("non-contiguous episode IDs in manifest")
    end = 0
    for ep in sorted(manifest):
        row = manifest[ep]
        if row["dataset_from_index"] != end or row["dataset_to_index"] != end + row["length"]:
            raise ValueError(f"episode {ep}: inconsistent source span")
        end += row["length"]
    if end != info["total_frames"]:
        raise ValueError("source manifest disagrees with total_frames")
    return keys, manifest


def source_tasks(root):
    """v0.3 fixtures can lack tasks.parquet. Only infer an unambiguous one-task mapping."""
    if not (root / TASKS).exists():
        return {}
    import pandas as pd

    df = pd.read_parquet(root / TASKS)
    if "task_index" not in df or df.task_index.duplicated().any():
        raise ValueError("missing or duplicate task_index")
    labels = df["task"] if "task" in df else df.index
    result = dict(zip(df.task_index.tolist(), labels))
    if any(not natural(k) or not isinstance(v, str) or not v.strip() for k, v in result.items()) or len(
        set(result.values())
    ) != len(result):
        raise ValueError("ambiguous source task dictionary")
    return result


def read_episode(root, info, meta, tasks, *, infer_names=False):
    path = LAYOUT.format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
    ep, length = meta["episode_index"], meta["length"]
    table = pq.read_table(root / path, filters=[("episode_index", "=", ep)]).replace_schema_metadata()
    if set(table.column_names) != set(COLUMNS) | {"task_index"}:
        raise ValueError(f"{path}: unexpected or missing numeric columns")
    if (
        table.num_rows != length
        or table["frame_index"].to_pylist() != list(range(length))
        or table["index"].to_pylist()
        != list(range(meta["dataset_from_index"], meta["dataset_to_index"]))
    ):
        raise ValueError(f"episode {ep}: source rows must be complete, ordered and dense")
    for field in table.schema:
        dtype = pa.type_for_alias(info["features"][field.name]["dtype"])
        typ = field.type
        if field.name in ("observation.state", "action"):
            if not vector_type_matches(typ, info["features"][field.name]):
                raise ValueError(f"{field.name}: expected {dtype} vector column")
            continue
        elif field.name != "timestamp" and typ != pa.int64():
            raise ValueError(f"{field.name}: expected int64")
        elif field.name == "timestamp" and not pa.types.is_floating(typ):
            raise ValueError("timestamp must be floating point")
        if typ != dtype:
            raise ValueError(f"dtype mismatch for {field.name}")
    ids = set(table["task_index"].to_pylist())
    names = meta.get("tasks")
    if infer_names and names is None and all(natural(i) for i in ids):
        if not (root / TASKS).exists():
            for i in ids:
                tasks.setdefault(i, f"Task {i}")
        names = [tasks[i] for i in ids if i in tasks]
    if (
        not ids
        or not all(natural(k) for k in ids)
        or not isinstance(names, list)
        or not all(isinstance(s, str) and s.strip() for s in names)
    ):
        raise ValueError(f"episode {ep}: missing task metadata")
    if not (root / TASKS).exists() and len(ids) == len(names) == 1:
        tasks.setdefault(next(iter(ids)), names[0])
    if not ids <= tasks.keys() or {tasks[i] for i in ids} != set(names):
        raise ValueError(f"episode {ep}: missing or inconsistent task dictionary")
    return table


def remap_splits(info, segments):
    """Keep both children of a cut in the same original split."""
    count = info["total_episodes"]
    splits = info.get("splits") or {"train": f"0:{count}"}
    result, seen = {}, set()
    for label, spec in splits.items():
        if not isinstance(spec, str) or not re.fullmatch(r"\d+:\d+", spec):
            raise ValueError(f"unsupported split {spec!r}, expected 'start:stop'")
        lo, hi = map(int, spec.split(":"))
        if not 0 <= lo <= hi <= count:
            raise ValueError("invalid source split")
        selected = [i for i, s in enumerate(segments) if lo <= s["source_episode"] < hi]
        if selected and selected[-1] - selected[0] + 1 != len(selected):
            raise ValueError("cannot encode interleaved output splits as a single interval")
        if seen.intersection(selected):
            raise ValueError("output episodes belong to overlapping splits")
        seen.update(selected)
        if selected:
            result[label] = f"{selected[0]}:{selected[-1] + 1}"
    if len(seen) != len(segments):
        raise ValueError("a retained episode is missing from source splits")
    return result


def make_piece(table, meta, lo, hi, number, offset, fps, tasks, vocab, features):
    """Keep observations and actions unchanged. Rebuild the clocks and task IDs."""
    part = table.slice(lo, hi - lo)
    n = len(part)
    times = part["timestamp"].to_pylist()
    # Do not pretend that a long gap or an irregular acquisition is regular CFR.
    if (
        any(not finite(t) or t < 0 for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
        or any(abs((t - times[0]) - i / fps) > min(0.001, 0.05 / fps) for i, t in enumerate(times))
    ):
        raise ValueError("irregular local clock inside a retained segment; review before resampling")
    for key in ("observation.state", "action"):
        values = np.asarray(part[key].to_pylist(), dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.shape != (n, features[key]["shape"][0]) or not np.isfinite(values).all():
            raise ValueError(f"invalid {key} in a retained segment")
    task_ids = part["task_index"].to_pylist()
    labels = [tasks[t] for t in task_ids]
    local = np.arange(n, dtype=np.int64)
    columns = {
        "index": local + offset,
        "episode_index": np.full(n, number, np.int64),
        "frame_index": local,
        "timestamp": local / fps,
        "task_index": [vocab.setdefault(label, len(vocab)) for label in labels],
    }
    for key, vals in columns.items():
        field = part.schema.field(key)
        part = part.set_column(part.schema.get_field_index(key), field, pa.array(vals, type=field.type))
    segment = dict(
        source_episode=meta["episode_index"],
        source_from=lo,
        source_to=hi,
        source_index=meta["dataset_from_index"] + lo,
        episode_index=number,
        dataset_from_index=offset,
        dataset_to_index=offset + n,
        length=n,
    )
    return dict(
        segment=segment,
        table=part,
        meta=meta,
        times=times,
        tasks=list(dict.fromkeys(labels)),
        source_tasks=task_ids,
    )


def numeric_stats(table):
    result = {}
    for key in table.column_names:
        a = np.asarray(table[key].to_pylist(), dtype=np.float64).reshape(len(table), -1)
        result[key] = {
            "min": a.min(0).tolist(),
            "max": a.max(0).tolist(),
            "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(),
            "count": [len(a)],
        }
    return result


def pool(stats):
    """Combine population moments with weights, including between-episode variance."""
    weights = np.array([item["count"][0] for item in stats], dtype=np.float64)
    means = np.array([item["mean"] for item in stats])
    mu = np.average(means, axis=0, weights=weights)
    variances = np.square([item["std"] for item in stats])
    var = np.average(variances + np.square(means - mu), axis=0, weights=weights)
    return {
        "mean": mu.tolist(),
        "std": np.sqrt(var).tolist(),
        "count": [int(weights.sum())],
        "min": np.min([item["min"] for item in stats], axis=0).tolist(),
        "max": np.max([item["max"] for item in stats], axis=0).tolist(),
    }


def write_tables(out, info, pieces, vocab, videos, report):
    """One packed shard per modality. Offsets refer to that shard, not the source."""
    import pandas as pd

    for file in (DATA, MANIFEST, MAP):
        (out / file).parent.mkdir(parents=True, exist_ok=True)
    fps = int(info["fps"])
    output = {k: deepcopy(info[k]) for k in ("codebase_version", "data_path", "video_path", "features")}
    output.update(
        robot_type=info.get("robot_type"),
        fps=fps,
        total_tasks=len(vocab),
        total_frames=report["output_frames"],
        total_episodes=len(pieces),
        chunks_size=info.get("chunks_size", 1000),
        splits=report["splits"],
        data_files_size_in_mb=info.get("data_files_size_in_mb", 100),
        video_files_size_in_mb=info.get("video_files_size_in_mb", 500),
    )
    frames = pa.concat_tables([p["table"] for p in pieces])
    pq.write_table(frames, out / DATA)
    pd.DataFrame({"task_index": list(vocab.values())}, index=list(vocab)).to_parquet(out / TASKS)
    mapping = {
        k: frames[k] for k in ("index", "episode_index", "frame_index", "timestamp", "task_index")
    }
    mapping.update(
        source_episode=[], source_frame=[], source_index=[], source_timestamp=[], source_task_index=[]
    )
    for key, video in videos.items():
        feature = output["features"][key]
        h, w, _ = feature["shape"]
        feature["info"] = {
            "video.height": h,
            "video.width": w,
            "video.channels": 3,
            "video.fps": fps,
            "video.codec": video["codec"],
            "video.pix_fmt": video["pix_fmt"],
            "video.is_depth_map": False,
            "has_audio": False,
        }
        pts, skew = zip(*video["frame_map"])
        mapping[f"{key}/source_pts_s"] = pts
        mapping[f"{key}/skew_ms"] = skew
    manifest, all_stats = [], []
    for i, piece in enumerate(pieces):
        seg = piece["segment"]
        n = seg["length"]
        mapping["source_episode"].extend([seg["source_episode"]] * n)
        mapping["source_frame"].extend(range(seg["source_from"], seg["source_to"]))
        mapping["source_index"].extend(range(seg["source_index"], seg["source_index"] + n))
        mapping["source_timestamp"].extend(piece["times"])
        mapping["source_task_index"].extend(piece["source_tasks"])
        row = {k: seg[k] for k in ("episode_index", "length", "dataset_from_index", "dataset_to_index")}
        row["tasks"] = piece["tasks"]
        for prefix in ("meta/episodes/", "data/"):
            row[prefix + "chunk_index"] = row[prefix + "file_index"] = 0
        stats = numeric_stats(piece["table"])
        for key, video in videos.items():
            prefix = f"videos/{key}/"
            row[prefix + "chunk_index"] = row[prefix + "file_index"] = 0
            row[prefix + "from_timestamp"] = seg["dataset_from_index"] / fps
            row[prefix + "to_timestamp"] = seg["dataset_to_index"] / fps
            stats[key] = video["stats"][i]
        all_stats.append(stats)
        for name, values in stats.items():
            row.update({f"stats/{name}/{k}": v for k, v in values.items()})
        manifest.append(row)
    mapping["output_pts_s"] = np.arange(len(frames)) / fps
    lineage = pa.table(mapping)
    pq.write_table(lineage, out / MAP)
    pq.write_table(pa.Table.from_pylist(manifest), out / MANIFEST)
    global_stats = {key: pool([s[key] for s in all_stats]) for key in output["features"]}
    save_json(out / "meta/stats.json", global_stats)
    save_json(out / "meta/info.json", output)
    if (
        not pq.read_table(out / DATA).equals(frames)
        or pq.read_table(out / MANIFEST).to_pylist() != manifest
        or not pq.read_table(out / MAP).equals(lineage)
        or json.loads((out / "meta/stats.json").read_text(encoding="utf-8")) != global_stats
        or json.loads((out / "meta/info.json").read_text(encoding="utf-8")) != output
        or source_tasks(out) != {v: k for k, v in vocab.items()}
    ):
        raise ValueError("exported tables do not round-trip")
