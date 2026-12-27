"""Translate LeRobot v3 shards to episodes with independent source and playback clocks."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .audit import LAYOUT, check, load_info
from .clean_tables import (
    MANIFEST,
    MAP,
    TASKS,
    numeric_stats,
    pool,
    read_episode,
    save_json,
    source_meta,
    source_tasks,
    write_tables,
)
from .clean_video import _frames, _rgb_stats, _source
from .conversion_events import read_events, write_events
from .conversion_model import Camera, Dataset, Episode
from .replay import EPS, VIDEO_LAYOUT

META = "robodatakit/conversion_meta.json"
VECTORS = {"state": "observation.state", "action": "action"}


def _metadata(info, tasks):
    if sorted(tasks) != list(range(len(tasks))) or info.get("total_tasks", len(tasks)) != len(tasks):
        raise ValueError("expected a dense task vocabulary matching total_tasks")
    return {
        "fps": int(info["fps"]),
        "robot_type": info.get("robot_type"),
        "tasks": [tasks[i] for i in range(len(tasks))],
        "splits": info.get("splits", {"train": f"0:{info['total_episodes']}"}),
        "control_mode": info.get("control_mode"),
        "calibration": info.get("calibration", {}),
        **{
            name: {k: info["features"][key].get(k) for k in ("names", "units")}
            for name, key in VECTORS.items()
        },
    }


def _column(table, name, dtype):
    if name not in table.column_names or table[name].null_count or table[name].type != dtype:
        raise ValueError(f"expected a complete {name} lineage column of type {dtype}")
    return table[name].to_numpy()


def _clocks(table, lineage, fps, converted):
    """Check the playback index before trusting the clocks stored beside it."""
    times = table["timestamp"].to_numpy()
    if lineage is None:
        time = times.astype(np.float64)
        # At 10 Hz the float32 representation of frame 321 falls over 1 µs
        # before its image. Recover the exact grid only for a fully matching clock.
        if times.dtype == np.float32:
            grid = np.arange(len(times)) / fps
            if np.array_equal(times, grid.astype(np.float32)):
                time = grid
        return table["episode_index"][0].as_py(), table["frame_index"].to_numpy(), time, time
    for field in ("index", "episode_index", "frame_index", "timestamp", "task_index"):
        if field not in lineage.column_names or not table[field].equals(lineage[field]):
            raise ValueError(f"lineage disagrees with data column {field}")
    if converted:
        expected = (np.arange(len(table)) / fps).astype(times.dtype)
        pts = _column(lineage, "output_pts_s", pa.float64())
        if not np.array_equal(times, expected) or not np.array_equal(
            pts, table["index"].to_numpy() / fps
        ):
            raise ValueError("LeRobot playback timestamps do not match the frame grid")
    prefix = "origin" if "origin_episode" in lineage.column_names else "source"
    source = _column(lineage, f"{prefix}_episode", pa.int64())
    if not np.all(source == source[0]):
        raise ValueError("one episode refers to multiple source episodes")
    frame = _column(lineage, f"{prefix}_frame", pa.int64())
    time = _column(lineage, "source_timestamp", pa.float64())
    state_time = _column(lineage, "state_time", pa.float64()) if converted else time
    return int(source[0]), frame, time, state_time


def _check_stats(expected, actual, key):
    for name, values in actual.items():
        recorded = np.asarray(expected.get(name), dtype=np.float64)
        if recorded.shape != np.shape(values) or not np.allclose(
            recorded, values, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(f"{key}: inconsistent {name} statistics")


def _read_stats(root, info):
    """Check pooled statistics against the per-episode records in a converted export."""
    rows = pq.read_table(root / MANIFEST).to_pylist()
    if [r["episode_index"] for r in rows] != list(range(info["total_episodes"])):
        raise ValueError("missing or disordered episode statistics")
    summary = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    if set(summary) != set(info["features"]):
        raise ValueError("statistics do not cover the dataset features")
    episodes = []
    for row in rows:
        stats = {}
        for key in summary:
            fields = {s: row.get(f"stats/{key}/{s}") for s in ("mean", "std", "count", "min", "max")}
            if None in fields.values() or fields["count"] != [row["length"]]:
                raise ValueError(f"{key}: incomplete episode statistics")
            stats[key] = fields
        episodes.append(stats)
    for key in summary:
        _check_stats(summary[key], pool([ep[key] for ep in episodes]), key)
    return episodes


def _accumulate(hist, pixels):
    for channel in range(3):
        hist[channel] += np.bincount(pixels[:, :, channel].ravel(), minlength=256)


def _camera(key, feature, clip, time, lineage, fps, stats, last):
    converted = stats is not None
    path, start, stop = clip
    video = feature.get("info") or {}
    shape = tuple(feature.get("shape", ()))
    if len(shape) != 3 or shape[-1] != 3 or video.get("video.is_depth_map") or video.get("has_audio"):
        raise ValueError(f"{key}: expected silent RGB video")
    source = None
    if lineage is not None:
        # Earlier cleaning runs record the source shard PTS. Subtracting the clip's
        # fixed offset puts each image on the same clock as the source command.
        pts = _column(lineage, f"{key}/source_pts_s", pa.float64())
        skew = _column(lineage, f"{key}/skew_ms", pa.float64()) / 1000
        offset = pts - (time + skew)
        if not np.allclose(offset, 0 if converted else offset[0], rtol=0, atol=EPS):
            raise ValueError(f"{key}: camera timestamps disagree with lineage skew")
        source = pts if converted else time + skew
    if converted:
        declared = tuple(video.get(f"video.{k}") for k in ("height", "width", "channels"))
        if video.get("video.fps") != fps or declared != shape:
            raise ValueError(f"{key}: inconsistent video rate or dimensions")
        index = lineage["index"][0].as_py()
        if start != index / fps or stop != (index + len(time)) / fps:
            raise ValueError(f"{key}: invalid video span for converted episode")

    def frames():
        # Decode through EOF on our last clip to catch a trailing image. Ordinary
        # LeRobot shards can contain unrelated images before and after a clip.
        count = 0
        hist = np.zeros((3, 256), dtype=np.int64) if converted else None
        for stamp, frame in _frames(path, start, float("inf") if converted and last else stop):
            if source is not None and (count >= len(time) or abs(stamp - start - count / fps) > EPS):
                raise ValueError(f"{key}: unexpected playback timestamp at frame {count}")
            if (frame.height, frame.width, 3) != shape:
                raise ValueError(f"{key}: decoded image shape disagrees with metadata")
            clock = float(source[count]) if source is not None else max(0.0, stamp - start)
            pixels = frame.to_ndarray(format="rgb24")
            if converted:
                _accumulate(hist, pixels)
            count += 1
            yield clock, pixels
        if source is not None and count != len(time):
            raise ValueError(f"{key}: decoded {count} frames, expected {len(time)}")
        if converted:
            _check_stats(stats, _rgb_stats(hist, count), key)

    return Camera(shape=shape, frames=frames)


def read_lerobot(root: Path) -> Dataset:
    """Load numeric columns eagerly and open each RGB clip only when requested."""
    root = Path(root)
    info = load_info(root)
    keys, manifest = source_meta(root, info, allow_table_only=True)
    report = check(root)
    if report["errors"]:
        raise ValueError(f"invalid LeRobot source: {report['counts']}")
    tasks = source_tasks(root)
    converted = (root / META).exists()
    mapping = pq.read_table(root / MAP) if (root / MAP).exists() else None
    if converted and (mapping is None or not (root / TASKS).is_file()):
        raise ValueError("converted dataset is missing its lineage or task table")
    if mapping is not None:
        if len(mapping) != info["total_frames"] or converted != ("state_time" in mapping.column_names):
            raise ValueError("incomplete conversion metadata or inconsistent lineage length")
    events = read_events(root, info, converted)
    stats = _read_stats(root, info) if converted else None
    episodes, spans = [], defaultdict(list)
    for index, row in sorted(manifest.items()):
        table = read_episode(root, info, row, tasks, infer_names=True)
        lineage = mapping.slice(row["dataset_from_index"], len(table)) if mapping is not None else None
        source, frame, time, state_time = _clocks(table, lineage, info["fps"], converted)
        if converted:
            for key, values in numeric_stats(table).items():
                _check_stats(stats[index][key], values, key)
        cameras = {}
        for key in keys:
            clip = _source(root, key, row)
            path, start, stop = clip
            spans[path.resolve()].append((start, stop))
            cameras[key] = _camera(
                key,
                info["features"][key],
                clip,
                time,
                lineage,
                info["fps"],
                stats[index][key] if converted else None,
                index == len(manifest) - 1,
            )
        episodes.append(
            Episode(
                source_episode=source,
                source_frame=frame,
                time=time,
                state_time=state_time,
                task_index=table["task_index"].to_numpy(),
                cameras=cameras,
                events=events[index],
                **{
                    name: np.asarray(
                        table[key].to_pylist(), dtype=info["features"][key]["dtype"]
                    ).reshape(len(table), -1)
                    for name, key in VECTORS.items()
                },
            )
        )
    for intervals in spans.values():
        intervals.sort()
        if any(b < end - EPS for (_, end), (b, _) in zip(intervals, intervals[1:])):
            raise ValueError("overlapping episode clips in the same video shard")
    meta = _metadata(info, tasks)
    if converted and json.loads((root / META).read_text(encoding="utf-8")) != meta:
        raise ValueError("conversion metadata disagrees with LeRobot metadata or tasks")
    return Dataset(meta=meta, episodes=episodes)


def _features(meta, first):
    features = {
        name: {"dtype": "float32" if name == "timestamp" else "int64", "shape": [1], "names": None}
        for name in ("index", "episode_index", "frame_index", "timestamp", "task_index")
    }
    for name, key in VECTORS.items():
        values = getattr(first, name)
        features[key] = {"dtype": values.dtype.name, "shape": [values.shape[1]], **meta[name]}
    for key, camera in first.cameras.items():
        features[key] = {
            "dtype": "video",
            "shape": list(camera.shape),
            "names": ["height", "width", "channels"],
        }
    return features


def _piece(ep, number, offset, meta):
    n = len(ep.time)
    local = np.arange(n, dtype=np.int64)
    columns = {
        "index": local + offset,
        "episode_index": np.full(n, number, dtype=np.int64),
        "frame_index": local,
        "timestamp": (local / meta["fps"]).astype(np.float32),
        "task_index": ep.task_index,
    }
    for name, key in VECTORS.items():
        values = getattr(ep, name)
        flat = pa.array(values.reshape(-1))
        # LeRobot uses a scalar Arrow value for a feature with shape [1].
        columns[key] = (
            flat if values.shape[1] == 1 else pa.FixedSizeListArray.from_arrays(flat, values.shape[1])
        )
    return {
        "segment": {
            "episode_index": number,
            "length": n,
            "dataset_from_index": offset,
            "dataset_to_index": offset + n,
            "source_episode": ep.source_episode,
            "source_from": 0,  # Explicit source frame IDs replace local positions below.
            "source_to": n,
            "source_index": offset,
        },
        "table": pa.table(columns),
        "tasks": list(dict.fromkeys(meta["tasks"][i] for i in ep.task_index)),
        "source_tasks": ep.task_index.tolist(),
        "times": ep.time.astype(np.float64, copy=False).tolist(),
    }


def _write_camera(root, data, key):
    """Pack a single camera. RGB lossless coding preserves the input pixel statistics."""
    import av

    target = root / VIDEO_LAYOUT.format(video_key=key, chunk_index=0, file_index=0)
    target.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = data.episodes[0].cameras[key].shape
    fps = data.meta["fps"]
    frame_map, stats = [], []
    with target.open("xb") as output, av.open(output, "w", format="mp4") as dst:
        stream = dst.add_stream("libx264rgb", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height = width, height
        codec.pix_fmt = "rgb24"
        codec.gop_size = fps
        codec.options = {"crf": "0", "preset": "veryfast", "bf": "0", "forced-idr": "1"}
        for ep in data.episodes:
            hist = np.zeros((3, 256), dtype=np.int64)
            count = 0
            for stamp, pixels in ep.cameras[key].frames():
                if count >= len(ep.time):
                    raise ValueError(f"{key}: extra aligned image")
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = len(frame_map), Fraction(1, fps)
                if not count:
                    frame.pict_type = 1  # Start each episode with a seekable keyframe.
                dst.mux(stream.encode(frame))
                frame_map.append((float(stamp), float(stamp - ep.time[count]) * 1000))
                _accumulate(hist, pixels)
                count += 1
            if count != len(ep.time):
                raise ValueError(f"{key}: missing aligned image")
            stats.append(_rgb_stats(hist, count))
        dst.mux(stream.encode())
    return {"codec": "h264", "pix_fmt": "gbrp", "stats": stats, "frame_map": frame_map}


def write_lerobot(root: Path, data: Dataset) -> None:
    """Export aligned episodes, keeping acquisition times separate from the regular playback grid."""
    root, meta = Path(root), data.meta
    first = data.episodes[0]
    info = {
        "codebase_version": "v3.0",
        "fps": meta["fps"],
        "robot_type": meta["robot_type"],
        "data_path": LAYOUT,
        "video_path": VIDEO_LAYOUT if first.cameras else None,
        "features": _features(meta, first),
    }
    vocab = {name: i for i, name in enumerate(meta["tasks"])}
    pieces, offset = [], 0
    for number, ep in enumerate(data.episodes):
        pieces.append(_piece(ep, number, offset, meta))
        offset += len(ep.time)
    videos = {key: _write_camera(root, data, key) for key in first.cameras}
    report = {"output_frames": offset, "splits": meta["splits"]}
    write_tables(root, info, pieces, vocab, videos, report)

    # The cleaning writer assumes contiguous source frames. A mapped recording
    # may carry sparse frame IDs and a separate state clock for every command.
    table = pq.read_table(root / MAP)
    frames = np.concatenate([ep.source_frame for ep in data.episodes])
    states = np.concatenate([ep.state_time for ep in data.episodes])
    table = table.set_column(
        table.schema.get_field_index("source_frame"), "source_frame", pa.array(frames)
    )
    table = table.append_column("state_time", pa.array(states, type=pa.float64()))
    pq.write_table(table, root / MAP)
    path = root / "meta/info.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.update(control_mode=meta["control_mode"], calibration=meta["calibration"])
    write_events(root, metadata, [ep.events for ep in data.episodes])
    save_json(path, metadata)
    save_json(root / META, meta)
