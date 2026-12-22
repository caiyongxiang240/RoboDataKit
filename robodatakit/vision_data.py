"""Read RGB observations in numeric episode order from audited v0.8 physical exports.

The current shard and the pre-export source clock must BOTH allow an image. Re-encoding
an image with a new PTS does not change when the camera originally observed the scene.
"""

from collections import defaultdict
from contextlib import closing
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .audit import finite, load_info, natural
from .clean_tables import MAP, source_meta
from .clean_video import _frames, _source
from .replay import EPS
from .training_data import load_data


def _causal_indices(pts, target, source_pts, source_target, limit_ms):
    """Latest eligible index in one clip. Both clocks use seconds. EPS covers float rounding."""
    for clock in (pts, target, source_pts, source_target):
        if not len(clock) or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError("missing or non-increasing video/decision timestamps")
    if len(pts) != len(source_pts) or len(target) != len(source_target):
        raise ValueError("incomplete video clock mapping")
    # A single predecessor search over output PTS could leak future images after a CFR export.
    packed = np.searchsorted(pts, target + EPS, side="right") - 1
    original = np.searchsorted(source_pts, source_target + EPS, side="right") - 1
    chosen = np.minimum(packed, original)
    if (chosen < 0).any():
        raise ValueError("no causal image for the first decision in this episode")
    ages = np.maximum(target - pts[chosen], source_target - source_pts[chosen]).clip(min=0) * 1000
    if np.any(ages > limit_ms + EPS * 1000):
        raise ValueError(f"stale image at frame {int(ages.argmax())}: age {ages.max():.6f} ms")
    return chosen, ages


def _letterbox(frame, size):
    """Scale with a single factor and center on a black RGB canvas."""
    scale = size / max(frame.width, frame.height)
    w, h = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
    pixels = frame.reformat(width=w, height=h, format="rgb24").to_ndarray()
    x, y = (size - w) // 2, (size - h) // 2
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[y : y + h, x : x + w] = pixels
    return canvas


def _clip(path, start, stop, shape, size, expected_pts):
    # _frames subtracts the stream start time, decodes in presentation order and drops
    # keyframe pre-roll. The upper limit is exclusive even when episodes share a shard.
    pixels = np.empty((len(expected_pts), size, size, 3), dtype=np.uint8)
    stamps = []
    with closing(_frames(path, start, stop)) as frames:
        for i, (stamp, frame) in enumerate(frames):
            if [frame.height, frame.width, 3] != shape:
                raise ValueError("decoded image geometry differs from video metadata")
            if i >= len(expected_pts) or abs(stamp - expected_pts[i]) > EPS:
                raise ValueError("decoded PTS differs from output_pts_s in frame lineage")
            pixels[i] = _letterbox(frame, size)
            stamps.append(stamp)
    if len(stamps) != len(expected_pts):
        raise ValueError("missing decoded images in video episode")
    return np.asarray(stamps), pixels


def _clock_table(root, keys, episodes):
    names = ["index", "timestamp", "source_timestamp", "output_pts_s"]
    for key in keys:
        names.extend((key + "/source_pts_s", key + "/skew_ms"))
    with pq.ParquetFile(root / MAP) as pf:
        if not set(names).issubset(pf.schema_arrow.names):
            raise ValueError("missing video clock lineage; export the original cameras with curate")
        table = pf.read(columns=names)
    clocks = {k: table[k].to_numpy() for k in names}
    times = np.concatenate([e["t"] for e in episodes])
    if not np.array_equal(clocks["index"], np.arange(len(times))) or not np.array_equal(
        clocks["timestamp"], times
    ):
        raise ValueError("video lineage does not follow numeric frame order")
    if any(not np.isfinite(v).all() for v in clocks.values()):
        raise ValueError("nonfinite camera clock lineage")
    return clocks


def _partition(root, info, episodes, keys, size, max_age_ms):
    known, manifest = source_meta(root, info)
    if not set(keys) <= set(known):
        raise ValueError(f"expected selected RGB cameras in {root.name}")
    clocks = _clock_table(root, keys, episodes)
    n = len(clocks["index"])
    images = np.empty((n, len(keys), size, size, 3), dtype=np.uint8)
    diagnostics = {}
    spans = defaultdict(list)
    sources = {}
    for key in keys:
        for number, meta in manifest.items():
            path, start, stop = _source(root, key, meta)
            spans[path.resolve()].append((start, stop))
            sources[key, number] = (path, start, stop)
    for intervals in spans.values():
        intervals.sort()
        if any(next_start < stop - EPS for (_, stop), (next_start, _) in zip(intervals, intervals[1:])):
            raise ValueError(f"{root.name}: overlapping camera clips in the same shard")

    for v, key in enumerate(keys):
        feature = info["features"][key]
        video = feature.get("info") or {}
        shape = feature.get("shape", [])
        fps = video.get("video.fps", info["fps"])
        if (
            not finite(fps)
            or fps <= 0
            or len(shape) != 3
            or shape[-1] != 3
            or video.get("video.is_depth_map")
            or video.get("has_audio")
        ):
            raise ValueError(f"{key}: expected silent RGB video and positive camera frame rate")
        limit = 1000 / fps if max_age_ms is None else max_age_ms
        ages, reused = [], 0
        for episode in episodes:
            number = episode["episode"]
            meta = manifest[number]
            span = slice(meta["dataset_from_index"], meta["dataset_to_index"])
            path, start, stop = sources[key, number]
            target = start + episode["t"]
            if len(target) != meta["length"] or target[-1] >= stop - EPS:
                raise ValueError(f"{key}: decision outside video span in episode {number}")
            source_time = clocks["source_timestamp"][span]
            source_pts = clocks[key + "/source_pts_s"][span]
            skew = clocks[key + "/skew_ms"][span] / 1000
            # The original shard offset is constant over this episode. Recover it
            # from signed skew = camera PTS - (clip start + local robot timestamp).
            origin = source_pts - skew - source_time
            if origin[0] < -EPS or np.ptp(origin) > EPS or np.min(source_pts) < origin[0] - EPS:
                raise ValueError(f"{key}: inconsistent source clock in episode {number}")
            try:
                pts, decoded = _clip(path, start, stop, shape, size, clocks["output_pts_s"][span])
                idx, age = _causal_indices(pts, target, source_pts, source_time + origin[0], limit)
            except ValueError as exc:
                raise ValueError(f"{root.name}/{key}/episode {number}: {exc}") from exc
            images[span, v] = decoded[idx]
            ages.append(age)
            reused += int(np.count_nonzero(np.diff(idx) == 0))
        age = np.concatenate(ages)
        diagnostics[key] = dict(
            decoded=n,
            selected=n,
            missing=0,
            reused=reused,
            # The v0.8 export packs exactly one image per decision. Every reuse
            # therefore leaves one decoded image unused.
            dropped=reused,
            age_limit_ms=limit,
            mean_age_ms=float(age.mean()),
            max_age_ms=float(age.max()),
            max_abs_source_skew_ms=float(np.abs(clocks[key + "/skew_ms"]).max()),
            future_source_rows=int((clocks[key + "/skew_ms"] > EPS * 1000).sum()),
        )
    return images, diagnostics


def load_visual(root, cameras=None, size=64, max_age_ms=None):
    """Return (Data, train, validation, diagnostics) with uint8 RGB [frame,view,H,W,3].

    Camera order defaults to train metadata order. Maximum age defaults to one camera
    period. Fail on unmapped, missing or stale observations, never borrow another episode.
    The immediate source clock is the oldest camera timing retained by the v0.8 exporter.
    """
    if (
        not natural(size)
        or not size
        or (max_age_ms is not None and (not finite(max_age_ms) or max_age_ms < 0))
    ):
        raise ValueError("size must be positive and max_age_ms finite and nonnegative")
    root = Path(root)
    data = load_data(root)
    train_info = load_info(root / "train")
    val_info = load_info(root / "validation")
    known = [k for k, f in train_info["features"].items() if f.get("dtype") == "video"]
    keys = known if cameras is None else cameras
    if (
        not isinstance(keys, (list, tuple))
        or not keys
        or any(k not in known for k in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError(f"choose distinct cameras from {known}")
    keys = list(keys)
    if any(train_info["features"][k] != val_info["features"].get(k) for k in keys):
        raise ValueError("selected camera metadata differs between partitions")
    train, train_diag = _partition(root / "train", train_info, data.train, keys, size, max_age_ms)
    val, val_diag = _partition(root / "validation", val_info, data.validation, keys, size, max_age_ms)
    report = dict(
        cameras=keys,
        size=size,
        clock_tolerance_us=EPS * 1e6,
        train=train_diag,
        validation=val_diag,
        rgb_sha256=dict(
            train=hashlib.sha256(train).hexdigest(), validation=hashlib.sha256(val).hexdigest()
        ),
    )
    return data, train, val, report
