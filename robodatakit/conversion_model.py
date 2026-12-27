"""Format-independent demonstration records. All clocks are in seconds."""

from dataclasses import dataclass, field as dc_field, replace
import json
import math
from typing import Callable, Iterator

import numpy as np

from .conversion_events import validate_events


@dataclass(frozen=True)
class Camera:
    shape: tuple[int, int, int]
    # Reopen the stream for independent verification. Never stack an entire video.
    frames: Callable[[], Iterator[tuple[float, np.ndarray]]]


@dataclass(frozen=True)
class Episode:
    source_episode: int
    source_frame: np.ndarray
    time: np.ndarray
    state: np.ndarray
    action: np.ndarray
    task_index: np.ndarray
    state_time: np.ndarray
    cameras: dict[str, Camera]
    events: dict = dc_field(default_factory=dict)


@dataclass(frozen=True)
class Dataset:
    meta: dict
    episodes: list[Episode]


EPS = 1e-6


def _clock(values, label):
    if (
        values.ndim != 1
        or not len(values)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or not np.all(values[1:] > values[:-1])
    ):
        raise ValueError(f"{label}: expected a nonempty finite, strictly increasing clock")


def _ids(values, n, label):
    if values.shape != (n,) or values.dtype != np.int64 or np.any(values < 0):
        raise ValueError(f"{label}: expected {n} nonnegative int64 identifiers")


def _label(value):
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def validate(data: Dataset):
    """Check schema and boundaries before allocating an output or aligning any streams."""
    from .clean_tables import remap_splits

    meta = data.meta
    required = {"fps", "robot_type", "tasks", "splits", "state", "action", "control_mode", "calibration"}
    if not data.episodes or not isinstance(meta, dict) or set(meta) != required:
        raise ValueError("incomplete conversion schema or empty dataset")
    json.dumps(meta, allow_nan=False)
    fps = meta["fps"]
    if type(fps) is not int or fps <= 0 or fps >= 1 / EPS:
        raise ValueError("expected a positive integer fps below 1 MHz")
    tasks = meta["tasks"]
    if (
        not isinstance(tasks, list)
        or not tasks
        or not all(map(_label, tasks))
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError("expected distinct task labels")
    for attr in ("control_mode", "robot_type"):
        if meta[attr] is not None and not _label(meta[attr]):
            raise ValueError(f"invalid {attr}")
    splits = meta["splits"]
    if not isinstance(splits, dict) or not splits or not all(map(_label, splits)):
        raise ValueError("expected named episode splits")
    if (
        remap_splits(
            {"total_episodes": len(data.episodes), "splits": splits},
            [{"source_episode": i} for i in range(len(data.episodes))],
        )
        != splits
    ):
        raise ValueError("expected nonempty, disjoint, contiguous split ranges")
    cameras = {k: c.shape for k, c in data.episodes[0].cameras.items()}
    if not isinstance(meta["calibration"], dict) or not set(meta["calibration"]) <= set(cameras):
        raise ValueError("calibration must be keyed by camera name")
    for key, shape in cameras.items():
        if (
            not _label(key)
            or key in (".", "..")
            or "/" in key
            or "\\" in key
            or key
            in {
                "index",
                "episode_index",
                "frame_index",
                "timestamp",
                "task_index",
                "action",
                "observation.state",
            }
        ):
            raise ValueError(f"invalid camera key: {key!r}")
        if len(shape) != 3 or shape[2] != 3 or min(shape) <= 0:
            raise ValueError(f"{key}: expected H x W x 3 RGB")
    for field in ("state", "action"):
        spec = meta[field]
        if not isinstance(spec, dict) or set(spec) != {"names", "units"}:
            raise ValueError(f"expected names and units for {field}")
        first = getattr(data.episodes[0], field)
        for key, items in spec.items():
            if items is not None and (
                not isinstance(items, list)
                or first.ndim != 2
                or len(items) != first.shape[1]
                or not all(map(_label, items))
                or (key == "names" and len(set(items)) != len(items))
            ):
                raise ValueError(f"invalid {field} {key}")
    for i, ep in enumerate(data.episodes):
        tag = f"episode {i}"
        _clock(ep.time, tag + " timestamp")
        _clock(ep.state_time, tag + " state_timestamp")
        n = len(ep.time)
        residual = (ep.time - ep.time[0]) - np.arange(n) / fps
        if np.max(np.abs(residual)) > min(0.001, 0.05 / fps):
            raise ValueError(f"{tag}: irregular action clock for {fps} fps; no implicit resampling")
        _ids(ep.source_frame, n, tag + " source_frame")
        _ids(ep.task_index, n, tag + " task_index")
        if np.max(ep.task_index) >= len(tasks):
            raise ValueError(f"{tag}: unknown task_index")
        if type(ep.source_episode) is not int or not 0 <= ep.source_episode <= np.iinfo(np.int64).max:
            raise ValueError(f"{tag}: invalid source_episode")
        if np.any(ep.source_frame[1:] <= ep.source_frame[:-1]):
            raise ValueError(f"{tag}: source_frame must increase")
        if {k: c.shape for k, c in ep.cameras.items()} != cameras:
            raise ValueError(f"{tag}: inconsistent cameras or dimensions")
        for field, count in (("state", len(ep.state_time)), ("action", n)):
            values = getattr(ep, field)
            first = getattr(data.episodes[0], field)
            if (
                values.ndim != 2
                or not values.shape[1]
                or values.shape[0] != count
                or values.dtype not in (np.float32, np.float64)
                or values.dtype != first.dtype
                or values.shape[1] != first.shape[1]
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"{tag}: invalid {field} shape, dtype or nonfinite values")

        validate_events(ep, tag)


def _policy(alignment, max_skew_ms, fps):
    if alignment not in ("causal", "nearest"):
        raise ValueError("alignment must be causal or nearest")
    ms = 500 / fps if max_skew_ms is None else max_skew_ms
    if type(ms) not in (int, float) or not np.isfinite(ms) or ms < 0:
        raise ValueError("max_skew_ms must be finite and nonnegative")
    return ms / 1000


class MissingSample(ValueError):
    def __init__(self, label, frame, reason):
        self.issue = {"stream": label, "frame": frame, "reason": reason}
        super().__init__(f"{label} frame {frame}: {reason}")


def _matches(stream, targets, alignment, limit, label, metrics, *, ns=False):
    """Merge two monotone clocks in O(source + target), retaining two neighbours."""
    previous = None
    count = 0

    def advance():
        nonlocal previous, count
        item = next(stream, None)
        if item is None:
            return None
        stamp, value = item
        stamp = int(stamp) if ns else float(stamp)
        if not np.isfinite(stamp) or (previous is not None and stamp <= previous):
            raise ValueError(f"{label}: source timestamps must be finite and strictly increasing")
        previous = stamp
        count += 1
        return (stamp, value, count - 1)

    left, right = None, advance()
    last = -1
    metrics.update(selected=len(targets), max_abs_skew_ms=0.0, future_frames=0)
    for i, t in enumerate(targets):
        cutoff = t + EPS if alignment == "causal" and not ns else t
        while right is not None and right[0] <= cutoff:
            left, right = right, advance()
        match = left
        # Unix-scale clocks can lose sub-microsecond precision on conversion to seconds.
        tie = 0 if ns else max(1e-12, 4 * math.ulp(float(t)))
        if (
            alignment == "nearest"
            and right is not None
            and (left is None or right[0] - t < t - left[0] - tie)
        ):
            match = right
        if match is None or abs(match[0] - t) > (round(limit * 1e9) if ns else limit + EPS):
            raise MissingSample(label, i, f"no {alignment} sample within {limit * 1000:g} ms")
        stamp, value, index = match
        if index <= last:
            raise MissingSample(label, i, f"would reuse input sample {index}")
        last = index
        delta = float(stamp - t) / (1e9 if ns else 1)
        metrics["max_abs_skew_ms"] = max(metrics["max_abs_skew_ms"], abs(delta) * 1000)
        metrics["future_frames"] += int(delta > (0 if ns else EPS))
        yield stamp, value
    # Consume even unmatched tail samples to catch corruption after the final decision.
    while advance() is not None:
        pass
    metrics.update(available=count, unused=count - len(targets))


def _align_camera(camera, targets, mode, limit, label, metrics):
    def frames():
        def checked():
            for t, pixels in camera.frames():
                if pixels.dtype != np.uint8 or pixels.shape != camera.shape:
                    raise ValueError(f"{label}: expected uint8 RGB {camera.shape}")
                yield t, pixels

        yield from _matches(checked(), targets, mode, limit, label, metrics)

    return Camera(camera.shape, frames)


def _message_camera(camera, pairs, keep, label):
    """Apply the very same selected indices to decoded images and message stamps."""

    def frames():
        count = 0
        cursor = iter(keep)
        selected = next(cursor, None)
        for j, (t, rgb) in enumerate(camera.frames()):
            if j >= len(pairs) or not np.isfinite(t) or abs(pairs[j][0] / 1e9 - t) > EPS:
                raise ValueError(f"{label} frame {j}: camera/header clock mismatch")
            if rgb.dtype != np.uint8 or rgb.shape != camera.shape:
                raise ValueError(f"{label}: expected uint8 RGB {camera.shape}")
            if j == selected:
                yield t, rgb
                selected = next(cursor, None)
            count += 1
        if count != len(pairs):
            raise MissingSample(label, count, "camera and message counts differ")

    return Camera(camera.shape, frames)


def _message_selection(ep, row, mode, limit):
    messages = ep.events["messages"]
    targets = [pair[0] for pair in messages["action"]]
    chosen = {"action": messages["action"]}
    indices = {}
    cameras = {}
    for key in ("state", *ep.cameras):
        pairs = messages[key]
        metrics = row["state"] if key == "state" else row["cameras"].setdefault(key, {})
        label = f"episode {row['episode']} {key}"
        source = ((pair[0], i) for i, pair in enumerate(pairs))
        matches = _matches(source, targets, mode, limit, label, metrics, ns=True)
        indices[key] = [index for _, index in matches]
        chosen[key] = [pairs[i] for i in indices[key]]
        if key != "state":
            cameras[key] = _message_camera(ep.cameras[key], pairs, indices[key], label)
    row["messages"] = {
        key: dict(
            recorded_after_command=sum(p[1] > t for p, t in zip(values, targets)),
            max_abs_record_lag_ms=max(abs(p[1] - p[0]) for p in values) / 1e6,
        )
        for key, values in chosen.items()
    }
    ix = indices["state"]
    return replace(
        ep,
        state=ep.state[ix],
        state_time=ep.state_time[ix],
        cameras=cameras,
        events=dict(ep.events, messages=chosen),
    )


def align(data: Dataset, alignment="causal", max_skew_ms=None):
    """Project observations to action instants. Preserve the selected acquisition times."""
    validate(data)
    limit = _policy(alignment, max_skew_ms, data.meta["fps"])
    details = []
    episodes = []
    for i, ep in enumerate(data.episodes):
        row = dict(
            episode=i, source_episode=ep.source_episode, frames=len(ep.time), state={}, cameras={}
        )
        row.update(end=ep.events.get("end", "unknown"), has_final_observation="final" in ep.events)
        details.append(row)
        if "messages" in ep.events:
            episodes.append(_message_selection(ep, row, alignment, limit))
            continue
        pairs = _matches(
            zip(ep.state_time, range(len(ep.state))),
            ep.time,
            alignment,
            limit,
            f"episode {i} state",
            row["state"],
        )
        indices = np.fromiter((j for _, j in pairs), dtype=np.int64)
        cameras = {}
        for key, cam in ep.cameras.items():
            row["cameras"][key] = {}
            cameras[key] = _align_camera(
                cam, ep.time, alignment, limit, f"episode {i} {key}", row["cameras"][key]
            )
        episodes.append(
            replace(ep, state=ep.state[indices], state_time=ep.state_time[indices], cameras=cameras)
        )
    return Dataset(data.meta, episodes), dict(
        alignment=alignment,
        max_skew_ms=limit * 1000,
        episodes=len(episodes),
        frames=sum(len(ep.time) for ep in episodes),
        details=details,
    )
