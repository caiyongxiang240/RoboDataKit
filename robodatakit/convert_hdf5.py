"""RoboDataKit HDF5 v1 and explicit mappings for one external demonstration per file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .conversion_model import Camera, Dataset, Episode

FORMAT = "robodatakit.hdf5/1"
WITH_EVENTS = "robodatakit.hdf5/2"
_TICKS = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
_REQUIRED = {"state", "action", "task", "fps"}
_OPTIONAL = {
    "state_names",
    "action_names",
    "state_units",
    "action_units",
    "robot_type",
    "control_mode",
    "source_episode",
    "timestamp",
    "state_timestamp",
    "time_unit",
    "calibration",
    "cameras",
}


def _h5py():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("HDF5 conversion requires h5py. Install robodatakit[convert].") from exc
    return h5py


def _node(group, path, *, folder=False):
    """Check each link before traversing it, including the parents of a mapped field."""
    h5py = _h5py()
    if not isinstance(path, str) or "\0" in path:
        raise ValueError("expected an HDF5 path")
    obj = group
    for key in path.removeprefix("/").split("/"):
        if key in ("", ".", "..") or not isinstance(obj, h5py.Group):
            raise ValueError(f"invalid HDF5 path {path!r}")
        if not isinstance(obj.get(key, getlink=True), h5py.HardLink):
            raise ValueError(f"missing HDF5 field or unsupported link: {path}")
        obj = obj[key]
    if folder:
        if not isinstance(obj, h5py.Group):
            raise ValueError(f"expected HDF5 group {path}")
    elif not isinstance(obj, h5py.Dataset) or obj.external or obj.is_virtual:
        raise ValueError(f"expected a local HDF5 dataset: {path}")
    return obj


def _matrix(group, name):
    obj = _node(group, name)
    if obj.ndim != 2 or not all(obj.shape) or obj.dtype.kind != "f" or obj.dtype.itemsize not in (4, 8):
        raise ValueError(f"{obj.name}: expected nonempty [samples, channels] float32 or float64")
    return obj[...].astype(obj.dtype.newbyteorder("="), copy=False)


def _indices(group, name, length):
    obj = _node(group, name)
    if obj.shape != (length,) or obj.dtype.kind != "i" or obj.dtype.itemsize != 8:
        raise ValueError(f"{obj.name}: expected {length} int64 indices")
    return obj[...].astype(np.int64, copy=False)


def _clock(group, name, length, ticks=1):
    obj = _node(group, name)
    if obj.shape != (length,) or obj.dtype.kind not in "fiu":
        raise ValueError(f"{obj.name}: expected {length} numeric timestamps")
    return obj[...].astype(np.float64, copy=False) / ticks


def _camera(path, group, fields, action_time, ticks=1, *, aligned=False):
    """Keep only frame times in RAM. Reopen the file on each pass for read-back checks."""
    if not isinstance(fields, dict) or set(fields) not in ({"rgb"}, {"rgb", "timestamp"}):
        raise ValueError("each camera mapping needs rgb and optionally timestamp")
    rgb = _node(group, fields["rgb"])
    if rgb.ndim != 4 or not all(rgb.shape) or rgb.shape[3] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"{rgb.name}: expected uint8 RGB [frames, height, width, 3]")
    name, shape = rgb.name, rgb.shape
    if "timestamp" in fields:
        clock = _clock(group, fields["timestamp"], len(rgb), ticks)
    else:
        clock = action_time
    if len(clock) != len(rgb) or (aligned and len(rgb) != len(action_time)):
        raise ValueError(f"{name}: camera length differs from the action clock")

    def frames():
        with _h5py().File(path, "r") as source:
            images = _node(source, name)
            if images.shape != shape or images.dtype != np.uint8:
                raise ValueError(f"{name}: camera dataset changed after opening")
            for i, stamp in enumerate(clock):
                yield float(stamp), images[i]

    return Camera(shape[1:], frames)


def _mapped(path, f, mapping):
    if not isinstance(mapping, dict):
        raise ValueError("expected an HDF5 mapping object")
    missing, extra = _REQUIRED - mapping.keys(), mapping.keys() - _REQUIRED - _OPTIONAL
    if missing or extra:
        raise ValueError(f"invalid mapping, missing={sorted(missing)}, unknown={sorted(extra)}")
    fps, unit = mapping["fps"], mapping.get("time_unit", "s")
    if type(fps) is not int or fps < 1 or not isinstance(unit, str) or unit not in _TICKS:
        raise ValueError("expected positive integer fps and time_unit s, ms, us or ns")
    ticks = _TICKS[unit]
    action, state = _matrix(f, mapping["action"]), _matrix(f, mapping["state"])
    n = len(action)
    time = (
        _clock(f, mapping["timestamp"], n, ticks)
        if "timestamp" in mapping
        else np.arange(n, dtype=np.float64) / fps
    )
    state_time = (
        _clock(f, mapping["state_timestamp"], len(state), ticks)
        if "state_timestamp" in mapping
        else time.copy()
    )
    if len(state) != len(state_time):
        raise ValueError("state_timestamp required when state and action lengths differ")
    cameras = mapping.get("cameras", {})
    if not isinstance(cameras, dict):
        raise ValueError("cameras must map each LeRobot key to HDF5 field paths")
    meta = dict(
        fps=fps,
        tasks=[mapping["task"]],
        splits={"train": "0:1"},
        robot_type=mapping.get("robot_type"),
        control_mode=mapping.get("control_mode"),
        calibration=mapping.get("calibration", {}),
        state=dict(names=mapping.get("state_names"), units=mapping.get("state_units")),
        action=dict(names=mapping.get("action_names"), units=mapping.get("action_units")),
    )
    ep = Episode(
        source_episode=mapping.get("source_episode", 0),
        source_frame=np.arange(n, dtype=np.int64),
        time=time,
        state=state,
        action=action,
        task_index=np.zeros(n, dtype=np.int64),
        state_time=state_time,
        cameras={key: _camera(path, f, fields, time, ticks) for key, fields in cameras.items()},
    )
    return Dataset(meta, [ep])


def _expect(group, names):
    if set(group) != set(names):
        raise ValueError(f"{group.name}: missing or unexpected fields, expected {sorted(names)}")


def _episode(path, group, has_events):
    _expect(
        group,
        {"source_frame", "timestamp", "state_timestamp", "state", "action", "task_index", "cameras"}
        | ({"events_json"} if has_events else set()),
    )
    source = group.attrs.get("source_episode")
    if not isinstance(source, np.integer) or not 0 <= int(source) <= np.iinfo(np.int64).max:
        raise ValueError(f"{group.name}: expected a nonnegative source_episode")
    action, state = _matrix(group, "action"), _matrix(group, "state")
    n = len(action)
    if len(state) != n:
        raise ValueError(f"{group.name}: state and action lengths differ")
    time = _clock(group, "timestamp", n)
    views = _node(group, "cameras", folder=True)
    cameras = {}
    for key in views:
        view = _node(views, key, folder=True)
        fields = {"timestamp": "timestamp", "rgb": "rgb"}
        _expect(view, fields)
        cameras[key] = _camera(path, view, fields, time, aligned=True)
    return Episode(
        source_episode=int(source),
        source_frame=_indices(group, "source_frame", n),
        time=time,
        state=state,
        action=action,
        task_index=_indices(group, "task_index", n),
        state_time=_clock(group, "state_timestamp", n),
        cameras=cameras,
        events=json.loads(_node(group, "events_json")[()]) if has_events else {},
    )


def read_hdf5(path: Path, mapping: dict | None = None) -> Dataset:
    """Read native episodes, or map named datasets from a single external demonstration."""
    path = Path(path).resolve(strict=True)
    with _h5py().File(path, "r") as f:
        if mapping is not None:
            return _mapped(path, f, mapping)
        version = f.attrs.get("format")
        if not isinstance(version, str) or version not in (FORMAT, WITH_EVENTS):
            raise ValueError("expected native HDF5 v1/v2 or an explicit mapping")
        _expect(f, {"episodes"})
        raw = f.attrs.get("meta_json")
        if not isinstance(raw, (str, bytes)):
            raise ValueError("expected meta_json in HDF5 root attributes")
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            raise ValueError("expected meta_json object")
        group = _node(f, "episodes", folder=True)
        if not len(group):
            raise ValueError("empty HDF5 episodes")
        episodes = [
            _episode(path, _node(group, f"{i:06d}", folder=True), version == WITH_EVENTS)
            for i in range(len(group))
        ]
        return Dataset(meta, episodes)


def _write_camera(views, key, camera, n):
    if not isinstance(key, str) or key in ("", ".", "..") or "/" in key or "\0" in key:
        raise ValueError(f"invalid HDF5 camera name {key!r}")
    view = views.create_group(key)
    rgb = view.create_dataset(
        "rgb",
        shape=(n, *camera.shape),
        dtype=np.uint8,
        chunks=(1, *camera.shape),
        compression="gzip",
        compression_opts=1,
    )
    time = view.create_dataset("timestamp", shape=(n,), dtype=np.float64)
    count = 0
    for i, (stamp, pixels) in enumerate(camera.frames()):
        if i >= n or pixels.dtype != np.uint8 or pixels.shape != camera.shape:
            raise ValueError(f"{key}: unexpected RGB frame {i}")
        rgb[i] = pixels
        time[i] = stamp
        count += 1
    if count != n:
        raise ValueError(f"{key}: expected {n} frames, received {count}")


def write_hdf5(path: Path, data: Dataset) -> None:
    """Write aligned episodes to a new file. The caller publishes it after verification."""
    with _h5py().File(path, "x", track_order=True) as f:
        has_events = any(ep.events for ep in data.episodes)
        f.attrs["format"] = WITH_EVENTS if has_events else FORMAT
        f.attrs["meta_json"] = json.dumps(data.meta, ensure_ascii=False, allow_nan=False)
        episodes = f.create_group("episodes")
        for i, ep in enumerate(data.episodes):
            group = episodes.create_group(f"{i:06d}")
            group.attrs["source_episode"] = ep.source_episode
            group["source_frame"] = ep.source_frame
            group["timestamp"] = ep.time
            group["state_timestamp"] = ep.state_time
            group["state"] = ep.state
            group["action"] = ep.action
            group["task_index"] = ep.task_index
            if has_events:
                group["events_json"] = json.dumps(ep.events, ensure_ascii=False, allow_nan=False)
            views = group.create_group("cameras", track_order=True)
            for key, camera in ep.cameras.items():
                _write_camera(views, key, camera, len(ep.time))
