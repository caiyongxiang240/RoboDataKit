"""Read and write RLDS episodes as nested local TensorFlow Datasets records."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .conversion_model import Camera, Dataset, Episode

META = "robodatakit_rlds.json"
FORMAT = "robodatakit.rlds/1"
_TICKS = {"s": 1, "ms": 1000, "us": 1_000_000, "ns": 1_000_000_000}
_SIGNALS = ("reward", "discount")


def _tfds():
    try:
        import tensorflow as tf
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError(
            "RLDS requires TensorFlow and TensorFlow Datasets. Install robodatakit[rlds]."
        ) from exc
    return tf, tfds


def _features(tfds, first):
    f = tfds.features

    def tensor(shape=(), dtype=np.float64):
        # TFRecord FloatList would round float64 clocks and joint values to float32.
        return f.Tensor(shape=shape, dtype=dtype, encoding="bytes")

    obs = {"state": tensor(first.state.shape[1:], first.state.dtype)}
    if first.cameras:
        obs["images"] = {
            key: f.Image(shape=cam.shape, encoding_format="png") for key, cam in first.cameras.items()
        }
        obs["image_times"] = {key: tensor() for key in first.cameras}
    return f.FeaturesDict(
        {
            "episode_index": np.int64,
            "source_episode": np.int64,
            "has_final_observation": np.bool_,
            "ending_known": np.bool_,
            "has_reward": np.bool_,
            "has_discount": np.bool_,
            "steps": f.Dataset(
                {
                    "is_first": np.bool_,
                    "is_last": np.bool_,
                    "is_terminal": np.bool_,
                    "timestamp": tensor(),
                    "state_timestamp": tensor(),
                    "source_frame": np.int64,
                    "task_index": np.int64,
                    "observation": obs,
                    "action": tensor(first.action.shape[1:], first.action.dtype),
                    "reward": tensor(),
                    "discount": tensor(),
                }
            ),
        }
    )


def _steps(ep, fps):
    streams = {key: iter(cam.frames()) for key, cam in ep.cameras.items()}
    for i, stamp in enumerate(ep.time):
        obs = {"state": ep.state[i]}
        if streams:
            obs.update(images={}, image_times={})
            for key, stream in streams.items():
                pair = next(stream, None)
                if pair is None:
                    raise ValueError(f"{key}: missing image at step {i}")
                obs["image_times"][key], obs["images"][key] = pair
        yield dict(
            is_first=i == 0,
            is_last=False,
            is_terminal=False,
            timestamp=stamp,
            state_timestamp=ep.state_time[i],
            source_frame=ep.source_frame[i],
            task_index=ep.task_index[i],
            observation=obs,
            action=ep.action[i],
            **{key: ep.events[key][i] if key in ep.events else 0.0 for key in _SIGNALS},
        )
    for key, stream in streams.items():
        if next(stream, None) is not None:
            raise ValueError(f"{key}: unexpected extra image")
    # RLDS ends with an observation. A source with only actions has no post-action
    # measurement. Repeat the last observation and mark its absence on the episode.
    last = ep.events.get("final")
    if last is not None:
        obs = {"state": np.asarray(last["state"], dtype=ep.state.dtype)}
        if ep.cameras:
            obs.update(images={}, image_times={})
            for key, cam in ep.cameras.items():
                frame = last["cameras"][key]
                rgb = base64.b64decode(frame["rgb"], validate=True)
                obs["images"][key] = np.frombuffer(rgb, np.uint8).reshape(cam.shape)
                obs["image_times"][key] = frame["time"]
    yield dict(
        is_first=False,
        is_last=True,
        is_terminal=ep.events.get("end") == "terminal",
        timestamp=last["time"] if last else ep.time[-1] + 1 / fps,
        state_timestamp=last["state_time"] if last else ep.state_time[-1],
        source_frame=-1,
        task_index=-1,
        observation=obs,
        action=np.zeros_like(ep.action[0]),
        reward=0.0,
        discount=0.0,
    )


def _examples(data, span):
    for index in range(*map(int, span.split(":"))):
        ep = data.episodes[index]
        yield (
            index,
            dict(
                episode_index=index,
                source_episode=ep.source_episode,
                has_final_observation="final" in ep.events,
                ending_known="end" in ep.events,
                has_reward="reward" in ep.events,
                has_discount="discount" in ep.events,
                steps=_steps(ep, data.meta["fps"]),
            ),
        )


def _check_splits(splits):
    # A split becomes both a shard filename component and a TFDS read instruction.
    if not splits or any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", k) for k in splits):
        raise ValueError("expected simple RLDS split names")


def write_rlds(path: Path, data: Dataset):
    """Produce a prepared TFDS version directory, loadable by builder_from_directory."""
    tf, tfds = _tfds()
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    _check_splits(data.meta["splits"])
    with TemporaryDirectory(dir=path.parent) as temp:
        builder = tfds.dataset_builders.AdhocBuilder(
            name="robodatakit",
            version="1.0.0",
            data_dir=temp,
            disable_shuffling=True,
            file_format="tfrecord",
            features=_features(tfds, data.episodes[0]),
            split_datasets={name: _examples(data, span) for name, span in data.meta["splits"].items()},
        )
        try:
            builder.download_and_prepare(
                download_config=tfds.download.DownloadConfig(try_download_gcs=False)
            )
        except tf.errors.OpError as exc:
            raise ValueError("could not write the RLDS records") from exc
        output = Path(builder.data_dir)
        info = {
            "format": FORMAT,
            "meta": data.meta,
            "messages": [ep.events.get("messages") for ep in data.episodes],
            "cameras": list(data.episodes[0].cameras),
        }
        (output / META).write_text(
            json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        output.rename(path)


def _mapped(mapping):
    required = {"state", "action", "task", "fps"}
    optional = {
        "state_names",
        "action_names",
        "state_units",
        "action_units",
        "robot_type",
        "control_mode",
        "timestamp",
        "state_timestamp",
        "time_unit",
        "calibration",
        "cameras",
    }
    if not isinstance(mapping, dict) or not required <= mapping.keys() <= required | optional:
        raise ValueError("RLDS mapping requires state, action, task and fps with no unknown options")
    fps = mapping["fps"]
    if type(fps) is not int or fps < 1 or mapping.get("time_unit", "s") not in _TICKS:
        raise ValueError("expected positive fps and time_unit s, ms, us or ns")
    cameras = mapping.get("cameras", {})
    if not isinstance(cameras, dict) or any(
        not isinstance(cam, dict) or set(cam) not in ({"rgb"}, {"rgb", "timestamp"})
        for cam in cameras.values()
    ):
        raise ValueError("RLDS cameras require an rgb path and optional timestamp")
    return dict(
        fps=fps,
        tasks=[mapping["task"]],
        splits={},
        robot_type=mapping.get("robot_type"),
        control_mode=mapping.get("control_mode"),
        calibration=mapping.get("calibration", {}),
        state=dict(names=mapping.get("state_names"), units=mapping.get("state_units")),
        action=dict(names=mapping.get("action_names"), units=mapping.get("action_units")),
    )


def _native(info):
    if (
        not isinstance(info, dict)
        or set(info) != {"format", "meta", "messages", "cameras"}
        or info.get("format") != FORMAT
        or not isinstance(info["messages"], list)
        or not isinstance(info["cameras"], list)
        or not all(isinstance(k, str) for k in info["cameras"])
        or len(set(info["cameras"])) != len(info["cameras"])
        or not isinstance(info["meta"], dict)
        or not isinstance(info["meta"].get("splits"), dict)
        or not all(
            isinstance(span, str) and re.fullmatch(r"\d+:\d+", span)
            for span in info["meta"]["splits"].values()
        )
        or type(info["meta"].get("fps")) is not int
        or info["meta"]["fps"] <= 0
    ):
        raise ValueError("expected RoboDataKit RLDS metadata or an external mapping")
    return dict(
        state="observation/state",
        action="action",
        timestamp="timestamp",
        state_timestamp="state_timestamp",
        cameras={
            key: {"rgb": f"observation/images/{key}", "timestamp": f"observation/image_times/{key}"}
            for key in info["cameras"]
        },
    )


def _flat(row, prefix=""):
    fields = {}
    for key, value in row.items():
        name = prefix + key
        if isinstance(value, dict):
            fields.update(_flat(value, name + "/"))
        else:
            fields[name] = value
    return fields


def _flag(row, key):
    value = row[key]
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"expected boolean RLDS flag {key}")
    return bool(value)


def _value(x):
    value = np.asarray(x)
    if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value):
        raise ValueError("expected a finite scalar clock, reward or discount")
    return float(value)


def _image(pixels, shape=None):
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or (shape is not None and pixels.shape != shape)
    ):
        raise ValueError("expected consistent H x W x 3 uint8 RLDS camera images")
    return pixels


def _camera(steps, path, times, shape):
    # TFDS exposes a re-iterable nested Dataset. Keep the stored records, not a
    # decoded [frames, height, width, channels] array for every camera.
    def frames():
        for stamp, step in zip(times, steps):
            yield stamp, _image(_flat(step)[path], shape)

    return Camera(shape, frames)


def _check_tail(row, previous, fps, has_final):
    """Check native sentinels only. Foreign RLDS may put arbitrary values in them."""
    if (
        row["source_frame"] != -1
        or row["task_index"] != -1
        or np.any(row["action"] != 0)
        or any(_value(row[k]) != 0 for k in _SIGNALS)
    ):
        raise ValueError("the native RLDS last step contains a transition")
    if not has_final:
        if row["timestamp"] != previous["timestamp"] + 1 / fps or any(
            not np.array_equal(row[k], previous[k])
            for k in row
            if k.startswith("observation/") or k == "state_timestamp"
        ):
            raise ValueError("invalid placeholder for a missing final observation")


def _step_fields(spec, row, native, unmapped):
    fields = [spec[k] for k in ("state", "action", "timestamp", "state_timestamp") if k in spec]
    fields.extend(v for cam in spec.get("cameras", {}).values() for v in cam.values())
    if not all(isinstance(k, str) and k for k in fields):
        raise ValueError("RLDS field paths must be nonempty strings")
    used = set(fields)
    if not used <= row.keys():
        raise ValueError(f"missing RLDS fields {sorted(used - row.keys())}")
    schema = used | {"is_first", "is_last", "is_terminal", *_SIGNALS}
    if native and row.keys() != schema | {"source_frame", "task_index"}:
        raise ValueError("RLDS step fields disagree with the stored schema")
    if not native:
        unmapped.update(row.keys() - schema)


def _episode(example, number, spec, fps, native, unmapped):
    if "invalid" in example and _flag(example, "invalid"):
        raise ValueError(f"RLDS episode {number} is marked invalid")
    steps = example["steps"]
    if native and example["episode_index"] != number:
        raise ValueError("RLDS episode index disagrees with split order")
    if not native:
        unmapped.update("episode/" + name for name in example if name not in {"steps", "invalid"})
    scale = _TICKS[spec.get("time_unit", "s")]
    views = spec.get("cameras", {})
    clocks = {key: [] for key in views}
    shapes, events = {}, {}
    times, state_times, states, actions, frames, tasks = [], [], [], [], [], []
    last, previous = False, None
    for i, step in enumerate(steps):
        row = _flat(step)
        if i == 0:
            _step_fields(spec, row, native, unmapped)
            for key in _SIGNALS:
                present = _flag(example, "has_" + key) if native else key in row
                if present:
                    events[key] = []
        if last or _flag(row, "is_first") != (i == 0):
            raise ValueError(f"episode {number} step {i}: inconsistent RLDS boundaries")
        last = _flag(row, "is_last")
        terminal = _flag(row, "is_terminal") if "is_terminal" in row else False
        if terminal and not last:
            raise ValueError("is_terminal requires is_last")
        t = _value(row[spec["timestamp"]]) / scale if "timestamp" in spec else i / fps
        st = _value(row[spec["state_timestamp"]]) / scale if "state_timestamp" in spec else t
        state = np.asarray(row[spec["state"]])
        if state.ndim != 1 or state.dtype not in (np.float32, np.float64):
            raise ValueError("expected a float32 or float64 RLDS state vector")
        if last:
            if i == 0:
                raise ValueError("RLDS episode has no valid actions")
            known = _flag(example, "ending_known") if native else "is_terminal" in row
            if known:
                events["end"] = "terminal" if terminal else "truncated"
            elif terminal:
                raise ValueError("unknown ending cannot be terminal")
            has_final = not native or _flag(example, "has_final_observation")
            if native:
                _check_tail(row, previous, fps, has_final)
            if has_final:
                events["final"] = dict(time=t, state_time=st, state=state.tolist(), cameras={})
        else:
            previous = row
            times.append(t)
            state_times.append(st)
            states.append(state)
            actions.append(row[spec["action"]])
            frames.append(row["source_frame"] if native else i)
            tasks.append(row["task_index"] if native else 0)
            for key in _SIGNALS:
                if key in events:
                    events[key].append(_value(row[key]))
                elif native and _value(row[key]) != 0:
                    raise ValueError(f"RLDS {key} is marked absent but contains data")
        for key, fields in views.items():
            stamp = _value(row[fields["timestamp"]]) / scale if "timestamp" in fields else t
            rgb = _image(row[fields["rgb"]], shapes.get(key))
            shapes[key] = rgb.shape
            if not last:
                clocks[key].append(stamp)
            elif "final" in events:
                events["final"]["cameras"][key] = {
                    "time": stamp,
                    "rgb": base64.b64encode(rgb.tobytes()).decode("ascii"),
                }
    if not last:
        raise ValueError(f"RLDS episode {number} is missing its last observation")
    return Episode(
        source_episode=int(example["source_episode"]) if native else number,
        source_frame=np.asarray(frames, dtype=np.int64),
        time=np.asarray(times, dtype=np.float64),
        state=np.stack(states),
        action=np.stack(actions),
        task_index=np.asarray(tasks, dtype=np.int64),
        state_time=np.asarray(state_times, dtype=np.float64),
        cameras={
            key: _camera(steps, view["rgb"], clocks[key], shapes[key]) for key, view in views.items()
        },
        events=events,
    )


def read_rlds(path: Path, mapping=None, diagnostics=None) -> Dataset:
    """Load prepared local TFDS splits in shard order. Never train on the final step."""
    tf, tfds = _tfds()
    path = Path(path)
    native = mapping is None
    if native:
        if not (path / META).is_file():
            raise ValueError("external RLDS requires an explicit mapping")
        info = json.loads((path / META).read_text(encoding="utf-8"))
        spec = _native(info)
        meta = info["meta"]
    else:
        if (path / META).exists():
            raise ValueError("a native RLDS export already defines its field mapping")
        meta = _mapped(mapping)
        spec = mapping
    episodes, unmapped, splits = [], set(), {}
    try:
        builder = tfds.builder_from_directory(str(path))
        if not isinstance(builder.info.features["steps"], tfds.features.Dataset):
            raise ValueError("expected RLDS with nested TFDS Dataset steps")
        order = (
            sorted(meta["splits"], key=lambda k: int(meta["splits"][k].split(":")[0]))
            if native
            else list(builder.info.splits)
        )
        if set(order) != set(builder.info.splits):
            raise ValueError("RLDS split names disagree with metadata")
        _check_splits(order)
        config = tfds.ReadConfig(interleave_cycle_length=1, skip_prefetch=True, try_autocache=False)
        for name in order:
            for instruction in builder.info.splits[name].file_instructions:
                shard = Path(instruction.filename).resolve()
                if not shard.is_relative_to(path.resolve()) or not shard.is_file():
                    raise ValueError(f"expected a local RLDS data shard in split {name}")
            start = len(episodes)
            ds = builder.as_dataset(split=name, shuffle_files=False, read_config=config)
            for example in tfds.as_numpy(ds):
                index = len(episodes)
                ep = _episode(example, index, spec, meta["fps"], native, unmapped)
                if native and info["messages"][index] is not None:
                    ep.events["messages"] = info["messages"][index]
                episodes.append(ep)
            splits[name] = f"{start}:{len(episodes)}"
    except (tf.errors.OpError, KeyError, IndexError, AssertionError) as exc:
        raise ValueError(f"cannot read RLDS steps: {exc}") from exc
    if native and (splits != meta["splits"] or len(info["messages"]) != len(episodes)):
        raise ValueError("RLDS episode counts disagree with metadata")
    meta["splits"] = splits
    if diagnostics is not None:
        diagnostics["unmapped_fields"] = sorted(unmapped)
    return Dataset(meta, episodes)
