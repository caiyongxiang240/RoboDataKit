"""Read and write ROS 2 JointState and Image messages without a running ROS graph."""

import json
from pathlib import Path

import numpy as np

from .conversion_model import Camera, Dataset, Episode, EPS

MARKER = "robodatakit.json"
FORMAT = "robodatakit.rosbag2/1"
JOINT = "sensor_msgs/msg/JointState"
IMAGE = "sensor_msgs/msg/Image"
VECTORS = ("state", "action")
NS = 1_000_000_000


def _store():
    try:
        from rosbags.typesys import Stores, get_typestore
    except ImportError as exc:
        raise ImportError("ROS 2 conversion requires rosbags. Install robodatakit[rosbag2].") from exc
    return get_typestore(Stores.ROS2_HUMBLE)


def _check_mode(meta):
    if meta.get("control_mode") not in (None, "position"):
        raise ValueError("JointState.position requires position control")


def _mapping(mapping):
    required = {"state", "action", "fps", "task"}
    optional = {
        "state_names",
        "action_names",
        "state_units",
        "action_units",
        "robot_type",
        "control_mode",
        "source_episode",
        "calibration",
        "cameras",
        "end",
    }
    if not isinstance(mapping, dict) or not required <= mapping.keys() <= required | optional:
        raise ValueError("expected rosbag2 state, action, fps and task with known mapping fields")
    cameras = mapping.get("cameras", {})
    if not isinstance(cameras, dict) or set(cameras).intersection(VECTORS):
        raise ValueError("expected camera keys distinct from state and action")
    topics = {k: mapping[k] for k in VECTORS} | cameras
    if not all(isinstance(t, str) and t.strip() for t in topics.values()) or len(
        set(topics.values())
    ) != len(topics):
        raise ValueError("expected distinct ROS 2 topic names")
    meta = dict(
        fps=mapping["fps"],
        robot_type=mapping.get("robot_type"),
        control_mode=mapping.get("control_mode"),
        calibration=mapping.get("calibration", {}),
        tasks=[mapping["task"]],
        splits={"train": "0:1"},
        **{k: dict(names=mapping.get(k + "_names"), units=mapping.get(k + "_units")) for k in VECTORS},
    )
    events = {"end": mapping["end"]} if "end" in mapping else {}
    return meta, dict(topics=topics, source_episode=mapping.get("source_episode", 0), events=events)


def _topics(i, cameras):
    prefix = f"/robodatakit/episode_{i:06d}"
    return {key: f"{prefix}/{key}" for key in VECTORS} | {
        k: f"{prefix}/camera_{j}" for j, k in enumerate(cameras)
    }


def _messages(path, types, store, diagnostics=None, *, native=False):
    """Read only mapped topics. Unknown custom message definitions need no decoder."""
    from rosbags.rosbag2 import Reader, ReaderError

    try:
        with Reader(path) as reader:
            available = {c.topic for c in reader.connections}
            if diagnostics is not None:
                diagnostics["unmapped_topics"] = sorted(available - types.keys())
                diagnostics["missing_topics"] = sorted(types.keys() - available)
                diagnostics["unsupported_topics"] = sorted(
                    {
                        c.topic
                        for c in reader.connections
                        if c.topic in types
                        and (c.msgtype != types[c.topic] or c.ext.serialization_format != "cdr")
                    }
                )
            if missing := types.keys() - available:
                raise ValueError(f"missing ROS 2 topics: {sorted(missing)}")
            connections = [c for c in reader.connections if c.topic in types]
            for c in connections:
                if c.msgtype != types[c.topic] or c.ext.serialization_format != "cdr":
                    raise ValueError(f"{c.topic}: expected CDR {types[c.topic]}, got {c.msgtype}")
            count, start, end = 0, 2**63, -(2**63)
            for c, recorded, payload in reader.messages(connections):
                if native:
                    count += 1
                    start, end = min(start, recorded), max(end, recorded)
                try:
                    message = store.deserialize_cdr(payload, c.msgtype)
                except Exception as exc:
                    raise ValueError(f"{c.topic}: malformed CDR message at {recorded} ns") from exc
                stamp = message.header.stamp
                if not 0 <= stamp.nanosec < NS:
                    raise ValueError(f"{c.topic}: invalid nanoseconds in header.stamp")
                yield c.topic, stamp.sec * NS + stamp.nanosec, int(recorded), message
            if native and (
                count != reader.message_count or start != reader.start_time or end + 1 != reader.end_time
            ):
                raise ValueError("rosbag2 metadata disagrees with recorded message count or time span")
    except ReaderError as exc:
        raise ValueError(f"cannot read rosbag2: {exc}") from exc


def _pixels(message, topic):
    h, w, step = message.height, message.width, message.step
    if (
        message.encoding not in ("rgb8", "bgr8")
        or not h
        or not w
        or step < 3 * w
        or message.data.size != step * h
    ):
        raise ValueError(f"{topic}: expected rgb8/bgr8 with a valid row stride and payload")
    # ROS Image.step is measured in bytes, including any padding after each row.
    image = message.data.reshape(h, step)[:, : 3 * w].reshape(h, w, 3)
    return image if message.encoding == "rgb8" else image[:, :, ::-1]


def _camera(path, store, topic, shape, pairs):
    def frames():
        # A delayed message may be recorded after newer exposures. Buffer only
        # out-of-order images until the next acquisition timestamp is available.
        pending = {}
        index = 0
        for _, stamp, recorded, msg in _messages(path, {topic: IMAGE}, store):
            image = _pixels(msg, topic)
            if (
                image.shape != shape
                or stamp in pending
                or index >= len(pairs)
                or stamp < pairs[index][0]
            ):
                raise ValueError(f"{topic}: image stream changed since indexing")
            pending[stamp] = recorded, image
            while index < len(pairs) and pairs[index][0] in pending:
                header, expected = pairs[index]
                actual, rgb = pending.pop(header)
                if actual != expected:
                    raise ValueError(f"{topic}: recording time changed at sample {index}")
                index += 1
                yield header / NS, np.ascontiguousarray(rgb)
        if pending or index != len(pairs):
            raise ValueError(f"{topic}: missing images after indexing")

    return Camera(shape, frames)


def _index(path, topics, store, diagnostics, native):
    """Index by integer acquisition time, keeping both clocks and no image payloads."""
    rows = {t: {} for t in topics}
    ignored = set()
    for topic, header, recorded, msg in _messages(path, topics, store, diagnostics, native=native):
        if header in rows[topic]:
            raise ValueError(f"{topic}: duplicate header timestamp {header} ns")
        if msg.header.frame_id:
            ignored.add(f"{topic}.header.frame_id")
        if topics[topic] == IMAGE:
            value = _pixels(msg, topic).shape
        else:
            if not msg.name or len(set(msg.name)) != len(msg.name) or len(msg.position) != len(msg.name):
                raise ValueError(f"{topic}: expected distinct joint names with matching positions")
            for field in ("velocity", "effort"):
                if len(getattr(msg, field)):
                    ignored.add(f"{topic}.{field}")
            value = (msg.name, msg.position)
        rows[topic][header] = (recorded, value)
    if diagnostics is not None:
        diagnostics["unmapped_fields"] = sorted(ignored)
    return rows


def _vectors(values, names, topic, dtype):
    if not isinstance(names, list) or len(set(names)) != len(names):
        raise ValueError(f"{topic}: expected distinct joint names")
    result = []
    for order, positions in values:
        if set(order) != set(names):
            raise ValueError(f"{topic}: missing or unexpected joints")
        by_name = dict(zip(order, positions))
        result.append([by_name[name] for name in names])
    matrix = np.asarray(result, dtype=dtype)
    if not np.array_equal(matrix, result):
        raise ValueError(f"{topic}: position cannot be represented in {dtype}")
    return matrix


def _episode(path, store, meta, desc, rows, dtypes, native):
    clocks, pairs, cameras, vectors = {}, {}, {}, {}
    for key, topic in desc["topics"].items():
        by_time = rows[topic]
        stamps = sorted(by_time)
        if not stamps:
            raise ValueError(f"{topic}: no messages")
        pairs[key] = [[h, by_time[h][0]] for h in stamps]
        values = [by_time[h][1] for h in stamps]
        if key in VECTORS:
            names = meta[key]["names"]
            if names is None:
                names = values[0][0]
                if not native:
                    meta[key]["names"] = names
                elif names != [f"{key}_{i}" for i in range(len(names))]:
                    raise ValueError(f"{topic}: invalid synthesized channel names")
            vectors[key] = _vectors(values, names, topic, dtypes[key])
            clocks[key] = np.asarray([h / NS for h in stamps])
        else:
            if len(set(values)) != 1:
                raise ValueError(f"{topic}: image dimensions changed")
            cameras[key] = _camera(path, store, topic, values[0], pairs[key])
    n = len(clocks["action"])
    events = dict(desc["events"])
    if native:
        if pairs != desc["messages"] or any(len(v) != n for v in pairs.values()):
            raise ValueError("rosbag2 capture/record clocks disagree with the manifest")
        source = np.asarray(desc["source_frame"])
        task = np.asarray(desc["task_index"])
    else:
        source = np.arange(n, dtype=np.int64)
        task = np.zeros(n, dtype=np.int64)
    if not native or desc["recorded"]:
        events["messages"] = pairs
    return Episode(
        source_episode=desc["source_episode"],
        source_frame=source,
        time=clocks["action"],
        state_time=clocks["state"],
        task_index=task,
        cameras=cameras,
        events=events,
        **vectors,
    )


def read_rosbag(path: Path, mapping=None, diagnostics=None) -> Dataset:
    """Open a native export or one explicitly mapped, externally recorded episode."""
    path = Path(path).resolve(strict=True)
    store = _store()
    native = mapping is None
    if native:
        marker = path / MARKER
        if not marker.is_file():
            raise ValueError("external rosbag2 inputs require an explicit topic mapping")
        doc = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("format") != FORMAT:
            raise ValueError("unknown rosbag2 conversion format")
        meta, descriptions, dtypes = doc["meta"], doc["episodes"], doc["dtypes"]
        if not isinstance(meta, dict) or not isinstance(descriptions, list) or not descriptions:
            raise ValueError("expected rosbag2 metadata and a nonempty list of episodes")
        if any(dtypes[k] not in ("float32", "float64") for k in VECTORS):
            raise ValueError("unexpected joint dtype")
        for i, desc in enumerate(descriptions):
            if not isinstance(desc["topics"], dict) or not isinstance(desc["events"], dict):
                raise ValueError("expected dictionaries for topics and events")
            cameras = [k for k in desc["topics"] if k not in VECTORS]
            if (
                desc["topics"] != _topics(i, cameras)
                or type(desc["recorded"]) is not bool
                or "messages" in desc["events"]
            ):
                raise ValueError(f"episode {i}: invalid ROS 2 topic manifest")
    else:
        meta, desc = _mapping(mapping)
        descriptions, dtypes = [desc], dict.fromkeys(VECTORS, "float64")
    _check_mode(meta)
    topics = {
        topic: JOINT if key in VECTORS else IMAGE
        for desc in descriptions
        for key, topic in desc["topics"].items()
    }
    info = {} if diagnostics is None else diagnostics
    rows = _index(path, topics, store, info, native)
    if native and (info["unmapped_topics"] or info["unmapped_fields"]):
        raise ValueError("unexpected topics or fields in converted rosbag2")
    return Dataset(meta, [_episode(path, store, meta, d, rows, dtypes, native) for d in descriptions])


def _header(store, stamp):
    sec, frac = divmod(stamp, NS)
    if not -(2**31) <= sec < 2**31:
        raise ValueError("acquisition time outside ROS 2 Time range")
    time = store.types["builtin_interfaces/msg/Time"](sec, frac)
    return store.types["std_msgs/msg/Header"](time, "")


def _write_stream(writer, store, topic, key, data, ep):
    numeric = key in VECTORS
    kind = JOINT if numeric else IMAGE
    connection = writer.add_connection(topic, kind, typestore=store)
    if numeric:
        values = getattr(ep, key)
        names = data.meta[key]["names"] or [f"{key}_{i}" for i in range(values.shape[1])]
        source = zip(ep.time if key == "action" else ep.state_time, values)
    else:
        source = ep.cameras[key].frames()
    original = ep.events["messages"][key] if "messages" in ep.events else None
    pairs = []
    for i, (t, value) in enumerate(source):
        if i >= len(ep.time):
            raise ValueError(f"{topic}: extra observation")
        if original is None:
            header = recorded = round(float(t) * NS)
            if recorded < 0:
                raise ValueError(f"{topic}: cannot synthesize a negative bag recording time")
        else:
            header, recorded = original[i]
            if abs(t - header / NS) > EPS:
                raise ValueError(f"{topic}: header time disagrees with sample {i}")
        stamp = _header(store, header)
        if numeric:
            empty = np.empty(0, dtype=np.float64)
            msg = store.types[JOINT](stamp, names, value.astype(np.float64), empty, empty)
        else:
            h, w, _ = value.shape
            msg = store.types[IMAGE](stamp, h, w, "rgb8", 0, 3 * w, value.ravel())
        writer.write(connection, recorded, store.serialize_cdr(msg, kind))
        pairs.append([header, recorded])
    if len(pairs) != len(ep.time):
        raise ValueError(f"{topic}: expected one message per action")
    return pairs


def write_rosbag(path: Path, data: Dataset) -> None:
    """Write standard SQLite3/CDR topics plus a portable manifest for episode semantics."""
    store = _store()
    from rosbags.rosbag2 import Writer, WriterError

    path = Path(path)
    _check_mode(data.meta)
    dtypes = {k: getattr(data.episodes[0], k).dtype.name for k in VECTORS}
    episodes = []
    try:
        with Writer(path, version=9) as writer:
            for i, ep in enumerate(data.episodes):
                if set(ep.cameras).intersection(VECTORS):
                    raise ValueError("camera keys must be distinct from state and action")
                topics = _topics(i, ep.cameras)
                clocks = {
                    k: _write_stream(writer, store, topic, k, data, ep) for k, topic in topics.items()
                }
                events = dict(ep.events)
                recorded = events.pop("messages", None) is not None
                episodes.append(
                    dict(
                        source_episode=ep.source_episode,
                        source_frame=ep.source_frame.tolist(),
                        task_index=ep.task_index.tolist(),
                        events=events,
                        recorded=recorded,
                        messages=clocks,
                        topics=topics,
                    )
                )
    except WriterError as exc:
        raise ValueError(f"cannot write rosbag2: {exc}") from exc
    doc = dict(format=FORMAT, meta=data.meta, dtypes=dtypes, episodes=episodes)
    with (path / MARKER).open("x", encoding="utf-8") as out:
        json.dump(doc, out, ensure_ascii=False, allow_nan=False)
