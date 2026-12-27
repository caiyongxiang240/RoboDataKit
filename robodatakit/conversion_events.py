"""Episode endings, transition labels and original ROS 2 clocks, separate from playback."""

import base64
import json
import math

import numpy as np


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _array(values, count):
    return isinstance(values, list) and len(values) == count and all(_number(x) for x in values)


def _final(ep, final, tag):
    if not isinstance(final, dict) or set(final) != {"time", "state_time", "state", "cameras"}:
        raise ValueError(f"{tag}: incomplete final observation")
    if (
        not _number(final["time"])
        or not _number(final["state_time"])
        or final["time"] < ep.time[-1]
        or not _array(final["state"], ep.state.shape[1])
        or not isinstance(final["cameras"], dict)
        or final["cameras"].keys() != ep.cameras.keys()
    ):
        raise ValueError(f"{tag}: invalid final state, timestamp or cameras")
    for key, view in final["cameras"].items():
        if (
            not isinstance(view, dict)
            or set(view) != {"time", "rgb"}
            or not _number(view["time"])
            or not isinstance(view["rgb"], str)
            or len(base64.b64decode(view["rgb"], validate=True)) != math.prod(ep.cameras[key].shape)
        ):
            raise ValueError(f"{tag}: invalid final image for {key}")


def validate_events(ep, tag):
    """A transition label belongs to a command. The last observation has no command."""
    e = ep.events
    if not isinstance(e, dict) or set(e) - {"end", "final", "reward", "discount", "messages"}:
        raise ValueError(f"{tag}: unexpected episode event fields")
    if "end" in e and e["end"] not in ("terminal", "truncated"):
        raise ValueError(f"{tag}: invalid episode ending")
    for field in ("reward", "discount"):
        if field in e and not _array(e[field], len(ep.time)):
            raise ValueError(f"{tag}: expected a finite {field} per action")
    if "final" in e:
        _final(ep, e["final"], tag)
    if "messages" not in e:
        return
    clocks = e["messages"]
    if (
        not isinstance(clocks, dict)
        or "state" in ep.cameras
        or set(clocks) != {"action", "state", *ep.cameras}
    ):
        raise ValueError(f"{tag}: incomplete message clocks or ambiguous camera key")
    for key, pairs in clocks.items():
        if not isinstance(pairs, list):
            raise ValueError(f"{tag}: invalid message clocks")
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(type(x) is int and -(2**63) <= x < 2**63 for x in pair)
            ):
                raise ValueError(f"{tag} {key}: expected [header_ns, record_ns] pairs")
        if any(a[0] >= b[0] for a, b in zip(pairs, pairs[1:])):
            raise ValueError(f"{tag} {key}: non-increasing header stamps")
        if key in ("action", "state"):
            times = ep.time if key == "action" else ep.state_time
            if len(pairs) != len(times) or not np.allclose(
                times, [p[0] / 1e9 for p in pairs], rtol=0, atol=1e-6
            ):
                raise ValueError(f"{tag} {key}: header stamps disagree with acquisition times")


def select_events(events, lo, hi, n):
    """Retain only the events covered by a continuous slice of a converted episode."""
    if not events or (lo == 0 and hi == n):
        return events
    kept = dict(events)
    if hi < n:
        kept.pop("final", None)
        kept["end"] = "truncated"
    for key in ("reward", "discount"):
        if key in events:
            kept[key] = events[key][lo:hi]
    if "messages" in events:
        kept["messages"] = {k: v[lo:hi] for k, v in events["messages"].items()}
    return kept


def compare_events(a, b, label):
    if a.keys() != b.keys():
        raise ValueError(f"{label}: episode event fields changed")
    for key in ("end", "reward", "discount", "messages"):
        if a.get(key) != b.get(key):
            raise ValueError(f"{label}: {key} changed")
    if "final" not in a:
        return
    x, y = a["final"], b["final"]
    if x["state"] != y["state"] or any(abs(x[k] - y[k]) > 1e-6 for k in ("time", "state_time")):
        raise ValueError(f"{label}: final state or time changed")
    for key, cam in x["cameras"].items():
        other = y["cameras"][key]
        if cam["rgb"] != other["rgb"] or abs(cam["time"] - other["time"]) > 1e-6:
            raise ValueError(f"{label}: final {key} RGB or time changed")


EVENTS = "robodatakit/episode_events.parquet"
VERSION = "robodatakit.events/1"


def write_events(root, info, events):
    """Keep LeRobot numeric columns standard. Store one event record per episode."""
    if not any(events):
        return
    import pyarrow as pa
    import pyarrow.parquet as pq

    info["robodatakit_events"] = VERSION
    rows = [json.dumps(e, ensure_ascii=False, allow_nan=False, separators=(",", ":")) for e in events]
    pq.write_table(pa.table({"episode_index": range(len(rows)), "events_json": rows}), root / EVENTS)


def read_events(root, info, converted):
    import pyarrow.parquet as pq

    path = root / EVENTS
    count = info["total_episodes"]
    if not path.exists() and "robodatakit_events" not in info:
        return [{} for _ in range(count)]
    if not converted or info.get("robodatakit_events") != VERSION or not path.is_file():
        raise ValueError("missing or unrecognized episode events")
    table = pq.read_table(path)
    if table.column_names != ["episode_index", "events_json"] or table[
        "episode_index"
    ].to_pylist() != list(range(count)):
        raise ValueError("episode events do not match the trajectory order")
    return [json.loads(x) for x in table["events_json"].to_pylist()]
