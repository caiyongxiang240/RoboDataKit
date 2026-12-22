"""Verify v0.4 snapshots against the available raw episode and detector output."""

import hashlib
import json
from pathlib import Path

from .audit import finite, natural
from .replay import _attach_review, _camera, _traces


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key in review JSON")
    return obj


def read_reviews(paths):
    result = {}
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for path in paths:
        raw = Path(path).read_bytes()
        doc = json.loads(raw, object_pairs_hook=_unique)
        json.dumps(doc, allow_nan=False)
        if (
            not isinstance(doc, dict)
            or doc.get("schema") != "robodatakit.review/1"
            or not natural(doc.get("episode"))
            or not isinstance(doc.get("config"), dict)
            or not isinstance(doc.get("events"), list)
        ):
            raise ValueError(f"{path}: expected a complete v0.4 review snapshot")
        ep = doc["episode"]
        if ep in result:
            raise ValueError(f"duplicate review for episode {ep}; choose one snapshot")
        result[ep] = (doc, hashlib.sha256(raw).hexdigest())
    if not result:
        raise ValueError("at least one review JSON is required")
    return result


def verify_snapshot(
    root, info, meta, doc, keys, digests, *, tolerance=0.2, max_skew_ms=None, config=None
):
    """Repeat the v0.4 scan, including PTS and original shard digests, without JPEGs."""
    ep = meta["episode_index"]
    if config is None:
        config = doc["config"]
    elif config != doc["config"]:
        raise ValueError(f"episode {ep}: detector settings differ from the review")
    data = _traces(root, info, meta, tolerance, config)
    if data["frames"] != list(range(meta["length"])):
        raise ValueError(f"episode {ep}: missing frames, refusing to cut by row position")
    data["cameras"] = [_camera(root, info, meta, k, data["times"], None, max_skew_ms) for k in keys]
    _attach_review(root, data, config, digests)
    run = data["review"]["run_id"]
    if doc.get("run_id") != run or doc["episode"] != ep:
        raise ValueError(
            f"episode {ep}: run_id mismatch. Check source, cameras, tolerance, "
            "skew and the original --trajectory JSON (1 vs 1.0)"
        )
    expected = {e["id"]: e for e in data["review"]["events"]}
    seen = set()
    for event in doc["events"]:
        if not isinstance(event, dict):
            raise ValueError("expected a review event object")
        eid, axes, decision = event.get("id"), event.get("axes"), event.get("review")
        a, b = event.get("frame"), event.get("end_frame")
        if (
            not isinstance(eid, str)
            or eid in seen
            or not natural(event.get("episode"))
            or event["episode"] != ep
            or not natural(a)
            or not natural(b)
            or not a <= b < meta["length"]
            or not isinstance(axes, list)
            or not axes
            or not all(natural(axis) for axis in axes)
            or not isinstance(decision, dict)
            or not isinstance(decision.get("note"), str)
        ):
            raise ValueError(f"episode {ep}: invalid or duplicate review event")
        seen.add(eid)
        for slot, clock, frame in (("slot", "start_s", a), ("end_slot", "end_s", b)):
            if (
                not natural(event.get(slot))
                or event[slot] != frame
                or not finite(event.get(clock))
                or abs(event[clock] - data["times"][frame]) > 1e-8
            ):
                raise ValueError(f"{eid}: frame and timestamp disagree")
        if event.get("rule") == "manual":
            if (
                len(axes) != 1
                or axes[0] >= len(data["axes"])
                or eid != f"{run}:{ep}:{a}:{b}:manual:{axes[0]}"
                or event.get("axis_names") != [data["axes"][axes[0]]]
            ):
                raise ValueError(f"{eid}: invalid manual annotation")
        else:
            original = expected.pop(eid, None)
            if original is None or any(
                original[k] != event.get(k)
                for k in ("rule", "frame", "end_frame", "axes", "axis_names", "values", "limits")
            ):
                raise ValueError(f"{eid}: review event differs from the detector")
    if expected:
        raise ValueError(f"episode {ep}: missing {len(expected)} automatic review events")
