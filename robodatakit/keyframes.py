"""Select synchronized, traceable observations from one complete replay."""

from base64 import b64decode
from io import BytesIO

import numpy as np

from .audit import finite, natural


def _increasing(clock, count):
    return (
        len(clock) == count
        and all(finite(t) and t >= 0 for t in clock)
        and all(float(a) < float(b) for a, b in zip(clock, clock[1:]))
    )


def _check_replay(data):
    n = len(data["frames"])
    if (
        not n
        or data.get("missing_rows")
        or any(not natural(f) or f != i for i, f in enumerate(data["frames"]))
        or not _increasing(data["times"], n)
    ):
        raise ValueError("expected complete, contiguous frames with increasing timestamps")
    if not data["cameras"]:
        raise ValueError("keyframes require a camera")
    for view in data["cameras"]:
        if (
            view.get("missing")
            or view.get("invalid_pts")
            or len(view["images"]) != n
            or not all(view["images"])
            or not _increasing(view["pts"], n)
        ):
            raise ValueError(f"{view['key']}: missing image or invalid/reused video timestamp")


def _visual_change(cameras, n):
    from PIL import Image

    scores = np.zeros(n)
    for view in cameras:
        previous = None
        for i, jpeg in enumerate(view["images"]):
            with Image.open(BytesIO(b64decode(jpeg, validate=True))) as image:
                thumb = image.convert("RGB").resize((32, 32), Image.Resampling.BOX)
                rgb = np.asarray(thumb, dtype=np.int16)
            if previous is not None:
                scores[i] = max(scores[i], np.abs(rgb - previous).mean())
            previous = rgb
    peak = scores.max()
    return scores / peak if peak else scores


def _motion_change(data, n):
    scores = np.zeros(n)
    signals = ("q", "u") if "u" in data else ("q",)
    for name in signals:
        values = np.asarray(data[name], dtype=float)
        if values.ndim != 2 or len(values) != n or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError(f"expected complete finite {name} vectors")
        with np.errstate(over="raise"):
            span = np.ptp(values, axis=0)
        # A constant channel contributes zero, including a stationary gripper.
        delta = np.abs(np.diff(values, axis=0)) / np.where(span > 0, span, 1)
        scores[1:] = np.maximum(scores[1:], delta.max(axis=1))
    return scores


def _select(times, change, count):
    n = len(times)
    if count == n:
        selected = dict.fromkeys(range(n), "coverage")
        selected[n - 1] = "end"
        selected[0] = "start"
        return selected

    selected = {0: "start", n - 1: "end"}
    if count == 2:
        return selected
    distance = np.minimum(times - times[0], times[-1] - times)
    gap = (times[-1] - times[0]) / (2 * (count - 1))
    baseline = np.median(change[1:])

    # At most half the interior picks (rounded up) compete on change.
    for i in sorted(range(1, n - 1), key=lambda i: -change[i]):
        if len(selected) >= 2 + (count - 1) // 2 or change[i] <= baseline:
            break
        if distance[i] >= gap:
            selected[i] = "change"
            distance = np.minimum(distance, np.abs(times - times[i]))

    # Spread remaining views in seconds, including quiet stretches after a lift.
    while len(selected) < count:
        i = int(distance.argmax())
        selected[i] = "coverage"
        distance = np.minimum(distance, np.abs(times - times[i]))
    return selected


def select_keyframes(data, budget=8):
    """Keep both endpoints and up to budget-2 interior frames. Equal scores favor earlier frames.

    Each change describes the transition ending at that frame. The largest RGB change
    across cameras is scaled by the clip peak. Joint and action deltas are divided by
    each channel's observed range, then pooled by max. Both scores are relative to
    this episode and carry no probability or task label.
    """
    if not natural(budget) or budget < 2:
        raise ValueError("keyframe budget must be an integer of at least two")
    _check_replay(data)
    times = np.asarray(data["times"], dtype=float)
    n = len(times)
    motion = _motion_change(data, n)
    visual = _visual_change(data["cameras"], n)
    selected = _select(times, (visual + motion) / 2, min(n, budget))
    return [
        dict(
            frame=i,
            time=float(times[i]),
            reason=selected[i],
            visual=float(visual[i]),
            motion=float(motion[i]),
        )
        for i in sorted(selected)
    ]
