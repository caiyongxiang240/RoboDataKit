"""Index the observable history of each activity decision across benchmark partitions."""

from __future__ import annotations

from base64 import b64decode
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product

import numpy as np

from .batch_store import digest
from .bench_analysis import window_id
from .bench_plan import SPLITS
from .memory_replay import WINDOW
from .scenario import ACTIONS, SENSOR_HZ
from .vision_corpus import _digest
from .vla_scenario import APPROACH, CAMERA, STATES, SURVEY

_PIXELS = 48 * 48 * 3
_RANGE_M = 0.02
_BEARING_RAD = 0.01
_RGB_MAE = 1


@dataclass
class _History:
    views: tuple
    states: np.ndarray
    offsets: tuple
    instruction: str
    view_digest: str
    state_digest: str
    low_information: bool


@dataclass
class _Endpoint:
    group: tuple
    relative: str
    window: str
    count: int


def _validate(frames, views):
    if not frames or any(f["view_sha256"] not in views for f in frames):
        raise ValueError("expected a view for every observation")
    states = np.asarray([f["state"] for f in frames])
    times = np.asarray([f["t"] for f in frames])
    if (
        states.shape != (len(frames), 4)
        or times.shape != (len(frames),)
        or states.dtype.kind not in "iuf"
        or times.dtype.kind not in "iuf"
        or not np.isfinite(states).all()
        or not np.isin(states[:, :2], (0, 1)).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("expected chronological observations with four finite state values")


class Index:
    """Keep one copy of each image and one ordered history per relative input."""

    def __init__(self):
        self._images = {}
        self._history = {}
        self._groups = defaultdict(lambda: defaultdict(Counter))

    def _view(self, raw):
        if len(raw) != _PIXELS:
            raise ValueError("expected a 48 by 48 RGB image")
        key = sha256(raw).hexdigest()
        if key not in self._images:
            pixels = np.frombuffer(raw, np.uint8)
            self._images[key] = pixels, int(pixels.sum())
        return key

    def add_run(self, run, dataset):
        """Count each proposal once, including pending and expired requests."""
        for key, encoded in run["views"].items():
            if self._view(b64decode(encoded, validate=True)) != key:
                raise ValueError("view digest mismatch")
        job = run["job"]
        if job["split"] not in SPLITS or any(
            f["proposal"] is not None and f["proposal"] not in ACTIONS for f in run["frames"]
        ):
            raise ValueError("unknown benchmark split or activity")
        _validate(run["frames"], run["views"])
        return self._episode(run, dataset, job["split"], job["id"], APPROACH)

    def add_corpus(self, corpus, dataset="corpus"):
        """Mirror memory_cpu._examples, which omits the fifth state and resets at episode boundaries."""
        fingerprint = _digest(corpus.arrays())
        if corpus.digest and fingerprint != corpus.digest:
            raise ValueError("activity corpus no longer matches its fingerprint")
        m = corpus.meta
        if (
            m["kind"] != "scenario"
            or m["cameras"] != [CAMERA]
            or m["states"] != STATES
            or m["size"] != 48
            or m["actions"] != list(ACTIONS)
            or m["fps"] != SENSOR_HZ
        ):
            raise ValueError("expected the 48 pixel mobile activity corpus at 15 Hz")
        for split in ("train", "validation"):
            for episode, data in zip(m[split + "_ids"], getattr(corpus, split)):
                if m["instructions"].get(str(episode)) not in (APPROACH, SURVEY):
                    raise ValueError("unknown mobile instruction")
                labels = data["u"]
                if not np.isin(labels, (0, 1)).all() or not (labels.sum(axis=1) == 1).all():
                    raise ValueError("expected one-hot activity labels")
                if not np.isin(data["q"][:, :2], (0, 1)).all():
                    raise ValueError("expected binary tracking and measurement flags")

        rows = []
        for split, images in (("train", corpus.images), ("validation", corpus.val_images)):
            offset = 0
            for episode, data in zip(m[split + "_ids"], getattr(corpus, split)):
                prompt = m["instructions"][str(episode)]
                frames = [
                    dict(
                        t=i / SENSOR_HZ,
                        view_sha256=self._view(images[offset + i, 0].tobytes()),
                        state=q[:4].tolist(),
                    )
                    for i, q in enumerate(data["q"])
                ]
                source = dict(key=digest([fingerprint, split, episode]), frames=frames)
                rows.extend(self._episode(source, dataset, split, episode, prompt, every_frame=True))
                offset += len(frames)
        return rows

    def _episode(self, run, dataset, split, episode, prompt, *, every_frame=False):
        frames = run["frames"]
        rows = []
        for i, frame in enumerate(frames):
            if not every_frame and frame["proposal"] is None:
                continue
            start = max(0, i - WINDOW + 1)
            history = frames[start : i + 1]
            views = tuple(f["view_sha256"] for f in history)
            states = [f["state"] for f in history]
            offsets = tuple(round((f["t"] - history[0]["t"]) * 1e9) for f in history)
            absolute = window_id(run, i)
            relative = digest([prompt, views, states, offsets])
            if relative not in self._history:
                static = len(set(views)) == 1 and not any(s[0] or s[1] for s in states)
                self._history[relative] = _History(
                    views,
                    np.array(states, dtype=float),
                    offsets,
                    prompt,
                    digest(views),
                    digest(states),
                    static,
                )
            entry = self._history[relative]
            self._groups[dataset, split][relative][absolute] += 1
            rows.append(
                dict(
                    dataset=dataset,
                    split=split,
                    episode=episode,
                    trace_key=run["key"],
                    frame=i,
                    start_frame=start,
                    length=len(views),
                    window=absolute,
                    relative=relative,
                    instruction=prompt,
                    view_digest=entry.view_digest,
                    state_digest=entry.state_digest,
                    low_information=entry.low_information,
                )
            )
        return rows

    def _distances(self, a, b):
        delta = np.abs(a.states[:, 2:] - b.states[:, 2:]).max(axis=0)
        if delta[0] > _RANGE_M or delta[1] > _BEARING_RAD:
            return None
        worst = 0
        for left, right in zip(a.views, b.views):
            if left == right:
                continue
            x, sx = self._images[left]
            y, sy = self._images[right]
            # The absolute difference of sums lower-bounds the sum of absolute differences.
            if abs(sx - sy) > _RGB_MAE * _PIXELS:
                return None
            difference = int(np.abs(np.subtract(x, y, dtype=np.int16)).sum())
            if difference > _RGB_MAE * _PIXELS:
                return None
            worst = max(worst, difference)
        return worst / _PIXELS, float(delta[0]), float(delta[1])

    def _near(self):
        # Bucket by exact categorical inputs and cadence, then sweep on peak range.
        # A larger difference in peaks implies at least one failed frame comparison.
        buckets = defaultdict(list)
        for key, entry in self._history.items():
            flags = entry.states[:, :2].astype(np.uint8).tobytes()
            buckets[entry.instruction, entry.offsets, flags].append((entry.states[:, 2].max(), key))
        for group in buckets.values():
            group.sort()
            for i, (peak, left) in enumerate(group):
                for j in range(i + 1, len(group)):
                    other, right = group[j]
                    if other - peak > _RANGE_M:
                        break
                    distances = self._distances(self._history[left], self._history[right])
                    if distances is not None:
                        yield left, right, distances

    def matches(self):
        """Return disjoint pair counts and a reproducible witness for each compressed edge."""
        members = defaultdict(dict)
        groups = []
        for group, histories in sorted(self._groups.items()):
            counts = {key: sum(items.values()) for key, items in histories.items()}
            groups.append(
                dict(
                    dataset=group[0],
                    split=group[1],
                    calls=sum(counts.values()),
                    windows=sum(map(len, histories.values())),
                    relative_windows=len(histories),
                    low_information=sum(
                        n for key, n in counts.items() if self._history[key].low_information
                    ),
                )
            )
            for key, items in histories.items():
                members[key][group] = items

        edges = []

        def emit(kind, left, right, pairs, distances=(0.0, 0.0, 0.0)):
            if left.group > right.group:
                left, right = right, left
            edges.append(
                dict(
                    left_dataset=left.group[0],
                    left_split=left.group[1],
                    left_window=left.window,
                    left_relative=left.relative,
                    left_count=left.count,
                    right_dataset=right.group[0],
                    right_split=right.group[1],
                    right_window=right.window,
                    right_relative=right.relative,
                    right_count=right.count,
                    instruction=self._history[left.relative].instruction,
                    kind=kind,
                    pairs=pairs,
                    image_mae=distances[0],
                    range_m=distances[1],
                    bearing_rad=distances[2],
                )
            )

        for key, partitions in sorted(members.items()):
            for (a, first), (b, second) in combinations(partitions.items(), 2):
                n, m = sum(first.values()), sum(second.values())
                shifted = n * m
                for w in sorted(first.keys() & second.keys()):
                    pairs = first[w] * second[w]
                    emit("exact", _Endpoint(a, key, w, first[w]), _Endpoint(b, key, w, second[w]), pairs)
                    shifted -= pairs
                if shifted:
                    # One witness represents all pairs left after removing equal absolute timestamps.
                    x, y = next((x, y) for x, y in product(sorted(first), sorted(second)) if x != y)
                    emit("relative", _Endpoint(a, key, x, n), _Endpoint(b, key, y, m), shifted)

        for left, right, distances in self._near():
            for (a, first), (b, second) in product(members[left].items(), members[right].items()):
                if a == b:
                    continue
                x = _Endpoint(a, left, min(first), sum(first.values()))
                y = _Endpoint(b, right, min(second), sum(second.values()))
                emit("near", x, y, x.count * y.count, distances)

        kinds = ("exact", "relative", "near")
        edges.sort(
            key=lambda e: (
                e["left_dataset"],
                e["left_split"],
                e["right_dataset"],
                e["right_split"],
                e["kind"],
                e["left_window"],
                e["right_window"],
            )
        )
        return edges, dict(
            groups=groups,
            edges={k: sum(e["kind"] == k for e in edges) for k in kinds},
            pairs={k: sum(e["pairs"] for e in edges if e["kind"] == k) for k in kinds},
            thresholds=dict(range_m=_RANGE_M, bearing_rad=_BEARING_RAD, image_mae=_RGB_MAE),
        )
