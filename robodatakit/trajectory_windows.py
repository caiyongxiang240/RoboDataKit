"""Construct and stream episode-local windows on the simulated decision clock."""

from collections import deque
from itertools import zip_longest
import re

import numpy as np

_FRONT = "observation.images.front"


def _windows(lengths, history, horizon):
    for name, value in (("history", history), ("horizon", horizon)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    lengths = tuple(lengths)
    if not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("expected positive integer episode lengths")
    for episode, length in enumerate(lengths):
        for i in range(length):
            past = list(range(max(0, i + 1 - history), i + 1))
            targets = list(range(i, min(i + horizon, length)))
            yield dict(
                episode_index=episode,
                frame_index=i,
                history=[-1] * (history - len(past)) + past,
                horizon=targets + [-1] * (horizon - len(targets)),
            )


def window_rows(lengths, *, history=4, horizon=6):
    """Index every decision. Both the final observation and the first label belong to the anchor."""
    return list(_windows(lengths, history, horizon))


def validate_windows(rows, lengths, *, history=4, horizon=6):
    """Reject changed indices, future observations, missing anchors and extra columns."""
    expected = _windows(lengths, history, horizon)
    for index, (row, ref) in enumerate(zip_longest(rows, expected)):
        if ref is None or not isinstance(row, dict) or row.keys() != ref.keys():
            raise ValueError(f"unexpected or incomplete window at row {index}")
        for key, value in ref.items():
            item = row[key]
            # A boolean or a floating-point number can compare equal to an integer index.
            if (
                type(item) is not type(value)
                or (isinstance(item, list) and any(type(i) is not int for i in item))
                or item != value
            ):
                raise ValueError(f"invalid window {key} at row {index}")


def _episodes(splits, count, split):
    if not isinstance(splits, dict) or set(splits) != {"train", "validation"} or split not in splits:
        raise ValueError("expected train and validation splits")
    bounds = {}
    for name, span in splits.items():
        if not isinstance(span, str) or not re.fullmatch(r"[0-9]+:[0-9]+", span):
            raise ValueError("expected start:stop episode splits")
        bounds[name] = tuple(map(int, span.split(":")))
    (a, b), (c, d) = sorted(bounds.values())
    if not (a == 0 < b == c < d == count):
        raise ValueError("episode splits must be disjoint, nonempty and exhaustive")
    return range(*bounds[split])


def iter_windows(dataset, rows, *, split="train", history=4, horizon=6):
    """Read verified trajectories once per selected clip. True masks identify real decisions.

    The sidecar describes all episodes. Validate it in full before exposing a sample,
    then derive slices from the anchor so that a padding sentinel can never index data.
    """
    lengths = [len(ep.time) for ep in dataset.episodes]
    validate_windows(rows, lengths, history=history, horizon=horizon)
    for k in _episodes(dataset.meta["splits"], len(lengths), split):
        ep, n = dataset.episodes[k], lengths[k]
        if ep.state.ndim != 2 or len(ep.state) != n or ep.action.shape != (n, 3):
            raise ValueError(f"episode {k} needs aligned states and three activity channels")
        camera = ep.cameras[_FRONT]
        blank = np.zeros(camera.shape, dtype=np.uint8)
        images = deque([blank] * (history - 1), maxlen=history)
        for i, frame in zip_longest(range(n), camera.frames()):
            if i is None or frame is None:
                raise ValueError(f"RGB clip length differs from decision count in episode {k}")
            _, rgb = frame
            if rgb.shape != camera.shape or rgb.dtype != np.uint8:
                raise ValueError(f"unexpected RGB frame in episode {k}")
            # Some decoders reuse a single image buffer across calls.
            images.append(rgb.copy())
            seen = min(history, i + 1)
            labels = min(horizon, n - i)
            states = np.zeros((history, ep.state.shape[1]), dtype=np.float32)
            actions = np.zeros((horizon, 3), dtype=np.float32)
            states[-seen:] = ep.state[i + 1 - seen : i + 1]
            actions[:labels] = ep.action[i : i + labels]
            yield {
                _FRONT: np.stack(images).transpose(0, 3, 1, 2),
                "observation.state": states,
                "action": actions,
                "observation_mask": np.arange(history) >= history - seen,
                "action_mask": np.arange(horizon) < labels,
            }


def history_overlap(dataset, *, history):
    """Count validation anchors whose complete model input also occurs in training.

    Hash each decoded view and float32 state once. The number of real observations
    in the buffer uniquely determines the padding mask. Labels play no role.
    """
    from hashlib import sha256

    train = set()
    matches = 0
    for split in ("train", "validation"):
        for i in _episodes(dataset.meta["splits"], len(dataset.episodes), split):
            episode = dataset.episodes[i]
            recent = deque(maxlen=history)
            for state, (_, pixels) in zip(episode.state, episode.cameras[_FRONT].frames()):
                key = sha256(pixels.tobytes())
                key.update(state.astype("<f4", copy=False).tobytes())
                recent.append(key.digest())
                signature = sha256(b"".join(recent)).digest()
                if split == "train":
                    train.add(signature)
                elif signature in train:
                    matches += 1
    return matches
