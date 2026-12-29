"""Fit two equal-capacity activity classifiers with and without prior track evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scenario import ACTIONS, SENSOR_HZ
from .vision_corpus import _digest
from .vla_scenario import APPROACH, CAMERA, STATES, SURVEY

_SIZE = 48
_PAST = 2 * SENSOR_HZ
_HIDDEN = 16
_BATCH = 64
_STEPS = 160
_LR = 0.025


def _features(images, states, times, instruction, mode):
    """Use the current view and three intervals of earlier evidence in physical time."""
    n = len(times)
    if (
        not 1 <= n <= _PAST + 1
        or images.shape != (n, _SIZE, _SIZE, 3)
        or images.dtype != np.uint8
        or states.shape != (n, 4)
        or times.shape != (n,)
        or not np.isfinite(states).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("expected a chronological window of 1 to 31 aligned RGB and state observations")
    if instruction not in (APPROACH, SURVEY):
        raise ValueError("expected an approach or survey instruction")
    tracked, measured, distance, bearing = states[-1]
    color = images[-1].mean(axis=(0, 1)) / 255
    color -= color.mean()
    prompt = 1.0 if instruction == APPROACH else -1.0
    x = np.array([tracked, measured, distance / 4.0, bearing, *color, prompt, 0.0, 0.0, 0.0])
    if mode == "history":
        # Pool detection evidence over nested windows. Exclude the current observation.
        age = (times[-1] - times[:-1]) * SENSOR_HZ
        tracked_age = age[states[:-1, 0] > 0]
        if len(tracked_age):
            x[8:] = tracked_age[-1] <= np.array([10, 20, _PAST]) + 1e-9
    return x


def _examples(corpus, split, mode):
    """Rebuild the observation window at each decision, resetting at every episode."""
    images = corpus.images if split == "train" else corpus.val_images
    rows, labels = [], []
    offset = 0
    for name, episode in zip(corpus.meta[split + "_ids"], getattr(corpus, split)):
        prompt = corpus.meta["instructions"][str(name)]
        # The existing mobile corpus also stores time since tracking in column five.
        # Neither arm sees it. Only observed states can supply memory.
        states = episode["q"][:, :4]
        times = np.arange(len(states)) / SENSOR_HZ
        for end in range(1, len(states) + 1):
            start = max(0, end - _PAST - 1)
            views = images[offset + start : offset + end, 0]
            rows.append(_features(views, states[start:end], times[start:end], prompt, mode))
        labels.extend(episode["u"])
        offset += len(states)
    targets = np.stack(labels)
    if not (np.isin(targets, (0, 1)).all() and (targets.sum(1) == 1).all()):
        raise ValueError("expected one-hot activity labels")
    return np.stack(rows), targets


def _forward(x, weights):
    hidden = np.tanh(x @ weights["w1"] + weights["b1"])
    return hidden, hidden @ weights["w2"] + weights["b2"]


def _train(x, y, weights, batches):
    """Minimize mean cross-entropy with Adam and preselected minibatches."""
    first = {k: np.zeros_like(p) for k, p in weights.items()}
    second = {k: np.zeros_like(p) for k, p in weights.items()}
    for step, batch in enumerate(batches, start=1):
        inputs = x[batch]
        hidden, scores = _forward(inputs, weights)
        prob = np.exp(scores - scores.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        delta = (prob - y[batch]) / len(batch)
        back = (delta @ weights["w2"].T) * (1 - hidden**2)
        gradients = dict(w1=inputs.T @ back, b1=back.sum(0), w2=hidden.T @ delta, b2=delta.sum(0))
        for key, grad in gradients.items():
            first[key] = 0.9 * first[key] + 0.1 * grad
            second[key] = 0.999 * second[key] + 0.001 * grad**2
            mean = first[key] / (1.0 - 0.9**step)
            variance = second[key] / (1.0 - 0.999**step)
            weights[key] -= _LR * mean / (np.sqrt(variance) + 1e-8)


@dataclass
class Activity:
    """A stateless classifier. The caller supplies a causal sensor window at each decision."""

    mode: str
    weights: dict
    report: dict

    def reset(self):
        """The observation window belongs to the episode and no hidden state persists."""

    def predict(self, images, states, times, instruction):
        x = _features(images, states, times, instruction, self.mode)
        _, scores = _forward(x, self.weights)
        return ACTIONS[int(scores.argmax())]


def fit(corpus, *, mode, seed):
    """Train one arm. Equal seeds select the same initial matrices and the same sample order."""
    if mode not in ("current", "history") or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("choose current or history and a nonnegative 63-bit seed")
    corpus.validate()
    m = corpus.meta
    if (
        m["kind"] != "scenario"
        or m["cameras"] != [CAMERA]
        or m["actions"] != list(ACTIONS)
        or m["states"] != STATES
        or m["size"] != _SIZE
        or m["fps"] != SENSOR_HZ
    ):
        raise ValueError("expected the 48 pixel mobile activity corpus at 15 Hz")
    train, labels = _examples(corpus, "train", mode)
    rng = np.random.default_rng(seed)
    weights = dict(
        w1=rng.normal(0, 1 / np.sqrt(train.shape[1]), (train.shape[1], _HIDDEN)),
        b1=np.zeros(_HIDDEN),
        w2=rng.normal(0, 1 / np.sqrt(_HIDDEN), (_HIDDEN, len(ACTIONS))),
        b2=np.zeros(len(ACTIONS)),
    )
    initial = _digest(weights)
    batches = rng.integers(len(train), size=(_STEPS, _BATCH), dtype=np.int64)
    _train(train, labels, weights, batches)
    validation, targets = _examples(corpus, "validation", mode)
    _, scores = _forward(validation, weights)
    correct = scores.argmax(1) == targets.argmax(1)
    report = dict(
        mode=mode,
        seed=seed,
        corpus=corpus.digest,
        initial_sha256=initial,
        batches_sha256=_digest(dict(indices=batches)),
        weights_sha256=_digest(weights),
        trainable=sum(p.size for p in weights.values()),
        linear_macs=weights["w1"].size + weights["w2"].size,
        steps=_STEPS,
        batch_size=_BATCH,
        lr=_LR,
        train_examples=len(train),
        validation_examples=len(validation),
        validation_correct=int(correct.sum()),
        validation_accuracy=float(correct.mean()),
    )
    return Activity(mode, weights, report)
