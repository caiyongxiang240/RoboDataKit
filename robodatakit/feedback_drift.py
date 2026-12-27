"""Compare raw observations and first commands against a frozen, release-specific reference."""

from collections import deque
from itertools import islice
import json
from pathlib import Path

import numpy as np

from .batch_store import digest
from .deployment import load_release

FORMAT = "robodatakit.feedback-profile/1"


def positive(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def channels(schema):
    return [
        *(f"state_{i}" for i in range(schema["state_dim"])),
        *(f"action_{i}" for i in range(schema["action_dim"])),
        *(f"brightness_{i}" for i in range(len(schema["cameras"]))),
    ]


def features(inputs, action):
    """Use unnormalized values and one mean pixel intensity per named camera."""
    values = [*inputs["state"][0, -1], *action[0, 0]]
    if "rgb" in inputs:
        values.extend(inputs["rgb"][0].mean(axis=(1, 2, 3)))
    return np.asarray(values, dtype=np.float64)


def initial_noise(schema, seed):
    return np.random.default_rng(seed).standard_normal(
        (1, schema["horizon"], schema["action_dim"]), dtype=np.float32
    )


def fit(values, bins):
    """Quantile cuts for continuous channels and a narrow central interval for constants."""
    positive(bins, "bins", 2)
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or len(data) < bins or not np.isfinite(data).all():
        raise ValueError("expected at least one finite sample per requested bin")
    low, high = data.min(), data.max()
    if low == high:
        width = max(1e-6, abs(low) * 1e-5)
        edges = np.array([low - width, high + width])
    else:
        edges = np.unique(np.quantile(data, np.arange(1, bins) / bins))
        # Repeated quantiles on a discrete signal can collapse all cuts to its minimum.
        edges = edges[edges > low]
        if len(edges) == 0:
            edges = np.array([(low + high) / 2])
    indexes = np.searchsorted(edges, data, side="right")
    return dict(edges=edges.tolist(), counts=np.bincount(indexes, minlength=len(edges) + 1).tolist())


def psi(reference, current):
    """Population stability index with a half-count in every bin of each histogram."""

    def proportion(counts):
        counts = np.asarray(counts, dtype=np.float64) + 0.5
        return counts / counts.sum()

    p, q = proportion(reference), proportion(current)
    return float(np.sum((q - p) * np.log(q / p)))


def build_profile(store, version, *, stream, output, backend="onnx", samples=2048, bins=4):
    from .streaming import make_loader

    positive(samples, "samples")
    positive(bins, "bins", 2)
    release = load_release(store, version, backend=backend)
    manifest = release.manifest
    loader = make_loader(stream, stream_id=manifest["stream_id"], batch_size=1, shuffle=0)
    if loader.dataset.manifest["schema"] != manifest["schema"]:
        raise ValueError("release and reference stream schemas differ")
    stats = loader.dataset.stats
    rows = []
    for batch in islice(loader, samples):
        inputs = {"state": (batch["state"] * stats["q_std"] + stats["q_mean"]).numpy()}
        if "rgb" in batch:
            inputs["rgb"] = batch["rgb"].numpy()
        if "noise" in release.inputs:
            inputs["noise"] = initial_noise(manifest["schema"], int(batch["index"][0]))
        rows.append(features(inputs, release.predict(inputs)))
    if len(rows) < bins:
        raise ValueError("too few reference decisions for the requested number of bins")
    columns = zip(channels(manifest["schema"]), np.stack(rows).T)
    profile = dict(
        format=FORMAT,
        release=version,
        stream_id=manifest["stream_id"],
        backend=backend,
        samples=len(rows),
        channels={k: fit(v, bins) for k, v in columns},
    )
    profile["id"] = digest(profile)
    with Path(output).open("x", encoding="utf-8") as handle:
        json.dump(profile, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return profile


def read_profile(path, manifest, backend):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(profile, dict)
        or profile.get("format") != FORMAT
        or profile.get("id") != digest({k: v for k, v in profile.items() if k != "id"})
        or profile["release"] != manifest["id"]
        or profile["stream_id"] != manifest["stream_id"]
        or profile["backend"] != backend
        or set(profile["channels"]) != set(channels(manifest["schema"]))
    ):
        raise ValueError("drift profile differs from the requested release or backend")
    positive(profile["samples"], "reference samples", 2)
    for field in profile["channels"].values():
        edges, counts = field["edges"], field["counts"]
        if (
            not edges
            or not np.isfinite(edges).all()
            or not (np.diff(edges) > 0).all()
            or len(counts) != len(edges) + 1
            or any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) != profile["samples"]
        ):
            raise ValueError("invalid reference histogram")
    return profile


class Window:
    """Update one bin per field and expire one observation in constant time per field."""

    def __init__(self, profile, schema, *, size, threshold, persistence):
        self.size = positive(size, "window", 2)
        self.persistence = positive(persistence, "persistence")
        if type(threshold) not in (float, int) or not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        self.threshold = threshold
        self.fields = {key: profile["channels"][key] for key in channels(schema)}
        self.reset()

    def reset(self):
        self.rows = deque()
        self.counts = {k: np.zeros(len(v["counts"]), dtype=np.int64) for k, v in self.fields.items()}
        self.streak = {k: 0 for k in self.fields}

    def update(self, row):
        if len(row) != len(self.fields) or not np.isfinite(row).all():
            raise ValueError("invalid monitoring features")
        if len(self.rows) == self.size:
            for key, i in self.rows.popleft().items():
                self.counts[key][i] -= 1
        indexes = {}
        for (key, field), value in zip(self.fields.items(), row):
            i = np.searchsorted(field["edges"], value, side="right")
            self.counts[key][i] += 1
            indexes[key] = i
        self.rows.append(indexes)
        if len(self.rows) < self.size:
            return {}, []
        scores = {k: psi(v["counts"], self.counts[k]) for k, v in self.fields.items()}
        for key, score in scores.items():
            self.streak[key] = self.streak[key] + 1 if score >= self.threshold else 0
        # Fire once per sustained excursion of the same channel.
        return scores, [key for key, count in self.streak.items() if count == self.persistence]
