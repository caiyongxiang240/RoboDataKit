"""Offline state-to-action sanity check for physical v0.8 exports.

Run `python examples/offline_baseline.py OUTPUT --replay frame --policy clip`.
Or use `learner = OfflineLearner(model=MeanModel(), replay=EpisodeReplay(seed=7))`,
`metrics = learner.run(output)` and `actions = learner.policy(states)`.

Plugins are independent dataclasses derived from Component. Models implement
fit(states, actions) and predict(states), policies fit(model, training_actions)
and __call__(states), replay samplers sample(training_episodes, count) -> Batch.
Only constructor fields represent configuration. Keep learned values and random
streams outside these fields to make clone() start a fresh experiment.

Each example pairs one observed state with the same frame's command. There are
no padded transitions, rewards, environment rollouts or task-success estimates.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .audit import finite, natural
from .clean_tables import MAP
from .conversion_model import EPS
from .curate_split import _identity, lineage_origins
from .distribution import _read, settings


class Component:
    """Copy constructor options recursively, never a component's fitted state."""

    def clone(self):
        return deepcopy(self)

    def copy(self):
        return self.clone()

    def __copy__(self):
        return self.clone()

    def __deepcopy__(self, memo):
        options = {f.name: deepcopy(getattr(self, f.name), memo) for f in fields(self) if f.init}
        result = type(self)(**options)
        memo[id(self)] = result
        return result


@dataclass
class RidgeModel(Component):
    """Standardize sampled training states. Leave the action intercept unpenalized."""

    alpha: float = 0.01

    def fit(self, states, actions):
        if not finite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive")
        self.mean_ = states.mean(0)
        sigma = states.std(0)
        self.scale_ = np.where(sigma > 1e-10, sigma, 1.0)
        x = (states - self.mean_) / self.scale_
        self.intercept_ = actions.mean(0)
        gram = x.T @ x + self.alpha * np.eye(x.shape[1])
        self.weights_ = np.linalg.solve(gram, x.T @ (actions - self.intercept_))

    def predict(self, states):
        return ((states - self.mean_) / self.scale_) @ self.weights_ + self.intercept_


@dataclass
class MeanModel(Component):
    """Constant control baseline from the same replay distribution."""

    def fit(self, states, actions):
        self.mean_ = actions.mean(0)

    def predict(self, states):
        return np.broadcast_to(self.mean_, (*np.shape(states)[:-1], len(self.mean_)))


@dataclass
class IdentityPolicy(Component):
    def fit(self, model, training_actions):
        self.model_ = model

    def __call__(self, states):
        return self.model_.predict(states)


@dataclass
class ClipPolicy(IdentityPolicy):
    """Clip to configured per-axis bounds or observed training extrema."""

    lower: Sequence[float] | None = None
    upper: Sequence[float] | None = None

    def fit(self, model, training_actions):
        if (self.lower is None) != (self.upper is None):
            raise ValueError("provide both lower and upper")
        lo, hi = (
            (training_actions.min(0), training_actions.max(0))
            if self.lower is None
            else (np.array(self.lower, float), np.array(self.upper, float))
        )
        if (
            lo.shape != training_actions.shape[1:]
            or hi.shape != lo.shape
            or not np.isfinite([lo, hi]).all()
            or np.any(lo > hi)
        ):
            raise ValueError("expected finite ordered bounds for each action axis")
        self.lo_, self.hi_ = lo, hi
        super().fit(model, training_actions)

    def __call__(self, states):
        return np.clip(super().__call__(states), self.lo_, self.hi_)


@dataclass
class Batch:
    q: np.ndarray
    u: np.ndarray
    episode: np.ndarray
    step: np.ndarray


@dataclass
class EpisodeReplay(Component):
    """Sample episodes uniformly with replacement, then a valid local step."""

    seed: int = 42

    def __post_init__(self):
        if not natural(self.seed):
            raise ValueError("seed must be a nonnegative integer")
        self.rng = np.random.default_rng(self.seed)

    def _indices(self, lengths, count):
        rows = self.rng.integers(len(lengths), size=count)
        return rows, self.rng.integers(lengths[rows])

    def sample(self, training_episodes, count):
        if not training_episodes or not natural(count) or not count:
            raise ValueError("replay requires training episodes and a positive count")
        lengths = np.array([len(e["q"]) for e in training_episodes])
        if any(n == 0 or n != len(e["u"]) for n, e in zip(lengths, training_episodes)):
            raise ValueError("each training episode needs aligned states and actions")
        rows, steps = self._indices(lengths, count)
        offsets = np.cumsum(lengths) - lengths
        indices = offsets[rows] + steps
        ids = np.array([e["episode"] for e in training_episodes])
        return Batch(
            np.concatenate([e["q"] for e in training_episodes])[indices],
            np.concatenate([e["u"] for e in training_episodes])[indices],
            ids[rows],
            steps,
        )


@dataclass
class FrameReplay(EpisodeReplay):
    """Give each real training frame equal selection probability."""

    def _indices(self, lengths, count):
        ends = np.cumsum(lengths)
        indices = self.rng.integers(ends[-1], size=count)
        rows = np.searchsorted(ends, indices, side="right")
        return rows, indices - (ends - lengths)[rows]


def _check_state_clock(dataset, episodes):
    # A nearest-neighbour export can contain a measurement made after the command.
    from .convert_lerobot import META

    if not (dataset / META).is_file():
        return
    fields = ["timestamp", "source_timestamp", "state_time"]
    with pq.ParquetFile(dataset / MAP) as pf:
        if not set(fields).issubset(pf.schema_arrow.names):
            raise ValueError("missing converted state clock")
        clocks = pf.read(columns=fields)
    playback, control, state = (clocks[k].to_numpy() for k in fields)
    if not np.array_equal(playback, np.concatenate([ep["t"] for ep in episodes])):
        raise ValueError("state clock does not follow numeric frame order")
    if not np.isfinite([control, state]).all() or (state > control + EPS).any():
        raise ValueError("missing or future state in training data; convert with causal alignment")


def _load(output):
    """Validate split declarations, source IDs and actual per-frame ancestry."""
    root = Path(output)
    report = json.loads((root / "curation.json").read_text(encoding="utf-8"))
    if report.get("schema") != "robodatakit.curation/1" or report["leakage"]["passed"] is not True:
        raise ValueError("expected an audited v0.8 export")
    records = {row["episode"]: row for row in report["episodes"]}
    if len(records) != len(report["episodes"]):
        raise ValueError("duplicate source episode in curation report")
    parts, sources, groups, origins = [], set(), set(), set()
    train_schema = None
    for split in ("train", "validation"):
        dataset = root / split
        summary = report["export"][split]
        ids = report[split + "_ids"]
        info, _, episodes, excluded = _read(dataset, None, settings(None))
        schema = (
            info.get("robot_type"),
            info["fps"],
            info["features"]["observation.state"],
            info["features"]["action"],
        )
        if split == "train":
            train_schema = schema
        elif schema != train_schema:
            raise ValueError("train and validation feature schemas differ")
        if (
            excluded
            or not ids
            or ids != sorted(set(ids))
            or len(ids) != len(episodes)
            or info.get("splits") != {split: f"0:{len(ids)}"}
            or summary["source_ids"] != ids
            or summary["table_audit"] != "PASS"
            or summary["frames"] != info["total_frames"]
            or summary["episodes"] != len(ids)
        ):
            raise ValueError(f"invalid {split} partition or table audit")
        _check_state_clock(dataset, episodes)
        parents = lineage_origins(dataset, info)
        actual = pq.read_table(dataset / MAP, columns=["episode_index", "source_episode"])
        for ep, original in zip(episodes, ids):
            local = ep["episode"]
            row = records[original]
            if (
                row["status"] != split
                or not natural(row["group"])
                or row["frames"] != len(ep["q"])
                or parents.get(local) != row["origin"]
            ):
                raise ValueError(f"inconsistent {split} lineage")
        expected = [ep["episode"] for ep in episodes for _ in ep["q"]]
        if actual["episode_index"].to_pylist() != expected or actual["source_episode"].to_pylist() != [
            ids[i] for i in expected
        ]:
            raise ValueError(f"incorrect {split} source mapping")
        group_ids = {records[i]["group"] for i in ids}
        if sources.intersection(ids) or groups & group_ids or origins.intersection(parents.values()):
            raise ValueError("training and validation have common ancestry")
        sources.update(ids)
        groups.update(group_ids)
        origins.update(parents.values())
        parts.append(episodes)
    # Detect numeric streams copied between splits after the original audit.
    if {_identity(ep) for ep in parts[0]} & {_identity(ep) for ep in parts[1]}:
        raise ValueError("identical numeric trajectories across splits")
    return parts


@dataclass
class OfflineLearner(Component):
    """One reproducible supervised experiment. run() starts replay at its seed."""

    model: Component = field(default_factory=RidgeModel)
    policy: Component = field(default_factory=IdentityPolicy)
    replay: Component = field(default_factory=EpisodeReplay)
    samples: int = 4096

    def run(self, output):
        train, validation = _load(output)
        self.batch_ = self.replay.clone().sample(train, self.samples)
        self.model.fit(self.batch_.q, self.batch_.u)
        self.policy.fit(self.model, np.concatenate([e["u"] for e in train]))
        target = np.concatenate([e["u"] for e in validation])
        prediction = np.asarray(self.policy(np.concatenate([e["q"] for e in validation])))
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError("policy must return one finite action per state")
        error = np.abs(prediction - target)
        return {
            "model": type(self.model).__name__,
            "policy": type(self.policy).__name__,
            "replay": type(self.replay).__name__,
            "samples": self.samples,
            "train_episodes": len(train),
            "validation_episodes": len(validation),
            "validation_frames": len(target),
            "mae_by_axis": error.mean(0).tolist(),
            "mae": float(error.mean()),
        }
