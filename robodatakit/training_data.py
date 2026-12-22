"""Audited v0.8 partitions, training-only statistics and episode-local sequence windows."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .audit import finite, natural
from .offline import _load


@dataclass
class Data:
    train: list
    validation: list
    ids: list
    val_ids: list
    scale: list
    names: list
    schema: dict
    orders: dict
    digest: str


def load_data(root):
    """Validate both physical splits, including ancestor IDs. Never read a validation target for scaling."""
    root = Path(root)
    train, validation = _load(root)
    report = json.loads((root / "curation.json").read_text(encoding="utf-8"))
    info = json.loads((root / "train/meta/info.json").read_text(encoding="utf-8"))
    schema = dict(
        robot=info.get("robot_type"),
        fps=info["fps"],
        state=info["features"]["observation.state"],
        action=info["features"]["action"],
    )
    du = train[0]["u"].shape[1]
    names = schema["action"].get("names")
    if not isinstance(names, list) or len(names) != du:
        names = [f"action_{j}" for j in range(du)]
    scale = report["config"]["action_scale"]
    if len(scale) != du or not all(finite(x) and x > 0 for x in scale):
        raise ValueError("expected a fixed positive scale for every action channel")
    ids, val_ids = report["train_ids"], report["validation_ids"]
    orders = {r["method"]: r["ids"] for r in report["methods"]}
    if len(orders) != len(report["methods"]):
        raise ValueError("duplicate selection method in curation.json")
    # Canonical fingerprint of ordered numeric streams and their physical partition mapping.
    digest = hashlib.sha256(json.dumps([schema, ids, val_ids, scale], sort_keys=True).encode())
    for ep in train + validation:
        for key in ("t", "q", "u"):
            a = np.ascontiguousarray(ep[key], dtype="<f8")
            digest.update(np.array(a.shape, dtype="<i8").tobytes())
            digest.update(a.tobytes())
    return Data(train, validation, ids, val_ids, scale, names, schema, orders, digest.hexdigest())


def subset(data, cfg):
    """Select only IDs in the physical training directory. Replay prefixes are nested across budgets."""
    method, n = cfg["method"], cfg["budget"]
    n = len(data.ids) if n is None else n
    if not natural(n) or not 0 < n <= len(data.ids):
        raise ValueError("budget must be within the exported training set")
    if method == "full":
        if n != len(data.ids):
            raise ValueError("use random or a saved selection method for smaller budgets")
        selected = data.ids
    elif method == "random":
        selected = np.random.default_rng(cfg["selection_seed"]).permutation(data.ids)[:n].tolist()
    elif method in data.orders:
        selected = data.orders[method][:n]
    else:
        raise ValueError(f"unknown or unavailable selection method {method}")
    if (
        len(selected) != n
        or not all(natural(i) for i in selected)
        or len(set(selected)) != n
        or not set(selected) <= set(data.ids)
    ):
        raise ValueError(
            "candidate outside physical train split; first export the full deduplicated pool"
        )
    ids = sorted(selected)
    mapping = dict(zip(data.ids, data.train))
    return ids, [mapping[i] for i in ids]


def fit_stats(episodes):
    """Compute population moments on unique training frames, not overlapping or padded windows."""
    result = {}
    for key in ("q", "u"):
        x = np.concatenate([ep[key] for ep in episodes])
        std = x.std(0)
        result[key + "_mean"] = torch.tensor(x.mean(0), dtype=torch.float32)
        result[key + "_std"] = torch.tensor(np.where(std < 1e-7, 1.0, std), dtype=torch.float32)
    return result


class Windows:
    """One causal history per real decision point. Future targets never cross a reset."""

    def __init__(self, episodes, stats, history, horizon):
        if not episodes or min(history, horizon) < 1:
            raise ValueError("nonempty episodes and positive window sizes required")
        self.lengths = torch.tensor([len(e["q"]) for e in episodes], dtype=torch.long)
        if min(self.lengths) < 1 or any(len(e["q"]) != len(e["u"]) for e in episodes):
            raise ValueError("empty or unaligned episodes")
        self.start = self.lengths.cumsum(0) - self.lengths
        self.episode = torch.repeat_interleave(torch.arange(len(episodes)), self.lengths)
        self.step = torch.arange(len(self)) - self.start[self.episode]
        self.history, self.horizon = history, horizon
        self.q = (
            torch.tensor(np.concatenate([e["q"] for e in episodes]), dtype=torch.float32)
            - stats["q_mean"]
        ) / stats["q_std"]
        self.u_raw = torch.tensor(np.concatenate([e["u"] for e in episodes]), dtype=torch.float32)
        self.u = (self.u_raw - stats["u_mean"]) / stats["u_std"]

    def __len__(self):
        return int(self.lengths.sum())

    def indices(self, idx):
        if (
            idx.ndim != 1
            or idx.dtype != torch.long
            or not len(idx)
            or idx.min() < 0
            or idx.max() >= len(self)
        ):
            raise ValueError("invalid window indices")
        e, t = self.episode[idx], self.step[idx, None]
        first = self.start[e, None]
        past = (t + torch.arange(1 - self.history, 1)).clamp_min(0)
        future = t + torch.arange(self.horizon)
        valid = future < self.lengths[e, None]
        # An invalid slot indexes the last in-episode frame, not the next demonstration.
        return first + past, first + torch.minimum(future, self.lengths[e, None] - 1), valid

    def batch(self, idx):
        past, future, valid = self.indices(idx)
        return self.q[past], self.u[future].masked_fill(~valid[..., None], 0.0), valid


class SequenceReplay:
    """Replacement sampling of windows, or shuffled epochs without replacement."""

    def __init__(self, windows, mode, seed):
        if mode not in ("frame", "episode", "shuffle"):
            raise ValueError("replay must be frame, episode or shuffle")
        self.data, self.mode = windows, mode
        self.rng = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.cursor = 0

    def draw(self, count):
        if not natural(count) or count < 1:
            raise ValueError("invalid batch size")
        w = self.data
        if self.mode == "episode":
            ep = torch.randint(len(w.lengths), (count,), generator=self.rng)
            offset = (torch.rand(count, generator=self.rng, dtype=torch.float64) * w.lengths[ep]).long()
            return w.start[ep] + offset
        if self.mode == "frame":
            return torch.randint(len(w), (count,), generator=self.rng)
        blocks = []
        while count:
            if self.cursor == len(self.order):
                self.order = torch.randperm(len(w), generator=self.rng)
                self.cursor = 0
            n = min(count, len(self.order) - self.cursor)
            blocks.append(self.order[self.cursor : self.cursor + n])
            self.cursor += n
            count -= n
        return torch.cat(blocks)

    def state_dict(self):
        return dict(rng=self.rng.get_state(), order=self.order.clone(), cursor=self.cursor)

    def load_state_dict(self, state):
        self.rng.set_state(state["rng"])
        self.order, self.cursor = state["order"].clone(), state["cursor"]
        if len(self.order) not in (0, len(self.data)) or not 0 <= self.cursor <= len(self.order):
            raise ValueError("invalid replay cursor")
