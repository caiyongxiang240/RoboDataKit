"""Bind human instructions and complete action chunks to causal RGB observations."""

from __future__ import annotations

import numpy as np
import torch


def instruction(value):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("supply a nonempty instruction for every episode")
    return value.strip()


def labels(meta, prompts):
    ids = [str(i) for split in ("train", "validation") for i in meta[split + "_ids"]]
    if isinstance(prompts, str):
        prompts = dict.fromkeys(ids, prompts)
    if len(set(ids)) != len(ids) or not isinstance(prompts, dict) or set(prompts) != set(ids):
        raise ValueError("instruction keys must match all original train and validation IDs exactly")
    return {key: instruction(prompts[key]) for key in ids}


def _bounds(train, key):
    values = np.concatenate([episode[key] for episode in train])
    if values.shape[1] < 1:
        raise ValueError("empty feature vector")
    return [values.min(0).tolist(), values.max(0).tolist()]


def schema(corpus, cameras, horizon):
    m = corpus.meta
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    views = list(m["cameras"] if cameras is None else cameras)
    if not views or len(set(views)) != len(views) or not set(views) <= set(m["cameras"]):
        raise ValueError(f"choose distinct cameras from {m['cameras']}")
    spec = dict(
        kind=m["kind"],
        size=m["size"],
        cameras=views,
        fps=m["fps"],
        states=m["states"],
        actions=m["actions"],
        horizon=horizon,
        state_bounds=_bounds(corpus.train, "q"),
        action_bounds=_bounds(corpus.train, "u"),
    )
    if m["kind"] == "grasp":
        from .vision_corpus import validate_grasp

        validate_grasp(m)
        spec["task"] = {k: m[k] for k in ("scene", "horizon", "lift", "hold_steps")}
    return spec


def normalize(values, bounds):
    low, high = np.asarray(bounds, dtype=np.float32)
    width = high - low
    scaled = 2 * (values - low) / np.where(width > 0, width, 1) - 1
    return np.where(width > 0, scaled.clip(-1, 1), 0).astype(np.float32)


def decode(prediction, spec, count):
    expected = (count, spec["horizon"], len(spec["actions"]))
    if tuple(prediction.shape) != expected or not torch.isfinite(prediction).all():
        raise ValueError(f"expected finite predictions of shape {expected}")
    action = prediction.detach().float().cpu().numpy().clip(-1, 1)
    low, high = np.asarray(spec["action_bounds"], dtype=np.float32)
    return low + (action + 1) * 0.5 * (high - low)


def inputs(images, states, instructions, spec, device):
    n = len(instructions)
    size = spec["size"]
    if images.dtype != np.uint8 or images.shape != (n, len(spec["cameras"]), size, size, 3):
        raise ValueError("expected uint8 RGB observations in the configured view order and image size")
    if states.shape != (n, len(spec["states"])) or not np.isfinite(states).all():
        raise ValueError("invalid state dimension or nonfinite state")
    return dict(
        images=torch.as_tensor(images, device=device),
        state=torch.as_tensor(normalize(states, spec["state_bounds"]), device=device),
        instruction=[instruction(text) for text in instructions],
    )


class Windows:
    """One row per decision with a complete target inside the same episode."""

    def __init__(self, corpus, spec, prompts, split):
        self.spec = spec
        self.images = corpus.images if split == "train" else corpus.val_images
        self.views = [corpus.meta["cameras"].index(c) for c in spec["cameras"]]
        self.episodes = getattr(corpus, split)
        self.rows = []
        self.prompts = []
        offset = 0
        for i, (ident, episode) in enumerate(zip(corpus.meta[split + "_ids"], self.episodes)):
            length = len(episode["u"])
            n = length - spec["horizon"] + 1
            if n < 1:
                raise ValueError(f"episode {ident} is shorter than the requested action horizon")
            self.prompts.append(prompts[str(ident)])
            self.rows.extend((i, t, offset + t) for t in range(n))
            offset += length

    def batch(self, indices, device, *, training=False):
        rows = [self.rows[i] for i in indices]
        frames = self.images[np.array([f for _, _, f in rows])[:, None], self.views]
        states = np.stack([self.episodes[i]["q"][t] for i, t, _ in rows])
        batch = inputs(frames, states, [self.prompts[i] for i, _, _ in rows], self.spec, device)
        target = np.stack([self.episodes[i]["u"][t : t + self.spec["horizon"]] for i, t, _ in rows])
        if training:
            batch["action"] = torch.as_tensor(
                normalize(target, self.spec["action_bounds"]), device=device
            )
        return batch, target
