"""Evaluate a local mobile SmolVLA adapter with one causal state feature ablated."""

from __future__ import annotations

import numpy as np

from .scenario import ACTIONS, SENSOR_HZ

_WINDOW = 2 * SENSOR_HZ
_NO_TRACK = (_WINDOW + 1) / SENSOR_HZ


def _state(states, times, mode):
    """Reconstruct only the elapsed-time channel from the supplied window."""
    if (
        states.ndim != 2
        or not 1 <= len(states) <= _WINDOW + 1
        or states.shape[1] != 4
        or times.shape != (len(states),)
        or not np.isfinite(states).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not np.isin(states[:, :2], (0, 1)).all()
    ):
        raise ValueError("expected a chronological window of one to 31 four-channel observations")
    elapsed = 0.0 if states[-1, 0] else _NO_TRACK
    if mode == "history" and elapsed:
        previous = np.flatnonzero(states[:-1, 0])
        if len(previous):
            age = times[-1] - times[previous[-1]]
            if age <= 2.0 + 1e-9:
                elapsed = age
    return np.array([*states[-1], elapsed], dtype=np.float32)


def _rng_scope(device):
    """Save the CPU and active accelerator streams across paired policy calls."""
    import torch

    if device == "mps":
        return torch.random.fork_rng(devices=[0], device_type="mps")
    return torch.random.fork_rng(devices=[])


class SmolActivity:
    """Share immutable weights while keeping each arm's flow samples independent."""

    def __init__(self, policy, mode):
        from .vla_scenario import APPROACH, CAMERA, STATES, SURVEY

        if mode not in ("current", "history"):
            raise ValueError("choose current or history")
        expected = dict(
            kind="scenario",
            cameras=[CAMERA],
            size=48,
            states=STATES,
            actions=list(ACTIONS),
            horizon=1,
            fps=SENSOR_HZ,
        )
        report = policy.report
        if (
            report["backend"] != "smolvla"
            or any(policy.spec.get(k) != v for k, v in expected.items())
            or set(report["instructions"].values()) != {APPROACH, SURVEY}
        ):
            raise ValueError("expected a SmolVLA adapter trained on the mobile activity schema")
        self._policy, self.mode = policy, mode
        keys = (
            "backend",
            "seed",
            "steps",
            "trainable",
            "total",
            "base",
            "corpus",
            "version",
            "rank",
            "alpha",
            "batch_size",
            "lr",
            "train_windows",
        )
        self.report = {k: report[k] for k in keys}
        self.report.update(mode=mode, device=str(policy.device), no_track_s=_NO_TRACK)
        self.reset()

    def with_mode(self, mode):
        return SmolActivity(self._policy, mode)

    def _save_rng(self):
        import torch

        self._cpu = torch.get_rng_state()
        if self.report["device"] == "mps":
            self._mps = torch.mps.get_rng_state()

    def reset(self):
        with _rng_scope(self.report["device"]):
            self._policy.reset()
            self._save_rng()

    def predict(self, images, states, times, instruction):
        import torch

        from .vla_scenario import APPROACH, SURVEY

        state = _state(states, times, self.mode)
        if images.shape != (len(states), 48, 48, 3) or images.dtype != np.uint8:
            raise ValueError("expected one aligned 48 × 48 RGB image per observation")
        if instruction not in (APPROACH, SURVEY):
            raise ValueError("expected an approach or survey instruction")
        with _rng_scope(self.report["device"]):
            torch.set_rng_state(self._cpu)
            if self.report["device"] == "mps":
                torch.mps.set_rng_state(self._mps)
            # The shared decoder copies scores to the CPU before returning.
            scores = self._policy.predict(images[-1:], state, instruction)
            self._save_rng()
        if scores.shape != (1, len(ACTIONS)) or not np.isfinite(scores).all():
            raise ValueError("expected one finite score for each mobile activity")
        return ACTIONS[int(scores[0].argmax())]


def load_policy(adapter, source, *, corpus_digest, mode="history", device="cpu"):
    """Verify the local adapter, base weights and training corpus before evaluation."""
    from . import vla

    if device not in ("cpu", "mps"):
        raise ValueError("choose cpu or mps")
    with _rng_scope(device):
        policy = vla.load_policy(adapter, source=source, device=device)
    if policy.report["corpus"] != corpus_digest:
        raise ValueError("SmolVLA and the comparison data must use the same training corpus")
    return SmolActivity(policy, mode)
