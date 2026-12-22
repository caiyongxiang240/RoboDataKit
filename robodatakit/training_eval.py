"""Evaluate first-step and masked action chunks. Evaluation must not advance training RNG."""

from contextlib import contextmanager
import numpy as np
import torch


@contextmanager
def evaluation(model, seed):
    was_training = model.training
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(seed)
            model.eval()
            yield
    finally:
        model.train(was_training)


def offline_metrics(model, windows, stats, scale, seed=1234, *, predict_at=None, predictions=None):
    """All starts; a valid (start, offset, axis) triple contributes once to chunk_nmae."""
    h, d = windows.horizon, len(scale)
    absolute = torch.zeros(h, d, dtype=torch.float64)
    counts = torch.zeros(h, dtype=torch.long)
    scale = torch.tensor(scale, dtype=torch.float64)
    with evaluation(model, seed):
        for idx in torch.arange(len(windows)).split(256):
            past, future, valid = windows.indices(idx)
            estimates = model.predict(windows.q[past]) if predict_at is None else predict_at(past)
            pred = estimates * stats["u_std"] + stats["u_mean"]
            if predictions is not None:
                predictions.append(pred[:, 0].detach().cpu().clone())
            target = windows.u_raw[future]
            if pred.shape != target.shape or not torch.isfinite(pred).all():
                raise ValueError("expected finite action chunks shaped [batch,horizon,action_dim]")
            error = torch.abs(pred.double() - target.double()).masked_fill(~valid[..., None], 0)
            absolute += error.sum(0)
            counts += valid.sum(0)
    axis = absolute[0] / counts[0]
    normalized = (absolute / scale).mean(1)
    return dict(
        mae=float(axis.mean()),
        nmae=float((axis / scale).mean()),
        chunk_nmae=float(normalized.sum() / counts.sum()),
        mae_by_axis=axis.tolist(),
        nmae_by_offset=[float(v / c) if c else None for v, c in zip(normalized, counts)],
        valid_by_offset=counts.tolist(),
    )


class ChunkPolicy:
    """Raw CPU inference. The diffusion stream advances privately and can be reset."""

    def __init__(self, model, stats, history, seed):
        self.model = model.eval()
        self.stats = stats
        self.history = history
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = torch.Generator().manual_seed(self.seed).get_state()

    @torch.inference_mode()
    def predict_chunk(self, histories):
        x = torch.as_tensor(np.asarray(histories), dtype=torch.float32)
        stats = self.stats
        if (
            x.ndim != 3
            or x.shape[1:] != (self.history, len(stats["q_mean"]))
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected finite raw observation histories")
        x = (x - stats["q_mean"]) / stats["q_std"]
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(self.rng)
            raw = self.model.predict(x) * stats["u_std"] + stats["u_mean"]
            self.rng = torch.random.get_rng_state()
        if not torch.isfinite(raw).all():
            raise ValueError("nonfinite policy prediction")
        return raw.numpy()

    def __call__(self, histories):
        return self.predict_chunk(histories)[:, 0]


def validate_rollout(data, cfg):
    if not cfg["rollout"]:
        return None
    from .reach import ROBOT_TYPE, STATE_NAMES, ACTION_NAMES, FPS

    if (
        data.schema["robot"] != ROBOT_TYPE
        or data.schema["fps"] != FPS
        or tuple(data.schema["state"].get("names") or ()) != STATE_NAMES
        or tuple(data.names) != ACTION_NAMES
    ):
        raise ValueError("closed-loop simulation is only supported on the point-reach fixture")


def rollout(model, stats, data, cfg):
    if not cfg["rollout"]:
        return None
    validate_rollout(data, cfg)
    from .reach import evaluate_reach

    with evaluation(model, cfg["eval_seed"]):
        return evaluate_reach(
            ChunkPolicy(model, stats, cfg["history"], cfg["eval_seed"]),
            history=cfg["history"],
            seed=cfg["rollout_seed"],
            trials=cfg["trials"],
        )
