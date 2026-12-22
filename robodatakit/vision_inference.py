"""Causal camera and state history for offline comparisons and closed-loop evaluation."""

import base64
from collections import deque
from io import BytesIO

import numpy as np
from PIL import Image
import torch

from .training_eval import offline_metrics
from .vision_features import standardize, encode


def png(array):
    with BytesIO() as buf:
        Image.fromarray(array).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class VisionController:
    """One decision per call. Only current joint readings and the ordered camera views enter."""

    def __init__(self, model, encoder, norm, stats, cfg, meta):
        self.model = model.eval()
        self.encoder = encoder
        self.norm = norm
        self.stats = stats
        self.cfg = cfg
        self.meta = meta
        self.reset()

    def reset(self):
        self.q = deque(maxlen=self.cfg["history"])
        self.x = deque(maxlen=self.cfg["history"])
        self.initial = None
        self.rng = torch.Generator().manual_seed(self.cfg["eval_seed"]).get_state()

    @staticmethod
    def _push(window, observation):
        window.append(observation)
        while len(window) < window.maxlen:
            window.appendleft(observation)
        return torch.stack(list(window)).unsqueeze(0)

    @torch.inference_mode()
    def predict_chunk(self, state, images):
        s = self.stats
        q = torch.as_tensor(np.asarray(state), dtype=torch.float32)
        if q.shape != s["q_mean"].shape or not torch.isfinite(q).all():
            raise ValueError("expected a finite raw state")
        x = None
        if self.encoder is not None:
            size = self.meta["size"]
            if (
                not isinstance(images, np.ndarray)
                or images.dtype != np.uint8
                or images.shape != (len(self.meta["cameras"]), size, size, 3)
            ):
                raise ValueError("expected same ordered uint8 RGB views as training")
            features = encode(self.encoder, images[None], self.cfg["views"])[0]
            x = standardize(features, self.norm)
            if self.initial is None:
                self.initial = x
            if self.cfg["anchor"]:
                x = torch.cat((x, self.initial), -1)
            x = self._push(self.x, x)
        q = self._push(self.q, (q - s["q_mean"]) / s["q_std"])
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(self.rng)
            a = self.model.predict(q, x)[0] * s["u_std"] + s["u_mean"]
            self.rng = torch.random.get_rng_state()
        if not torch.isfinite(a).all():
            raise ValueError("nonfinite command")
        return a.numpy()

    def __call__(self, state, images):
        return self.predict_chunk(state, images)[0]


def measure(data, val, features, controller, trials, trial_seed):
    model = controller.model

    def predict_at(past):
        return model.predict(val.q[past], None if features is None else features[past])

    predictions = []
    metrics = offline_metrics(
        model,
        val,
        controller.stats,
        data.meta["scale"],
        controller.cfg["eval_seed"],
        predict_at=predict_at,
        predictions=predictions,
    )
    offline = rollout = None
    if data.meta["kind"] == "grasp":
        if trials:
            from .vision_rollout import evaluate_grasp

            rollout = evaluate_grasp(controller, size=data.meta["size"], trials=trials, seed=trial_seed)
    else:
        n = int(val.lengths[0])
        offline = dict(
            episode=data.meta["validation_ids"][0],
            images=[[png(view) for view in pair] for pair in data.val_images[:n]],
            target=val.u_raw[:n].tolist(),
            predicted=torch.cat(predictions)[:n].tolist(),
        )
    return dict(metrics=metrics, offline=offline, rollout=rollout)
