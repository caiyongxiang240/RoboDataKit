"""MLflow inference adapter for raw joint histories and optional synchronized camera views."""

import torch

from .stream_train import StreamPolicy


class _Policy:
    def __init__(self, data):
        self.schema = data["schema"]
        self.stats = {k: torch.tensor(v, dtype=torch.float32) for k, v in data["stats"].items()}
        with torch.random.fork_rng(devices=[]):
            self.policy = StreamPolicy(self.schema, data["model"]).eval()
        self.policy.load_state_dict(data["weights"])

    @torch.inference_mode()
    def predict(self, inputs):
        state = torch.as_tensor(inputs["state"])
        obs = (state - self.stats["q_mean"]) / self.stats["q_std"]
        rgb = torch.as_tensor(inputs["rgb"]) if self.schema["cameras"] else None
        if rgb is not None and len(rgb) != len(state):
            raise ValueError("each state history requires one synchronized set of views")
        actions = self.policy.predict(obs, rgb)
        return (actions * self.stats["u_std"] + self.stats["u_mean"]).numpy()


def _load_pyfunc(data_path):
    """Restore just the policy and its channel transforms on the inference host."""
    return _Policy(torch.load(data_path, map_location="cpu", weights_only=True))
