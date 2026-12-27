"""A small CPU control with fixed image, instruction and state features."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F


def _text(texts, device):
    # Signed feature hashing needs no vocabulary fitted to validation instructions.
    rows = torch.zeros(len(texts), 64)
    for i, text in enumerate(texts):
        for word in text.casefold().split():
            a, b = hashlib.sha256(word.encode()).digest()[:2]
            rows[i, a % 64] += 1 if b < 128 else -1
    return F.normalize(rows, dim=-1).to(device)


def _moments(images):
    pixels = images.float() / 255
    # Measure where each channel dominates the other two.
    weights = (pixels - pixels.mean(-1, keepdim=True) - 0.08).relu()
    axis = torch.linspace(-1, 1, pixels.shape[2], device=pixels.device)
    total = weights.sum((2, 3)).clamp_min(1e-6)
    x = (weights * axis[None, None, None, :, None]).sum((2, 3)) / total
    y = (weights * axis[None, None, :, None, None]).sum((2, 3)) / total
    return torch.cat((x, y, pixels.mean((2, 3))), dim=-1).flatten(1)


class Reference(nn.Module):
    """Use radial basis functions of the last scalar to condition the readout."""

    def __init__(self, *, cameras, state_dim, action_dim, horizon):
        super().__init__()
        self.horizon = horizon
        self.readout = nn.Linear(
            (state_dim + 9 * len(cameras) + 65) * 13, action_dim * horizon, bias=False
        )
        nn.init.zeros_(self.readout.weight)
        self.register_buffer("centers", torch.linspace(-1, 1, 13))

    def forward(self, batch):
        q = batch["state"]
        language = _text(batch["instruction"], q.device)
        x = torch.cat([torch.ones_like(q[:, :1]), q, _moments(batch["images"]), language], dim=1)
        basis = torch.softmax(-60 * (q[:, -1:] - self.centers) ** 2, dim=1)
        features = (x.unsqueeze(-1) * basis.unsqueeze(1)).flatten(1)
        return self.readout(features).view(len(q), self.horizon, -1)


class Backend:
    targets = ("readout",)

    def __init__(self, device, **options):
        self.model = Reference(**options).to(device)

    def predict(self, batch):
        return self.model(batch)

    def loss(self, batch):
        return F.mse_loss(self.predict(batch), batch["action"])
