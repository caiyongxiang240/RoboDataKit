"""Low-rank updates for explicitly selected PyTorch linear projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Linear):
    """Keep the original weight, bias and projection dimensions visible to attention code."""

    def __init__(self, layer, rank, alpha):
        nn.Module.__init__(self)
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.weight = layer.weight
        self.register_parameter("bias", layer.bias)
        self.scale = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, layer.in_features, device=layer.weight.device))
        self.up = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(x.float(), self.down), self.up) * self.scale
        return base + update.to(base.dtype)


def inject(model, targets, rank, alpha):
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("rank and alpha must be positive and finite")
    layers = dict(model.named_modules())
    if (
        not targets
        or len(set(targets)) != len(targets)
        or any(type(layers.get(key)) is not nn.Linear for key in targets)
    ):
        raise ValueError("expected distinct linear LoRA targets")
    model.requires_grad_(False)
    for key in targets:
        parent, _, name = key.rpartition(".")
        setattr(layers[parent], name, LowRankLinear(layers[key], rank, alpha))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(params) != 2 * len(targets):
        raise ValueError("each projection must contribute exactly two trainable factors")
    return params
