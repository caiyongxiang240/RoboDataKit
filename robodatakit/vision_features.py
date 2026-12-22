"""Fit an image-only auxiliary task on training observations, then freeze and cache."""

from pathlib import Path
import torch
from torch import nn
from .vision_models import build_encoder


def pixels(images, views):
    # [frames, cameras, height, width, rgb] -> [frames, selected, rgb, height, width]
    return torch.as_tensor(images)[:, views].permute(0, 1, 4, 2, 3)


def warm_start(encoder, images, actions, views, steps):
    """Single-frame action regression, sampling only active cameras in the training split."""
    if not steps:
        return []
    rgb = pixels(images, views)
    head = nn.Linear(encoder.out_dim, actions.shape[-1])
    encoder.train()
    opt = torch.optim.AdamW([*encoder.parameters(), *head.parameters()], lr=0.001)
    trace = []
    for step in range(1, steps + 1):
        idx = torch.randint(len(rgb), (32,))
        v = torch.randint(len(views), (32,))
        pred = head(encoder(rgb[idx, v]))
        loss = (pred - actions[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            trace.append(dict(step=step, loss=loss.item()))
    return trace


@torch.no_grad()
def encode(encoder, images, views):
    rgb = pixels(images, views)
    batch = 16 if encoder.imagenet else 96
    flat = torch.cat([encoder(x) for x in rgb.flatten(0, 1).split(batch)])
    if not torch.isfinite(flat).all():
        raise ValueError("encoder produced nonfinite outputs")
    return flat.reshape(len(rgb), len(views), -1)


def standardize(raw, norm):
    return ((raw - norm["mean"]) / norm["std"]).clamp(-5, 5)


def anchor_features(x, windows, anchor):
    if x is not None and anchor:
        first = windows.start[windows.episode]
        return torch.cat((x, x[first]), dim=-1)
    return x


def prepare_features(cfg, data, train, weights=None):
    """Cached by encoder, active camera order, auxiliary schedule and seed. No validation gradients."""
    if cfg["fusion"] == "state":
        return None, None, None, None, []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["encoder_seed"])
        encoder = build_encoder(
            cfg["encoder"], size=data.meta["size"], weights=Path(weights) if weights else None
        )
        trace = warm_start(encoder, data.images, train.u, cfg["views"], cfg["warmup"])
        encoder.requires_grad_(False).eval()
        x = encode(encoder, data.images, cfg["views"])
        norm = dict(mean=x.mean(0), std=x.std(0, unbiased=False).clamp_min(0.01))
        y = encode(encoder, data.val_images, cfg["views"])
        return encoder, norm, standardize(x, norm), standardize(y, norm), trace
