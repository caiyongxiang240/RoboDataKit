"""RGB encoders, multi-camera fusion, and visual action chunks.

ImageEncoder maps one RGB view [N,3,S,S] to [N,F]. Share it across all
cameras and all times. VisualPolicy accepts aligned [B,T,V,F] embeddings
and [B,T,Dq] states. Cached experiments standardize each camera's features
using the training partition only. ImagePolicy also supports joint training
directly from [B,T,V,3,S,S] images without detached features.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bc_models import build_model


class ResidualBlock(nn.Module):
    """Downsample both paths consistently. GroupNorm has no batch statistics."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1, stride=2, bias=False)

    def forward(self, x):
        return F.gelu(self.main(x) + self.skip(x))


class TinyResNet(nn.Module):
    """Keep 16 spatial locations rather than averaging away the object position."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.GELU(),
            ResidualBlock(8, 8),
            ResidualBlock(8, 16),
            ResidualBlock(16, 16),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def forward(self, x):
        return self.layers(x).flatten(1)


class TinyViT(nn.Module):
    """16x16 patch projection, learned spatial positions, one attention layer."""

    def __init__(self, size):
        super().__init__()
        if size % 16:
            raise ValueError("vit_tiny requires an image size divisible by 16")
        self.grid = size // 16
        self.patches = nn.Conv2d(3, 16, kernel_size=16, stride=16)
        self.position = nn.Parameter(torch.randn(1, self.grid**2, 16) * 0.02)
        self.block = nn.TransformerEncoderLayer(
            d_model=16,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(16)

    def forward(self, x):
        tokens = self.patches(x).flatten(2).transpose(1, 2)
        tokens = self.norm(self.block(tokens + self.position))
        grid = tokens.transpose(1, 2).reshape(len(x), 16, self.grid, self.grid)
        return F.adaptive_avg_pool2d(grid, (4, 4)).flatten(1)


class ImageEncoder(nn.Module):
    """Accept uint8 RGB. Optionally retain an 8x8 RGB skip for small objects."""

    def __init__(self, backbone, name, size, dim, rgb_skip, imagenet):
        super().__init__()
        self.backbone = backbone
        self.name = name
        self.size = size
        self.rgb_skip = rgb_skip
        self.imagenet = imagenet
        self.out_dim = dim + (3 * 8 * 8 if rgb_skip else 0)
        mean = [0.485, 0.456, 0.406] if imagenet else [0.5] * 3
        std = [0.229, 0.224, 0.225] if imagenet else [0.5] * 3
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, rgb):
        if (
            rgb.ndim != 4
            or not len(rgb)
            or rgb.shape[1:] != (3, self.size, self.size)
            or rgb.dtype != torch.uint8
            or rgb.device != self.mean.device
        ):
            raise ValueError("expected uint8 RGB [N,3,size,size] on the encoder device")
        image = rgb.to(self.mean.dtype) / 255
        x = image
        if self.imagenet and self.size != 224:
            # Inputs are already square with the full field of view preserved.
            x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False, antialias=True)
        features = self.backbone((x - self.mean) / self.std)
        if self.rgb_skip:
            thumbnail = F.adaptive_avg_pool2d(image, (8, 8)).flatten(1)
            features = torch.cat([features, thumbnail], dim=-1)
        return features


def build_encoder(name, size=64, weights=None, *, rgb_skip=None):
    """Build a shared encoder without downloading weights.

    For resnet18 and vit_b_16, weights can be a local torchvision ImageNet
    state_dict including the classification layer, removed after loading.
    For tiny encoders, supply a local backbone.state_dict(). None initializes
    random parameters. Set the seed before construction for reproducibility.
    """
    if type(size) is not int or size < 16:
        raise ValueError("image size must be an integer >= 16")
    if rgb_skip is not None and type(rgb_skip) is not bool:
        raise ValueError("rgb_skip must be boolean or None")
    large = name in ("resnet18", "vit_b_16")
    if name == "resnet_tiny":
        net, dim = TinyResNet(), 256
    elif name == "vit_tiny":
        net, dim = TinyViT(size), 256
    elif large:
        from torchvision.models import resnet18, vit_b_16

        if name == "resnet18":
            net = resnet18(weights=None)
            dim = net.fc.in_features
        else:
            net = vit_b_16(weights=None)
            dim = net.hidden_dim
    else:
        raise ValueError("encoder must be resnet_tiny, vit_tiny, resnet18 or vit_b_16")
    if weights is not None:
        state = torch.load(Path(weights), map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
    if name == "resnet18":
        net.fc = nn.Identity()
    elif name == "vit_b_16":
        net.heads = nn.Identity()
    use_skip = not large if rgb_skip is None else rgb_skip
    return ImageEncoder(net, name, size, dim, use_skip, large)


class VisualPolicy(nn.Module):
    """Fuse each time point's ordered camera views with current joint readings.

    Use one consistent camera order for training and inference. The state-only
    ablation bypasses all camera features. Features for attention are indexed by
    learned camera IDs. The query comes from this time point's state alone.
    """

    def __init__(
        self,
        feature_dim,
        views,
        state_dim,
        action_dim,
        history,
        horizon,
        model="act",
        width=32,
        fusion="concat",
        *,
        latent_dim=8,
        kl_weight=0.01,
        diffusion_steps=8,
    ):
        super().__init__()
        if fusion not in ("state", "concat", "attention"):
            raise ValueError("fusion must be state, concat or attention")
        if (
            not all(type(n) is int and n > 0 for n in (feature_dim, views, state_dim, width))
            or width % 4
        ):
            raise ValueError("positive dimensions and width divisible by four required")
        self.feature_dim = feature_dim
        self.views = views
        self.history = history
        self.horizon = horizon
        self.state_dim = state_dim
        self.fusion = fusion
        if fusion == "concat":
            self.projection = nn.Sequential(nn.Linear(views * feature_dim, width), nn.GELU())
        elif fusion == "attention":
            self.projection = nn.Linear(feature_dim, width)
            self.camera = nn.Parameter(torch.randn(1, views, width) * 0.1)
            self.query = nn.Linear(state_dim, width)
            self.attn = nn.MultiheadAttention(width, 4, dropout=0.0, batch_first=True)
        fused_dim = state_dim if fusion == "state" else state_dim + width
        self.head = build_model(
            model, fused_dim, action_dim, history, horizon, width, latent_dim, kl_weight, diffusion_steps
        )

    def fuse(self, q, features):
        parameter = next(self.parameters())
        if (
            q.ndim != 3
            or q.shape[1:] != (self.history, self.state_dim)
            or not len(q)
            or q.dtype != parameter.dtype
            or q.device != parameter.device
            or not torch.isfinite(q).all()
        ):
            raise ValueError("expected finite, aligned joint states [B,T,Dq]")
        if self.fusion == "state":
            return q
        if (
            features is None
            or features.shape != (len(q), self.history, self.views, self.feature_dim)
            or features.dtype != q.dtype
            or features.device != q.device
            or not torch.isfinite(features).all()
        ):
            raise ValueError("expected finite per-view features [B,T,V,F] aligned with states")
        if self.fusion == "concat":
            image = self.projection(features.flatten(2))
        else:
            # Fold time into the batch so attention cannot mix different decisions.
            tokens = self.projection(features.flatten(0, 1)) + self.camera
            query = self.query(q.flatten(0, 1)).unsqueeze(1)
            context, _ = self.attn(query, tokens, tokens, need_weights=False)
            image = context.reshape(len(q), self.history, -1)
        return torch.cat([q, image], dim=-1)

    def loss(self, q, features, actions, valid):
        return self.head.loss(self.fuse(q, features), actions, valid)

    def forward(self, q, features=None):
        return self.head.predict(self.fuse(q, features))

    def predict(self, q, features=None):
        return self(q, features)


class ImagePolicy(nn.Module):
    """Train the shared backbone and fusion network together from raw RGB.

    Supply fresh, trainable modules and optimize ImagePolicy.parameters().
    Use VisualPolicy directly for standardized precomputed features.
    """

    def __init__(self, encoder, policy):
        super().__init__()
        if encoder.out_dim != policy.feature_dim:
            raise ValueError("encoder output width differs from policy feature_dim")
        self.encoder = encoder
        self.policy = policy

    def encode(self, images):
        if self.policy.fusion == "state":
            return None
        if images.ndim != 6 or images.shape[1:3] != (self.policy.history, self.policy.views):
            raise ValueError("expected RGB input [B,T,V,3,size,size]")
        features = self.encoder(images.flatten(0, 2))
        return features.reshape(*images.shape[:3], self.encoder.out_dim)

    def loss(self, q, images, actions, valid):
        return self.policy.loss(q, self.encode(images), actions, valid)

    def forward(self, q, images):
        return self.policy.predict(q, self.encode(images))

    def predict(self, q, images):
        return self(q, images)
