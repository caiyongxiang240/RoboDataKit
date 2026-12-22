"""Small state-only behavior-cloning models with a common action-chunk contract.

Inputs are normalized obs[B,T,Dq] (history ending at the current state),
actions[B,H,Da] (starting at the current command), valid[B,H] (True = real).
Only loss() sees demonstration actions. predict() takes observations alone.
The ACT and diffusion variants teach the objectives on short CPU-friendly
sequences. They omit the camera encoders of the original visuomotor policies.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ChunkModel(nn.Module):
    def __init__(self, state_dim, action_dim, history, horizon):
        super().__init__()
        self.state_dim, self.action_dim = state_dim, action_dim
        self.history, self.horizon = history, horizon

    def _check_obs(self, obs):
        parameter = next(self.parameters())
        if (
            obs.ndim != 3
            or obs.shape[1:] != (self.history, self.state_dim)
            or not len(obs)
            or obs.dtype != parameter.dtype
            or obs.device != parameter.device
            or not torch.isfinite(obs).all()
        ):
            raise ValueError(
                "expected finite observations [B, history, state_dim] matching model dtype and device"
            )

    def forward(self, obs):
        self._check_obs(obs)
        return self._predict(obs)

    def predict(self, obs):
        return self(obs)

    def loss(self, obs, actions, valid):
        self._check_obs(obs)
        if (
            actions.shape != (len(obs), self.horizon, self.action_dim)
            or actions.dtype != obs.dtype
            or valid.shape != actions.shape[:2]
            or valid.dtype != torch.bool
            or actions.device != obs.device
            or valid.device != obs.device
            or not valid.any(dim=1).all()
        ):
            raise ValueError(
                "expected aligned actions [B,H,Da] and boolean valid [B,H], one real step per row"
            )
        # Setting masked cells to zero before any learned operation also protects
        # the CVAE posterior and the diffusion condition from arbitrary pad values.
        clean = actions.masked_fill(~valid.unsqueeze(-1), 0.0)
        if not torch.isfinite(clean).all():
            raise ValueError("non-finite action at a real timestep")
        return self._loss(obs, clean, valid)

    def _loss(self, obs, clean, valid):
        return _masked_mean((self._predict(obs) - clean).square(), valid)


def _masked_mean(error, valid):
    """Normalize over real action scalars, not the padded rectangular batch."""
    return error.masked_fill(~valid.unsqueeze(-1), 0.0).sum() / (valid.sum() * error.size(-1))


class MLPChunk(ChunkModel):
    """Regress a whole chunk from a flattened, chronological history."""

    def __init__(self, state_dim, action_dim, history, horizon, width):
        super().__init__(state_dim, action_dim, history, horizon)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(history * state_dim, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, horizon * action_dim),
        )

    def _predict(self, obs):
        return self.net(obs).reshape(len(obs), self.horizon, self.action_dim)


class TransformerChunk(ChunkModel):
    """Self-attention over observed states, followed by parallel chunk regression."""

    def __init__(self, state_dim, action_dim, history, horizon, width):
        super().__init__(state_dim, action_dim, history, horizon)
        self.input_proj = nn.Linear(state_dim, width)
        self.position = nn.Parameter(torch.randn(1, history, width) * 0.02)
        # Every input token is already observed at decision time.
        self.encoder = nn.TransformerEncoderLayer(
            width,
            nhead=4,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Linear(width, horizon * action_dim)

    def _predict(self, obs):
        history = self.encoder(self.input_proj(obs) + self.position)
        return self.head(history[:, -1]).reshape(len(obs), self.horizon, self.action_dim)


class ACTChunk(ChunkModel):
    """Conditional VAE with learned action queries (Zhao et al., arXiv:2304.13705).

    The posterior here is a compact MLP. Its input includes the validity mask,
    distinguishing padding from a genuine zero-valued command. At inference
    only the observation history and the zero mean of the N(0,I) prior are used.
    """

    def __init__(self, state_dim, action_dim, history, horizon, width, latent_dim, kl_weight):
        super().__init__(state_dim, action_dim, history, horizon)
        self.kl_weight, self.latent_dim = kl_weight, latent_dim
        self.posterior = nn.Sequential(
            nn.Linear(history * state_dim + horizon * (action_dim + 1), width * 2),
            nn.GELU(),
            nn.Linear(width * 2, 2 * latent_dim),
        )
        self.input_proj = nn.Linear(state_dim, width)
        self.latent_proj = nn.Linear(latent_dim, width)
        self.position = nn.Parameter(torch.randn(1, history, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, horizon, width) * 0.1)
        self.decoder = nn.TransformerDecoderLayer(
            width,
            nhead=4,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Linear(width, action_dim)

    def _decode(self, obs, latent):
        states = self.input_proj(obs) + self.position
        memory = torch.cat([self.latent_proj(latent).unsqueeze(1), states], dim=1)
        queries = self.queries + states[:, -1:]
        return self.head(self.decoder(queries, memory))

    def _loss(self, obs, clean, valid):
        features = torch.cat([obs.flatten(1), clean.flatten(1), valid.to(obs.dtype)], dim=1)
        mu, log_var = self.posterior(features).chunk(2, dim=-1)
        log_var = log_var.clamp(-12.0, 8.0)
        latent = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
        reconstruction = _masked_mean((self._decode(obs, latent) - clean).abs(), valid)
        kl = 0.5 * (mu.square() + log_var.exp() - 1 - log_var).sum(dim=-1).mean()
        return reconstruction + self.kl_weight * kl

    def _predict(self, obs):
        return self._decode(obs, obs.new_zeros(len(obs), self.latent_dim))


class DiffusionChunk(ChunkModel):
    """Conditional action diffusion with a short cosine schedule and DDIM (eta=0).

    A time-conditioned MLP predicts velocity v = alpha*eps - sigma*x0.
    Inverting the rotation never divides by a vanishing alpha. Each call to
    predict draws one initial noise tensor. The subsequent steps introduce
    no fresh randomness (arXiv:2202.00512, Appendix D; arXiv:2010.02502).
    """

    def __init__(self, state_dim, action_dim, history, horizon, width, diffusion_steps):
        super().__init__(state_dim, action_dim, history, horizon)
        self.steps = diffusion_steps
        phase = torch.linspace(0.0, math.pi / 2, self.steps + 1, dtype=torch.float64)
        alpha, sigma = phase.cos().float(), phase.sin().float()
        alpha[-1] = 0.0
        self.register_buffer("alpha", alpha)
        self.register_buffer("sigma", sigma)
        self.time = nn.Embedding(self.steps + 1, width)
        self.denoiser = nn.Sequential(
            nn.Linear(history * state_dim + horizon * action_dim + width, 4 * width),
            nn.SiLU(),
            nn.Linear(4 * width, 4 * width),
            nn.SiLU(),
            nn.Linear(4 * width, horizon * action_dim),
        )

    def _velocity(self, obs, noisy, step):
        condition = torch.cat([obs.flatten(1), noisy.flatten(1), self.time(step)], dim=1)
        return self.denoiser(condition).reshape_as(noisy)

    def _loss(self, obs, clean, valid):
        step = torch.randint(1, self.steps + 1, (len(obs),), device=obs.device)
        a, s = self.alpha[step, None, None], self.sigma[step, None, None]
        eps = torch.randn_like(clean).masked_fill(~valid.unsqueeze(-1), 0.0)
        noisy = a * clean + s * eps
        target = a * eps - s * clean
        return _masked_mean((self._velocity(obs, noisy, step) - target).square(), valid)

    def _predict(self, obs):
        x = torch.randn(len(obs), self.horizon, self.action_dim, device=obs.device, dtype=obs.dtype)
        for t in range(self.steps, 0, -1):
            step = torch.full((len(obs),), t, dtype=torch.long, device=obs.device)
            v = self._velocity(obs, x, step)
            clean = self.alpha[t] * x - self.sigma[t] * v
            eps = self.sigma[t] * x + self.alpha[t] * v
            x = self.alpha[t - 1] * clean + self.sigma[t - 1] * eps
        return x


def build_model(
    name,
    state_dim,
    action_dim,
    history,
    horizon,
    width=32,
    latent_dim=8,
    kl_weight=0.01,
    diffusion_steps=8,
):
    """Build an untrained CPU module. Call .to(device) to move its tensors."""
    sizes = (state_dim, action_dim, history, horizon, width, latent_dim, diffusion_steps)
    if not all(type(n) is int and n > 0 for n in sizes) or width % 4:
        raise ValueError("dimensions must be positive integers and width must be divisible by 4")
    if type(kl_weight) not in (int, float) or not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("kl_weight must be finite and nonnegative")
    args = (state_dim, action_dim, history, horizon, width)
    if name == "mlp":
        return MLPChunk(*args)
    if name == "transformer":
        return TransformerChunk(*args)
    if name == "act":
        return ACTChunk(*args, latent_dim, kl_weight)
    if name == "diffusion":
        if diffusion_steps < 2:
            raise ValueError("diffusion requires at least two denoising steps")
        return DiffusionChunk(*args, diffusion_steps)
    raise ValueError(f"unknown behavior-cloning model {name!r}")
