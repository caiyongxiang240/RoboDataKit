"""Adapt a local LeRobot SmolVLA checkpoint to the corpus and its action units."""

from contextlib import redirect_stdout
from pathlib import Path
import sys


def _targets(model):
    """Adapt the action expert and its interfaces while retaining the visual and text encoders."""
    from torch import nn

    names = [
        "model.state_proj",
        "model.action_in_proj",
        "model.action_out_proj",
        "model.action_time_mlp_in",
        "model.action_time_mlp_out",
    ]
    modules = dict(model.named_modules())
    attention = [
        name
        for name in modules
        if name.startswith("model.vlm_with_expert.lm_expert.layers.")
        and name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
    ]
    if not attention or any(type(modules.get(name)) is not nn.Linear for name in names + attention):
        raise ValueError("incompatible SmolVLA expert projections")
    return tuple(names + attention)


class SmolVLA:
    """Use LeRobot flow matching for training and sample a new action chunk per observation."""

    def __init__(self, model):
        self.model = model
        self.targets = _targets(model)
        self.tokenizer = model.model.vlm_with_expert.processor.tokenizer

    def _observations(self, batch):
        import torch

        # SmolVLA prepares uint8 CHW images internally. The common corpus has
        # already scaled the state and action, so skip the original robot's statistics.
        config = self.model.config
        state, images = batch["state"], batch["images"]
        n = len(batch["instruction"])
        if not n or any(not isinstance(t, str) or not t.strip() for t in batch["instruction"]):
            raise ValueError("SmolVLA requires a nonempty instruction for each observation")
        if state.shape != (n, *config.robot_state_feature.shape) or not torch.isfinite(state).all():
            raise ValueError("expected finite SmolVLA states with the configured dimension")
        if (
            images.ndim != 5
            or images.dtype != torch.uint8
            or images.shape[:2] != (n, len(config.image_features))
            or images.shape[-1] != 3
        ):
            raise ValueError("expected uint8 RGB observations for each configured SmolVLA camera")
        tokens = self.tokenizer(
            [text.rstrip() + "\n" for text in batch["instruction"]],
            padding=config.pad_language_to,
            padding_side="right",
            max_length=config.tokenizer_max_length,
            truncation=False,
        )
        if any(len(row) > config.tokenizer_max_length for row in tokens["input_ids"]):
            raise ValueError("instruction exceeds the SmolVLA token budget")
        inputs = {
            "observation.state": state,
            "observation.language.tokens": torch.as_tensor(tokens["input_ids"], device=state.device),
            "observation.language.attention_mask": torch.as_tensor(
                tokens["attention_mask"], dtype=torch.bool, device=state.device
            ),
        }
        for index, key in enumerate(config.image_features):
            inputs[key] = images[:, index].permute(0, 3, 1, 2).contiguous()
        return inputs

    def loss(self, batch):
        import torch

        config = self.model.config
        shape = (len(batch["instruction"]), config.chunk_size, *config.action_feature.shape)
        if batch["action"].shape != shape or not torch.isfinite(batch["action"]).all():
            raise ValueError("expected a complete finite SmolVLA action chunk per observation")
        inputs = self._observations(batch)
        inputs["action"] = batch["action"]
        loss, _ = self.model(inputs)
        return loss

    def predict(self, batch):
        # The native method draws fresh noise and changes the policy to evaluation mode.
        training = self.model.training
        try:
            return self.model.predict_action_chunk(self._observations(batch))
        finally:
            self.model.train(training)


def load(source, device, *, cameras, state_dim, action_dim, horizon):
    """Load all policy tensors locally. The nested vlm directory supplies processor assets."""
    root = Path(source).expanduser().resolve()
    for name in ("config.json", "model.safetensors", "vlm/config.json", "vlm/tokenizer.json"):
        if not (root / name).is_file():
            raise ValueError(f"missing local SmolVLA checkpoint file: {name}")
    try:
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy
    except ImportError as exc:
        raise ImportError("SmolVLA requires lerobot[smolvla]==0.7.1 in the SmolVLA environment") from exc

    config = SmolVLAConfig.from_pretrained(
        root, local_files_only=True, cli_overrides=[f"--device={device}"]
    )
    if not isinstance(config, SmolVLAConfig) or config.n_obs_steps != 1 or config.adapt_to_pi_aloha:
        raise ValueError("expected a single-observation SmolVLA checkpoint with absolute actions")
    slots = list(config.image_features.items())
    if not 1 <= len(cameras) <= len(slots) or len(set(cameras)) != len(cameras):
        raise ValueError(f"SmolVLA requires between one and {len(slots)} ordered cameras")
    if not 1 <= state_dim <= config.max_state_dim or not 1 <= action_dim <= config.max_action_dim:
        raise ValueError("state or action width exceeds SmolVLA projection capacity")
    if not 1 <= horizon <= config.chunk_size:
        raise ValueError(f"SmolVLA horizon must be between 1 and {config.chunk_size}")

    # The expert's projections have fixed padded widths. Changing the valid channels
    # and chunk length therefore preserves every tensor shape in the checkpoint.
    config.device = str(device)
    config.input_features = dict(slots[: len(cameras)])
    config.input_features["observation.state"] = PolicyFeature(FeatureType.STATE, (state_dim,))
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (action_dim,))}
    config.empty_cameras = 0
    config.chunk_size = config.n_action_steps = horizon
    config.vlm_model_name = str(root / "vlm")
    config.load_vlm_weights = False  # The policy checkpoint contains the complete backbone.
    with redirect_stdout(sys.stderr):  # Keep LeRobot initialization messages out of CLI results.
        model = SmolVLAPolicy.from_pretrained(root, config=config, local_files_only=True, strict=True)
    return SmolVLA(model)
