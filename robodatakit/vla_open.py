"""Adapt the single-view OpenVLA-7B protocol to normalized, one-step decisions.

The caller owns the robot's action scale. We use the original action vocabulary
but generate exactly one token per coordinate of the current robot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


class OpenVLA:
    """Train on the action suffix and decode it without a demonstration at inference."""

    def __init__(self, model, processor, action_dim):
        self.model = model
        self.processor = processor
        self.action_dim = action_dim
        self.vocab = processor.tokenizer.vocab_size
        if (
            model.config.model_type != "openvla"
            or model.config.llm_backbone_id != "llama2-7b-pure"
            or model.vocab_size != self.vocab
            or model.config.n_action_bins != 256
        ):
            raise ValueError("expected an OpenVLA-7B checkpoint and matching tokenizer")
        self.edges = np.linspace(-1.0, 1.0, model.config.n_action_bins)
        self.targets = tuple(
            name
            for name, layer in model.named_modules()
            if name.startswith("language_model.")
            and name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
            and isinstance(layer, torch.nn.Linear)
        )
        if not self.targets:
            raise ValueError("missing OpenVLA language attention projections")

    def _inputs(self, batch):
        from PIL import Image

        images, instructions = batch["images"], batch["instruction"]
        if (
            images.ndim != 5
            or images.shape[1] != 1
            or images.shape[-1] != 3
            or images.dtype != torch.uint8
            or not len(images)
            or len(instructions) != len(images)
            or any(not isinstance(t, str) or not t.strip() for t in instructions)
        ):
            raise ValueError("provide one RGB image and a nonempty instruction per OpenVLA decision")
        prompts = [
            f"In: What action should the robot take to {t.strip().lower()}?\nOut:" for t in instructions
        ]
        tokens = self.processor.tokenizer(prompts, add_special_tokens=True, truncation=False).input_ids
        # OpenVLA inserts the Llama space token after the prompt before predicting an action.
        ids = []
        for row in tokens:
            if row[-1] != 29871:
                row = [*row, 29871]
            if len(row) + self.action_dim + 1 > self.model.config.llm_max_length:
                raise ValueError("OpenVLA instruction exceeds the text context")
            ids.append(torch.tensor(row, device=images.device))
        rgb = [Image.fromarray(view) for view in images[:, 0].cpu().numpy()]
        pixels = self.processor.image_processor(rgb, return_tensors="pt")["pixel_values"]
        return ids, pixels.to(device=images.device, dtype=self.model.dtype)

    def loss(self, batch):
        prompts, pixels = self._inputs(batch)
        action = batch["action"]
        if action.shape != (len(prompts), 1, self.action_dim) or not torch.isfinite(action).all():
            raise ValueError("OpenVLA expects finite actions of shape [batch, 1, action_dim]")
        values = action[:, 0].detach().float().cpu().numpy().clip(-1, 1)
        # The tokenizer vocabulary excludes the extra embedding rows used for alignment.
        tokens = self.vocab - np.digitize(values, self.edges)
        tokenizer = self.processor.tokenizer
        inputs, labels = [], []
        for prompt, row in zip(prompts, tokens):
            suffix = prompt.new_tensor([*row, tokenizer.eos_token_id])
            inputs.append(torch.cat((prompt, suffix)))
            labels.append(torch.cat((torch.full_like(prompt, -100), suffix)))
        ids = pad_sequence(inputs, batch_first=True, padding_value=tokenizer.pad_token_id)
        # Prismatic inserts the visual patches and their ignore labels. Llama shifts labels once.
        return self.model(
            pixel_values=pixels,
            input_ids=ids,
            attention_mask=ids.ne(tokenizer.pad_token_id),
            labels=pad_sequence(labels, batch_first=True, padding_value=-100),
            use_cache=False,
            return_dict=True,
        ).loss

    @torch.no_grad()
    def predict(self, batch):
        prompts, pixels = self._inputs(batch)
        allowed = list(range(self.vocab - len(self.edges), self.vocab))
        rows = []
        # The upstream cache only supports one sequence at a time.
        for prompt, image in zip(prompts, pixels):
            sequence = self.model.generate(
                input_ids=prompt[None],
                pixel_values=image[None],
                max_new_tokens=self.action_dim,
                prefix_allowed_tokens_fn=lambda *_: allowed,
                do_sample=False,
                use_cache=True,
            )
            rows.append(sequence[0, len(prompt) :])
        if any(len(row) != self.action_dim for row in rows):
            raise ValueError("incomplete OpenVLA action")
        indices = self.vocab - torch.stack(rows) - 1
        if ((indices < 0) | (indices >= len(self.edges))).any():
            raise ValueError("OpenVLA generated a non-action token")
        # The positive endpoint and the last interior bin share one interval center.
        centers = torch.as_tensor(
            (self.edges[1:] + self.edges[:-1]) / 2, device=pixels.device, dtype=torch.float32
        )
        return centers[indices.clamp_max(len(centers) - 1)].unsqueeze(1)


def load(source, device, *, cameras, state_dim, action_dim, horizon, trust_remote_code=False):
    """Load a reviewed local snapshot. Its custom processor and model execute Python."""
    if len(cameras) != 1 or horizon != 1:
        raise ValueError("OpenVLA requires exactly one camera and a horizon of one")
    if trust_remote_code is not True:
        raise ValueError("review the local OpenVLA Python files before enabling trust_remote_code")
    path = Path(source).expanduser().resolve()
    if not path.is_dir():
        raise ValueError("expected a local OpenVLA checkpoint directory")
    from transformers import AutoModelForVision2Seq, AutoProcessor

    options = dict(local_files_only=True, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(str(path), **options)
    bf16 = torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
    model = AutoModelForVision2Seq.from_pretrained(
        str(path),
        torch_dtype=torch.bfloat16 if bf16 else torch.float32,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        **options,
    ).to(device)
    return OpenVLA(model, processor, action_dim)
