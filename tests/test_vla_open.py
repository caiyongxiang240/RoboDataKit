"""Check OpenVLA token boundaries, supervision and optional upstream integration."""

import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

if find_spec("torch"):
    import torch

    from robodatakit.vla_lora import inject
    from robodatakit.vla_open import OpenVLA, load

OPTIONS = dict(cameras=("top",), state_dim=4, action_dim=4, horizon=1)


def batch():
    return {
        "images": torch.randint(256, (2, 1, 64, 64, 3), dtype=torch.uint8),
        "instruction": ["Grasp the block", "Drop"],
        "action": torch.tensor([[[-1.0, -0.5, 0.0, 1.0]], [[0.5, 0.2, -0.7, 0.3]]]),
    }


@unittest.skipUnless(find_spec("torch") and find_spec("PIL"), "Requires PyTorch and Pillow")
class OpenProtocol(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        config = SimpleNamespace(
            model_type="openvla",
            llm_backbone_id="llama2-7b-pure",
            n_action_bins=256,
            llm_max_length=2048,
        )
        self.model = Mock(config=config, vocab_size=32000, dtype=torch.float32)
        self.model.named_modules.return_value = [
            ("language_model.layers.0.self_attn.q_proj", torch.nn.Linear(2, 2))
        ]
        processor = Mock()
        processor.tokenizer = Mock(vocab_size=32000, pad_token_id=32000, eos_token_id=2)
        processor.tokenizer.return_value.input_ids = [[1, 30, 40, 50], [1, 60, 29871]]
        processor.image_processor.return_value = {"pixel_values": torch.rand(2, 6, 8, 8)}
        self.backend = OpenVLA(self.model, processor, 4)
        self.data = batch()

    def test_mask_prompt_and_padding_but_supervise_stop(self):
        self.backend.loss(self.data)
        inputs = self.model.call_args.kwargs
        prompt = self.backend.processor.tokenizer.call_args.args[0][0]
        self.assertEqual(prompt, "In: What action should the robot take to grasp the block?\nOut:")
        self.assertEqual(inputs["input_ids"][0, :5].tolist(), [1, 30, 40, 50, 29871])
        self.assertEqual(inputs["labels"][0].tolist(), [-100] * 5 + [31999, 31936, 31872, 31744, 2])
        self.assertEqual(inputs["labels"][1, :3].tolist(), [-100] * 3)
        self.assertEqual(inputs["labels"][1, -3:].tolist(), [2, -100, -100])
        self.assertEqual(inputs["attention_mask"][1].tolist(), [True] * 8 + [False] * 2)

    def test_greedy_decoding_separates_sequences_and_handles_positive_endpoint(self):
        def generate(input_ids, pixel_values, max_new_tokens, prefix_allowed_tokens_fn, **options):
            self.assertEqual(input_ids.shape[0], 1)
            self.assertEqual(pixel_values.shape, (1, 6, 8, 8))
            self.assertEqual(max_new_tokens, 4)
            self.assertFalse(options["do_sample"])
            self.assertEqual(prefix_allowed_tokens_fn(0, input_ids), list(range(31744, 32000)))
            return torch.cat([input_ids, torch.tensor([[31999, 31872, 31745, 31744]])], dim=1)

        self.model.generate.side_effect = generate
        del self.data["action"]
        output = self.backend.predict(self.data)
        self.assertEqual(output.shape, (2, 1, 4))
        self.assertEqual(self.model.generate.call_count, 2)
        torch.testing.assert_close(output[0, 0], torch.tensor([-254 / 255, 0, 254 / 255, 254 / 255]))

    def test_reject_wrong_dimensions_invalid_tokens_and_long_context(self):
        self.model.generate.side_effect = lambda input_ids, **kw: torch.cat(
            (input_ids, torch.ones(1, 4, dtype=torch.long)), 1
        )
        with self.assertRaisesRegex(ValueError, "non-action"):
            self.backend.predict(self.data)
        self.data["action"] = torch.ones(2, 2, 4)
        with self.assertRaisesRegex(ValueError, "finite actions"):
            self.backend.loss(self.data)
        self.model.config.llm_max_length = 9
        with self.assertRaisesRegex(ValueError, "context"):
            self.backend.predict(self.data)

    def test_no_implicit_checkpoint_code_or_view_selection(self):
        with self.assertRaisesRegex(ValueError, "trust_remote_code"):
            load(".", "cpu", **OPTIONS)
        for option in (dict(cameras=("top", "side")), dict(horizon=2)):
            with self.assertRaisesRegex(ValueError, "one camera"):
                load(".", "cpu", **{**OPTIONS, **option})
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "local"):
            load(Path(tmp) / "missing", "cpu", trust_remote_code=True, **OPTIONS)


# Only the explicitly enabled integration test downloads these files. Verify every
# component before importing the upstream Python code. No pretrained weights are fetched.
REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
FILES = {
    "added_tokens.json": "ab43123267b190cb7990bc9f2ae4ad32dcb7ed029fb0fccb1b4e062c6f54a2a1",
    "config.json": "edd5c5cf6d7927e07465cf086ebe41f7b3ec8f3b128a51f71d6db14dad7ad8b1",
    "configuration_prismatic.py": "68cc5ae34f1b46af3168d8d479cb81bb776965653453fd904aa8eefb6c8f9f68",
    "generation_config.json": "67fbe17b12e8beb5be98eb911483971cc78589e51a37ac0cce9cd499d06a8bf1",
    "model.safetensors.index.json": "b3a4516f74a609422002e265e542c23ddf11e54c2b781e1c0d4e23e5181f3fd0",
    "modeling_prismatic.py": "9ce241c5ca09a4bed73654d0ca509baaff0fc5887d0bdd62e360ca8254f7794a",
    "preprocessor_config.json": "bd024783fb785cbdfe35b710b621c5e8678d4c157a9ba625675e67d40d1757da",
    "processing_prismatic.py": "06563586bbc73d36501a14a231a3174904ede830d33174d0c625ece8e931ef1e",
    "processor_config.json": "167e026d8121f6cb0bf5c18310b97ba8139152f970822bb3824213bd37dc7a76",
    "special_tokens_map.json": "cb90ee5cf5793aa444039af9795b00db59d3fef8942e7eca9cf1990bab370d61",
    "tokenizer.json": "8f5e2869e1807b8bb3c7717a294539c37e9de5d728ad60e31ef57e83cc5ea527",
    "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "tokenizer_config.json": "f5f1d3ed015ebb71cf11686ff00bc8e0c25957bbf3952f95312cecc9b168fbea",
}


def download_components(path):
    for name, expected in FILES.items():
        url = f"https://huggingface.co/openvla/openvla-7b/resolve/{REVISION}/{name}"
        payload = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--max-time",
                "60",
                "--retry",
                "3",
                "--retry-all-errors",
                url,
            ]
        )
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"unexpected digest for {name}")
        (path / name).write_bytes(payload)


def verify_full_schema(path):
    """Inspect parameter names and sizes without allocating the pretrained weights."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor

    options = dict(local_files_only=True, trust_remote_code=True)
    config = AutoConfig.from_pretrained(str(path), **options)
    processor = AutoProcessor.from_pretrained(str(path), **options)
    with init_empty_weights():
        model = AutoModelForVision2Seq.from_config(
            config, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
    index = path / "model.safetensors.index.json"
    if set(model.state_dict()) != set(json.loads(index.read_text())["weight_map"]):
        raise ValueError("OpenVLA modules differ from the published parameter index")
    index.unlink()
    return OpenVLA(model, processor, 4).targets


def build_tiny_snapshot(path):
    from transformers import AutoConfig, AutoModelForVision2Seq

    file = path / "config.json"
    spec = json.loads(file.read_text())
    spec["text_config"].update(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    spec["timm_model_ids"] = ["vit_tiny_patch16_224"] * 2
    file.write_text(json.dumps(spec))
    config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_config(config, trust_remote_code=True)
    model.save_pretrained(path, safe_serialization=True)


@unittest.skipUnless(
    os.environ.get("ROBODATAKIT_OPENVLA_FIXTURE") == "1", "Optional OpenVLA integration"
)
class UpstreamOpenVLA(unittest.TestCase):
    def test_fit_and_generate_with_the_checkpoint_processor_and_model_class(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with TemporaryDirectory() as tmp:
            download_components(Path(tmp))
            self.assertEqual(len(verify_full_schema(Path(tmp))), 64)
            torch.default_generator.manual_seed(1)
            build_tiny_snapshot(Path(tmp))
            backend = load(tmp, "cpu", trust_remote_code=True, **OPTIONS)
            self.assertEqual(len(backend.targets), 4)
            torch.default_generator.manual_seed(22)
            data = batch()
            params = inject(backend.model, backend.targets, rank=4, alpha=4)
            optimizer = torch.optim.AdamW(params.values(), lr=0.01)
            backend.model.train()
            losses = []
            for _ in range(3):
                optimizer.zero_grad()
                loss = backend.loss(data)
                losses.append(loss.item())
                loss.backward()
                optimizer.step()
            self.assertLess(losses[-1], losses[0])
            for name, p in params.items():
                self.assertGreater(p.grad.norm().item(), 0, name)
            backend.model.eval()
            del data["action"]
            actions = backend.predict(data)
            self.assertEqual(actions.shape, (2, 1, 4))
            self.assertTrue((actions.abs() <= 1).all())
