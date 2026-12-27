"""Check the SmolVLA batch contract and train a small offline LeRobot policy."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from robodatakit.vla_smol import SmolVLA, load

if find_spec("torch"):
    import torch

    from robodatakit.vla_lora import inject


OPTIONS = dict(cameras=("top", "oblique"), state_dim=4, action_dim=3, horizon=2)


def batch():
    return dict(
        images=torch.randint(256, (2, 2, 16, 16, 3), dtype=torch.uint8),
        state=torch.rand(2, 4),
        instruction=["lift cube", "lift block"],
        action=torch.rand(2, 2, 3),
    )


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class SmolProtocol(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.model = Mock()
        self.model.config = SimpleNamespace(
            image_features={"camera_b": None, "camera_a": None},
            robot_state_feature=SimpleNamespace(shape=(4,)),
            action_feature=SimpleNamespace(shape=(3,)),
            chunk_size=2,
            tokenizer_max_length=8,
            pad_language_to="max_length",
        )
        names = [
            "model.state_proj",
            "model.action_in_proj",
            "model.action_out_proj",
            "model.action_time_mlp_in",
            "model.action_time_mlp_out",
            "model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj",
            "model.vlm_with_expert.lm_expert.layers.0.self_attn.v_proj",
            "model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj",
        ]
        self.model.named_modules.return_value = [(name, torch.nn.Linear(4, 4)) for name in names]
        self.backend = SmolVLA(self.model)
        self.backend.tokenizer.return_value = dict(
            input_ids=[[1, 2, 0], [1, 3, 0]],
            attention_mask=[[1, 1, 0], [1, 1, 0]],
        )
        self.data = batch()

    def test_keep_camera_order_and_separate_supervision_from_predictions(self):
        self.assertEqual(len(self.backend.targets), 7)
        self.model.return_value = (torch.tensor(0.5), {})
        self.assertEqual(self.backend.loss(self.data).item(), 0.5)
        self.assertEqual(self.backend.tokenizer.call_args.args[0], ["lift cube\n", "lift block\n"])
        inputs = self.model.call_args.args[0]
        torch.testing.assert_close(inputs["camera_b"], self.data["images"][:, 0].movedim(-1, 1))
        torch.testing.assert_close(inputs["camera_a"], self.data["images"][:, 1].movedim(-1, 1))
        self.assertIs(inputs["action"], self.data["action"])
        self.assertIs(inputs["observation.state"], self.data["state"])
        self.assertEqual(inputs["observation.language.attention_mask"][0].tolist(), [True, True, False])
        self.backend.predict(self.data)
        self.assertNotIn("action", self.model.predict_action_chunk.call_args.args[0])

    def test_reject_truncation_incomplete_chunks_and_missing_views(self):
        with self.assertRaisesRegex(ValueError, "chunk"):
            self.backend.loss(dict(self.data, action=torch.zeros(2, 1, 3)))
        with self.assertRaisesRegex(ValueError, "camera"):
            self.backend.predict(dict(self.data, images=self.data["images"][:, :1]))
        self.backend.tokenizer.return_value["input_ids"][1] = [1] * 9
        with self.assertRaisesRegex(ValueError, "token budget"):
            self.backend.predict(self.data)
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "missing local"):
            load(tmp, "cpu", **OPTIONS)


def build_checkpoint(root):
    """Serialize a two-layer expert, vision encoder and word tokenizer with no Hub access."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        SmolVLMConfig,
        SmolVLMImageProcessor,
        SmolVLMProcessor,
        SmolVLMVideoProcessor,
    )

    vlm = root / "vlm"
    SmolVLMConfig(
        text_config=dict(
            model_type="llama",
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=32,
            pad_token_id=0,
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=16,
            patch_size=4,
        ),
        pad_token_id=0,
        image_token_id=5,
    ).save_pretrained(vlm)
    vocab = {"<pad>": 0, "<unk>": 1, "lift": 2, "cube": 3, "block": 4, "<image>": 5}
    words = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words,
        pad_token="<pad>",
        unk_token="<unk>",
        extra_special_tokens={
            "fake_image_token": "<fake_token_around_image>",
            "global_image_token": "<global-img>",
        },
    )
    SmolVLMProcessor(SmolVLMImageProcessor(), tokenizer, SmolVLMVideoProcessor()).save_pretrained(vlm)

    features = {
        f"observation.images.camera{i}": PolicyFeature(FeatureType.VISUAL, (3, 16, 16)) for i in range(3)
    }
    features["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    config = SmolVLAConfig(
        device="cpu",
        vlm_model_name=str(vlm),
        num_vlm_layers=2,
        num_steps=2,
        resize_imgs_with_padding=(16, 16),
        chunk_size=3,
        n_action_steps=3,
        tokenizer_max_length=8,
        input_features=features,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
    )
    SmolVLAPolicy(config).save_pretrained(root)


@unittest.skipUnless(
    all(find_spec(name) for name in ("lerobot", "transformers", "num2words", "torchvision")),
    "Requires the SmolVLA environment",
)
class UpstreamSmolVLA(unittest.TestCase):
    def test_load_new_robot_dimensions_fit_and_denoise_a_chunk(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(21)
        with TemporaryDirectory() as tmp:
            build_checkpoint(Path(tmp))
            for invalid in (dict(horizon=4), dict(state_dim=33), dict(action_dim=33), dict(cameras=())):
                with self.assertRaises(ValueError):
                    load(tmp, "cpu", **{**OPTIONS, **invalid})
            backend = load(tmp, "cpu", **OPTIONS)
            params = inject(backend.model, backend.targets, rank=4, alpha=4)
            optimizer = torch.optim.AdamW(params.values(), lr=0.001)
            data = batch()
            backend.model.train()
            torch.default_generator.manual_seed(4)
            before = backend.predict(data)
            self.assertTrue(backend.model.training)
            self.assertEqual(before.shape, (2, 2, 3))
            loss = backend.loss(data)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
            )
            optimizer.step()
            torch.default_generator.manual_seed(4)
            after = backend.predict(data)
            self.assertTrue(torch.isfinite(after).all())
            self.assertFalse(torch.equal(before, after))
