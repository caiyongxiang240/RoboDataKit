"""Optional CPU regressions for RGB feature extraction, fusion and action chunks."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch"):
    import torch

    from robodatakit.vision_models import ImagePolicy, VisualPolicy, build_encoder


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class VisualModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(123)
        self.q = torch.randn(3, 2, 5)
        self.images = torch.randint(256, (3, 2, 2, 3, 64, 64), dtype=torch.uint8)
        self.actions = torch.randn(3, 4, 3)
        self.valid = torch.arange(4) < torch.tensor([[1], [3], [4]])

    def test_spatial_features_raw_skip_and_frozen_batch_independence(self):
        rgb = torch.zeros((2, 3, 64, 64), dtype=torch.uint8)
        rgb[0, 0, 0:8, 0:8] = 255
        rgb[1, 0, 0:8, 8:16] = 255
        for name in ("resnet_tiny", "vit_tiny"):
            with self.subTest(name=name), torch.no_grad():
                enc = build_encoder(name).eval()
                feature = enc(rgb)
                self.assertEqual(feature.shape, (2, 448))
                self.assertEqual(feature.shape[-1], enc.out_dim)
                self.assertFalse(torch.allclose(feature[0, :256], feature[1, :256]))
                self.assertEqual(feature[0, 256], 1)
                self.assertEqual(feature[1, 257], 1)
                self.assertEqual(torch.count_nonzero(feature[:, 256:]), 2)
                torch.testing.assert_close(feature[:1], enc(rgb[:1]), atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(find_spec("torchvision"), "torchvision is optional")
    def test_torchvision_classifiers_are_removed(self):
        for name, dim in (("resnet18", 512), ("vit_b_16", 768)):
            with self.subTest(name=name), torch.no_grad():
                enc = build_encoder(name, size=64).eval()
                output = enc(self.images[:1, 0, 0])
                self.assertEqual(enc.out_dim, dim)
                self.assertEqual(output.shape, (1, dim))
                self.assertTrue(torch.isfinite(output).all())
                del enc

    def test_local_weights_and_skip_ablation(self):
        with TemporaryDirectory() as tmp, torch.no_grad():
            weights = Path(tmp) / "local.pt"
            enc = build_encoder("vit_tiny")
            torch.save(enc.backbone.state_dict(), weights)
            new = build_encoder("vit_tiny", weights=weights, rgb_skip=False)
            sample = self.images[:, 0, 0]
            self.assertEqual(new.out_dim, 256)
            torch.testing.assert_close(enc(sample)[:, :256], new(sample))

    def test_fusion_is_ordered_and_causal_at_each_time(self):
        features = torch.randn(3, 2, 2, 7)
        changed = features.clone()
        changed[:, 1] *= -1
        for method in ("concat", "attention"):
            with self.subTest(method=method):
                p = VisualPolicy(7, 2, 5, 3, 2, 4, width=16, fusion=method)
                fused = p.fuse(self.q, features)
                self.assertEqual(fused.shape, (3, 2, 21))
                torch.testing.assert_close(fused[..., :5], self.q)
                torch.testing.assert_close(fused[:, 0], p.fuse(self.q, changed)[:, 0])
                self.assertFalse(torch.allclose(fused, p.fuse(self.q, features.flip(2))))
                self.assertFalse(
                    torch.allclose(p.predict(self.q, features), p.predict(self.q, features.flip(2)))
                )

    def test_state_ablation_cannot_depend_on_pixels(self):
        p = VisualPolicy(7, 2, 5, 3, 2, 4, fusion="state")
        ref = p.predict(self.q)
        poisoned = torch.full((3, 2, 2, 7), float("nan"), requires_grad=True)
        result = p.predict(self.q, poisoned)
        torch.testing.assert_close(ref, result)
        result.sum().backward()
        self.assertIsNone(poisoned.grad)
        self.assertFalse(torch.allclose(ref, p.predict(-self.q)))

    def test_end_to_end_loss_trains_shared_encoder_and_fusion(self):
        for backbone, model, mode in [
            ("resnet_tiny", "act", "concat"),
            ("vit_tiny", "diffusion", "attention"),
        ]:
            with self.subTest(backbone=backbone, model=model, mode=mode):
                encoder = build_encoder(backbone, rgb_skip=False)
                policy = VisualPolicy(encoder.out_dim, 2, 5, 3, 2, 4, model=model, fusion=mode)
                raw = ImagePolicy(encoder, policy)
                actions = self.actions.masked_fill(~self.valid[..., None], float("nan"))
                loss = raw.loss(self.q, self.images, actions, self.valid)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for label, p in raw.named_parameters():
                    self.assertIsNotNone(p.grad, label)
                    self.assertTrue(torch.isfinite(p.grad).all(), label)
                self.assertGreater(next(encoder.parameters()).grad.abs().sum(), 0)
                self.assertGreater(
                    policy.projection[0].weight.grad.abs().sum()
                    if mode == "concat"
                    else policy.projection.weight.grad.abs().sum(),
                    0,
                )
                raw.eval()
                with torch.no_grad():
                    cache = raw.encode(self.images)
                    state = torch.get_rng_state()
                    prediction = raw.predict(self.q, self.images)
                    torch.set_rng_state(state)
                    from_cached = policy.predict(self.q, cache)
                    torch.testing.assert_close(prediction, from_cached)
                    self.assertEqual(prediction.shape, self.actions.shape)

    def test_cached_features_both_views_and_all_policy_heads(self):
        for model in ("mlp", "transformer", "act", "diffusion"):
            with self.subTest(model=model):
                p = VisualPolicy(7, 2, 5, 3, 2, 4, model=model, fusion="attention")
                features = torch.randn(3, 2, 2, 7, requires_grad=True)
                q = self.q.detach().requires_grad_()
                p.loss(q, features, self.actions, self.valid).backward()
                self.assertGreater(q.grad.abs().sum(), 0)
                self.assertTrue((features.grad.abs().sum((0, 1, 3)) > 0).all())
                self.assertGreater(p.camera.grad.abs().sum(), 0)

    def test_reject_incompatible_modalities(self):
        with self.assertRaises(ValueError):
            build_encoder("unsupported")
        with self.assertRaises(ValueError):
            build_encoder("vit_tiny", size=63)
        encoder = build_encoder("resnet_tiny")
        for bad in (self.images[:, 0, 0].float(), self.images[:, 0, 0].permute(0, 2, 3, 1)):
            with self.assertRaises(ValueError):
                encoder(bad)
        with self.assertRaises(ValueError):
            VisualPolicy(7, 2, 5, 3, 2, 4, fusion="ignored")
        p = VisualPolicy(7, 2, 5, 3, 2, 4)
        with self.assertRaises(ValueError):
            ImagePolicy(encoder, p)
        for bad in (
            None,
            torch.rand(3, 2, 7),
            torch.rand(3, 2, 1, 7),
            torch.full((3, 2, 2, 7), float("nan")),
        ):
            with self.assertRaises(ValueError):
                p.predict(self.q, bad)
