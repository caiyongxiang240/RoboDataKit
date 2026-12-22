"""CPU checks for the optional state-only behavior cloning policies."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch

    from robodatakit.bc_models import build_model


MODELS = ("mlp", "transformer", "act", "diffusion")


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class ChunkModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(0)
        self.obs = torch.randn(3, 4, 3)
        self.actions = torch.randn(3, 6, 2)
        self.valid = torch.arange(6) < torch.tensor([6, 3, 1])[:, None]

    def test_padding_is_invisible_to_loss_and_gradients(self):
        for name in MODELS:
            with self.subTest(name=name):
                model = build_model(name, 3, 2, 4, 6)
                poisoned = self.actions.masked_fill(
                    ~self.valid[..., None], float("nan")
                ).requires_grad_()
                # Match the ACT latent and the diffusion timestep and noise.
                rng = torch.get_rng_state()
                reference = model.loss(self.obs, self.actions, self.valid)
                torch.set_rng_state(rng)
                loss = model.loss(self.obs, poisoned, self.valid)
                self.assertEqual(loss.shape, ())
                self.assertTrue(torch.isfinite(loss))
                torch.testing.assert_close(loss, reference)
                loss.backward()
                self.assertTrue(torch.isfinite(poisoned.grad).all())
                self.assertEqual(torch.count_nonzero(poisoned.grad[~self.valid]), 0)
                self.assertGreater(torch.count_nonzero(poisoned.grad[self.valid]), 0)
                for key, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, key)
                    self.assertTrue(torch.isfinite(param.grad).all(), key)

    def test_real_scalar_denominator(self):
        model = build_model("mlp", 3, 2, 4, 6)
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        loss = model.loss(self.obs, self.actions, self.valid)
        torch.testing.assert_close(loss, self.actions[self.valid].square().mean())

    def test_seeded_prediction_after_state_dict_roundtrip(self):
        for name in MODELS:
            with self.subTest(name=name), torch.no_grad():
                model = build_model(name, 3, 2, 1, 1).eval()
                restored = build_model(name, 3, 2, 1, 1).eval()
                restored.load_state_dict(model.state_dict())
                rng = torch.get_rng_state()
                out = model.predict(self.obs[:1, :1])
                self.assertEqual(out.shape, (1, 1, 2))
                self.assertTrue(torch.isfinite(out).all())
                torch.set_rng_state(rng)
                torch.testing.assert_close(out, restored.predict(self.obs[:1, :1]))

    def test_act_inference_never_reads_demonstration_posterior(self):
        model = build_model("act", 3, 2, 4, 6).eval()
        with torch.no_grad():
            before = model.predict(self.obs)
            for p in model.posterior.parameters():
                p.fill_(float("nan"))
            torch.testing.assert_close(before, model.predict(self.obs))

    def test_diffusion_ddim_injects_noise_only_once(self):
        model = build_model("diffusion", 3, 2, 4, 6).eval()
        torch.testing.assert_close(
            model.alpha.square() + model.sigma.square(), torch.ones_like(model.alpha)
        )
        self.assertEqual((model.alpha[0].item(), model.alpha[-1].item()), (1, 0))
        rng = torch.get_rng_state()
        torch.randn_like(self.actions)
        after_initial_noise = torch.get_rng_state()
        torch.set_rng_state(rng)
        with torch.no_grad():
            out = model.predict(self.obs)
        self.assertEqual(out.shape, self.actions.shape)
        torch.testing.assert_close(torch.get_rng_state(), after_initial_noise)

    def test_learns_opposite_actions_from_opposite_observations(self):
        # A constant policy has MSE >= 1. Check inference, not just training loss.
        obs = torch.tensor([-1.0, 1.0]).repeat(16).reshape(-1, 1, 1).expand(-1, 2, -1)
        target = obs[:, :1].expand(-1, 3, -1)
        valid = torch.ones(32, 3, dtype=torch.bool)
        for name in MODELS:
            with self.subTest(name=name):
                torch.default_generator.manual_seed(0)
                model = build_model(name, 1, 1, 2, 3, width=16, latent_dim=4, diffusion_steps=4)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
                for _ in range(50):
                    optimizer.zero_grad()
                    model.loss(obs, target, valid).backward()
                    optimizer.step()
                with torch.no_grad():
                    out = model.eval().predict(obs)
                self.assertEqual(out.shape, target.shape)
                self.assertLess((out - target).square().mean().item(), 0.3)

    def test_bad_config_and_malformed_batches(self):
        for change in [
            dict(name="unknown"),
            dict(history=0),
            dict(width=13),
            dict(action_dim=True),
            dict(kl_weight=float("inf")),
            dict(kl_weight=-0.1),
            dict(name="diffusion", diffusion_steps=1),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_model(
                    **{**dict(name="act", state_dim=3, action_dim=2, history=4, horizon=6), **change}
                )
        model = build_model("act", 3, 2, 4, 6)
        for obs in [
            self.obs[:0],
            self.obs[:, :-1],
            self.obs * float("nan"),
            self.obs.long(),
            self.obs.double(),
        ]:
            with self.assertRaises(ValueError):
                model.predict(obs)
        empty_row = self.valid.clone()
        empty_row[-1] = False
        for valid in [empty_row, self.valid.float(), self.valid[:, :-1]]:
            with self.assertRaises(ValueError):
                model.loss(self.obs, self.actions, valid)
        for actions in [self.actions[:, :-1], self.actions[..., :1], self.actions * float("nan")]:
            with self.assertRaises(ValueError):
                model.loss(self.obs, actions, self.valid)
