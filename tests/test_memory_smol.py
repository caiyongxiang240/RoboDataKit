"""Verify the observation boundary and paired noise used for the SmolVLA ablation."""

from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robodatakit.memory_smol import _state, load_policy
from robodatakit.scenario import ACTIONS, SENSOR_HZ

if find_spec("torch") and find_spec("PIL"):
    import torch

    from robodatakit.vla_scenario import APPROACH, CAMERA, STATES, SURVEY


class TrackAgeTests(unittest.TestCase):
    def test_two_second_window_includes_the_oldest_sample(self):
        states = np.zeros((31, 4), dtype=np.float32)
        times = np.arange(31) / SENSOR_HZ
        missing = np.float32(31 / SENSOR_HZ)
        self.assertEqual(_state(states, times, "history")[-1], missing)
        states[0, 0] = 1
        self.assertEqual(_state(states, times, "history")[-1], 2.0)
        self.assertEqual(_state(states, times, "current")[-1], missing)
        times[-1] += 0.01
        self.assertEqual(_state(states, times, "history")[-1], missing)
        states[-1, 0] = 1
        for mode in ("history", "current"):
            self.assertEqual(_state(states, times, mode)[-1], 0.0)

    def test_reject_elapsed_input_out_of_order_or_misaligned_windows(self):
        states = np.zeros((2, 4))
        for observations, times in (
            (np.zeros((2, 5)), [0, 1]),
            (np.zeros((32, 4)), np.arange(32)),
            (states, [1, 0]),
            (states, [1, 1]),
            (states, [0]),
            (states, [0, np.nan]),
            (states + 0.5, [0, 1]),
        ):
            with self.assertRaisesRegex(ValueError, "chronological"):
                _state(observations, np.array(times), "history")


@unittest.skipUnless(find_spec("torch") and find_spec("PIL"), "Requires the VLA dependencies")
class SmolActivityTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.images = np.zeros((3, 48, 48, 3), dtype=np.uint8)
        self.images[-1] = 125
        self.states = np.array([[1, 1, 2, 0], [1, 0, 2, 0], [0, 0, 0, 0]], dtype=np.float32)
        self.times = np.array([0, 0.2, 0.5])
        spec = dict(
            kind="scenario",
            size=48,
            cameras=[CAMERA],
            states=STATES,
            actions=list(ACTIONS),
            fps=SENSOR_HZ,
            horizon=1,
        )
        report = dict(
            backend="smolvla",
            seed=17,
            steps=8,
            trainable=2,
            total=10,
            base="base",
            version="adapter",
            corpus="activities",
            instructions={"a": APPROACH, "b": SURVEY},
            rank=4,
            alpha=4.0,
            batch_size=1,
            lr=0.0002,
            train_windows=10,
        )
        self.model = Mock(device="cpu", report=report)
        self.model.spec = spec
        self.model.reset.side_effect = lambda: torch.default_generator.manual_seed(report["seed"])
        self.model.predict.return_value = np.array([[0.1, 0.2, 0.7]])
        loader = patch("robodatakit.vla.load_policy", return_value=self.model)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        self.policy = load_policy("adapter", "base", corpus_digest="activities")

    def test_only_track_age_changes_across_modes(self):
        self.loader.assert_called_once_with("adapter", source="base", device="cpu")
        current = self.policy.with_mode("current")
        for policy, age in ((self.policy, 0.3), (current, 31 / SENSOR_HZ)):
            action = policy.predict(self.images, self.states, self.times, APPROACH)
            self.assertEqual(action, "wait")
            pixels, state, text = self.model.predict.call_args.args
            self.assertEqual(text, APPROACH)
            np.testing.assert_array_equal(pixels, self.images[-1:])
            np.testing.assert_allclose(state, [*self.states[-1], age])
        self.assertEqual(self.policy.report["mode"], "history")
        self.assertEqual(current.report["mode"], "current")

    def test_reset_and_interleaving_preserve_paired_noise(self):
        before = torch.get_rng_state()
        current = self.policy.with_mode("current")
        draws = []

        def sample(*args):
            draws.append(torch.rand(3))
            return draws[-1].numpy()[None]

        self.model.predict.side_effect = sample
        for arm in (self.policy, self.policy, current, current):
            arm.predict(self.images, self.states, self.times, SURVEY)
        self.policy.reset()
        self.policy.predict(self.images, self.states, self.times, SURVEY)
        self.assertFalse(torch.equal(draws[0], draws[1]))
        self.assertTrue(torch.equal(draws[0], draws[2]))
        self.assertTrue(torch.equal(draws[1], draws[3]))
        self.assertTrue(torch.equal(draws[0], draws[4]))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_reject_incompatible_model_or_data(self):
        with self.assertRaisesRegex(ValueError, "corpus"):
            load_policy("adapter", "base", corpus_digest="another corpus")
        with self.assertRaisesRegex(ValueError, "mode|current"):
            self.policy.with_mode("unbounded")
        with self.assertRaisesRegex(ValueError, "cpu or mps"):
            load_policy("adapter", "base", corpus_digest="activities", device="unknown")
        for mapping, change in (
            (self.model.report, dict(backend="reference")),
            (self.model.report, dict(instructions={"a": SURVEY})),
            (self.model.spec, dict(actions=list(reversed(ACTIONS)))),
            (self.model.spec, dict(horizon=2)),
        ):
            with patch.dict(mapping, change), self.assertRaisesRegex(ValueError, "schema"):
                load_policy("adapter", "base", corpus_digest="activities")

    def test_reject_invalid_observations_and_scores(self):
        with self.assertRaisesRegex(ValueError, "image"):
            self.policy.predict(self.images[:1], self.states, self.times, SURVEY)
        with self.assertRaisesRegex(ValueError, "instruction"):
            self.policy.predict(self.images, self.states, self.times, "other")
        self.model.predict.assert_not_called()
        for scores in (np.zeros((2, 3)), np.array([[1, np.nan, 0]])):
            self.model.predict.return_value = scores
            with self.assertRaisesRegex(ValueError, "score"):
                self.policy.predict(self.images, self.states, self.times, SURVEY)
