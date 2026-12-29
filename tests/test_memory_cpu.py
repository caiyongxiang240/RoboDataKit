"""Check causal feature construction and the controlled CPU memory comparison."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to build the mobile activity corpus")

from robodatakit.memory_cpu import _examples, _features, fit
from robodatakit.vision_corpus import read_corpus
from robodatakit.vla_scenario import APPROACH, SURVEY, scenario_demo


def window(n=31):
    return (
        np.zeros((n, 48, 48, 3), dtype=np.uint8),
        np.zeros((n, 4), dtype=np.float32),
        np.arange(n) / 15,
    )


class FeatureTests(unittest.TestCase):
    def test_intervals_use_sensor_times_and_exclude_the_current_track(self):
        images, states, times = window(2)
        states[:, 0] = 1
        for ticks, expected in ((10, [1, 1, 1]), (20, [0, 1, 1]), (30, [0, 0, 1]), (31, [0, 0, 0])):
            times[1] = ticks / 15
            x = _features(images, states, times, APPROACH, "history")
            shifted = _features(images, states, times + 32, APPROACH, "history")
            np.testing.assert_array_equal(x[-3:], expected)
            np.testing.assert_array_equal(x, shifted)

    def test_the_current_control_cannot_use_the_past_or_window_length(self):
        images, states, times = window()
        before = _features(images[-1:], states[-1:], times[-1:], APPROACH, "current")
        images[:-1] = 255
        states[:-1] = 1
        after = _features(images, states, times, APPROACH, "current")
        np.testing.assert_array_equal(before, after)
        with_past = _features(images, states, times, APPROACH, "history")
        np.testing.assert_array_equal(with_past[:-3], after[:-3])
        np.testing.assert_array_equal(with_past[-3:], [1, 1, 1])

    def test_reject_future_unaligned_and_oversized_windows(self):
        images, states, times = window()
        for invalid in (times[::-1], times[:-1], np.zeros_like(times), times + np.inf):
            with self.assertRaises(ValueError):
                _features(images, states, invalid, APPROACH, "history")
        with self.assertRaises(ValueError):
            _features(*window(32), APPROACH, "history")
        with self.assertRaises(ValueError):
            _features(images, np.ones((31, 5)), times, APPROACH, "current")
        with self.assertRaises(ValueError):
            _features(images, states, times, "unknown", "history")


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "corpus"
            scenario_demo(root)
            cls.corpus = read_corpus(root)
        cls.current = fit(cls.corpus, mode="current", seed=28)
        cls.history = fit(cls.corpus, mode="history", seed=28)

    def test_hold_capacity_updates_sampling_and_initialization_fixed(self):
        a, b = self.current.report, self.history.report
        for key in (
            "corpus",
            "seed",
            "steps",
            "batch_size",
            "lr",
            "trainable",
            "linear_macs",
            "initial_sha256",
            "batches_sha256",
            "train_examples",
            "validation_examples",
        ):
            self.assertEqual(a[key], b[key], key)
        self.assertEqual(a["trainable"], sum(p.size for p in self.current.weights.values()))
        self.assertNotEqual(a["weights_sha256"], b["weights_sha256"])
        self.assertEqual(fit(self.corpus, mode="history", seed=28).report, b)

    def test_only_prior_observations_in_the_same_episode_enter_history(self):
        changed = deepcopy(self.corpus)
        for ep in changed.train:
            ep["q"][:, 4] = 42
        original, _ = _examples(self.corpus, "train", "history")
        same, _ = _examples(changed, "train", "history")
        np.testing.assert_array_equal(same, original)
        end = len(changed.train[0]["q"])
        np.testing.assert_array_equal(original[end, -3:], [0, 0, 0])
        changed.train[0]["q"][20:, 0] = 0
        changed.images[20:end] = 255
        altered, _ = _examples(changed, "train", "history")
        np.testing.assert_array_equal(altered[:20], original[:20])
        np.testing.assert_array_equal(altered[end:], original[end:])

    def test_validation_cannot_change_trained_parameters(self):
        changed = deepcopy(self.corpus)
        changed.validation[0]["u"][:] = [0, 0, 1]
        model = fit(changed, mode="history", seed=28)
        self.assertEqual(model.report["weights_sha256"], self.history.report["weights_sha256"])
        self.assertNotEqual(
            model.report["validation_correct"], self.history.report["validation_correct"]
        )

    def test_reset_and_changed_instruction_on_matched_observations(self):
        images, states, times = window()
        states[-1] = [1, 1, 2, 0.2]
        for model in (self.current, self.history):
            self.assertEqual(model.predict(images, states, times, APPROACH), "approach")
            self.assertEqual(model.predict(images, states, times, SURVEY), "wander")
        states[-1] = 0
        states[-2, 0] = 1
        self.assertEqual(self.history.predict(images, states, times, APPROACH), "wait")
        self.history.reset()
        self.assertEqual(self.history.predict(images[-1:], states[-1:], times[-1:], APPROACH), "wander")

    def test_invalid_configuration_and_non_categorical_demonstrations(self):
        for mode, seed in (("rule", 0), ("current", True), ("history", -1)):
            with self.assertRaises(ValueError):
                fit(self.corpus, mode=mode, seed=seed)
        changed = deepcopy(self.corpus)
        changed.train[0]["u"][0] = [1, 1, 0]
        with self.assertRaisesRegex(ValueError, "one-hot"):
            fit(changed, mode="current", seed=0)
