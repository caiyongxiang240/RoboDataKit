"""Verify motion calibration, causal exposure sampling and evaluation on a separate walk."""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from robodatakit import fidelity_motion as motion


REFERENCE = Path(__file__).resolve().parents[1] / "reference/fidelity-motion.json"


def gravity(roll, pitch):
    return np.column_stack(
        (-np.sin(pitch), -np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch))
    )


def coupled_walk():
    """Pitch leads roll by one tick. Roll predicts pitch six ticks later."""
    data = np.random.default_rng(36).normal(0, 0.01, (3600, 2))
    for i in range(6, len(data)):
        data[i, 0] += 0.55 * data[i - 1, 1]
        data[i, 1] -= 0.40 * data[i - 6, 0]
    return data


class CameraTiltTests(unittest.TestCase):
    def test_signed_roll_and_pitch_with_a_centered_window_and_no_wrap(self):
        angle = np.zeros((50, 2))
        angle[12] = [0.08, -0.04]
        signal = motion.residuals(np.arange(50) / 50, 9.81 * gravity(*angle.T))
        self.assertEqual(signal.shape, (26, 2))
        np.testing.assert_allclose(signal[0], angle[12] * 24 / 25)
        np.testing.assert_allclose(signal[1], -angle[12] / 25)
        np.testing.assert_allclose(signal[13:], 0, atol=1e-12)

    def test_interpolation_unwraps_a_slow_turn_before_detrending(self):
        t = np.delete(np.arange(101), [3, 4, 51, 72]) / 100
        g = gravity(np.pi - 0.25 + 0.5 * t, 0.2 * t)
        signal = motion.residuals(t + 7.0, g)
        self.assertEqual(signal.shape, (27, 2))
        np.testing.assert_allclose(signal, 0, atol=1e-12)

    def test_coverage_requires_a_full_window_and_ordered_nonzero_measurements(self):
        t = np.arange(25) / 50
        g = np.tile([0.0, 0.0, -1.0], (25, 1))
        self.assertEqual(motion.residuals(t, g).shape, (1, 2))
        for invalid in (
            (t / 2, g),
            (t[::-1], g),
            (np.round(t, 1), g),
            (np.r_[np.nan, t[1:]], g),
            (np.r_[t[:-1], 1.0], g),
            (t, g[:-1]),
            (t, np.zeros_like(g)),
            (t, np.full_like(g, np.inf)),
        ):
            with self.assertRaises(ValueError):
                motion.residuals(*invalid)

    def test_a_hundred_millisecond_interval_survives_epoch_rounding(self):
        t = 1_690_000_000 + np.arange(25) / 10
        g = np.tile([0.0, 0.0, -1.0], (25, 1))
        self.assertEqual(motion.residuals(t, g).shape, (97, 2))
        t[-1] += 0.001
        with self.assertRaisesRegex(ValueError, "contiguous"):
            motion.residuals(t, g)

    def test_exposures_use_the_latest_completed_tick_without_extrapolation(self):
        angles = np.arange(17)[:, None] * np.array([[0.01, -0.01]])
        for frame, tick in enumerate((0, 3, 6, 10, 13, 16)):
            self.assertEqual(motion.exposure(angles, frame), tuple(angles[tick]))
        for index in (6, -1, 1.5, True):
            with self.assertRaises(ValueError):
                motion.exposure(angles, index)

    def test_angular_bound_includes_both_endpoints_and_rejects_nonfinite_tilt(self):
        limit = (0.20, -0.20)
        self.assertEqual(motion.exposure([limit], 0), limit)
        for angles in ((0.20001, 0), (0, -0.201), (np.nan, 0), (0, np.inf)):
            with self.assertRaisesRegex(ValueError, "angular envelope"):
                motion.exposure([angles], 0)


class WalkModelTests(unittest.TestCase):
    def test_fit_recovers_both_cross_axis_lags_and_the_innovation_scale(self):
        model = motion.fit(coupled_walk())
        a = np.asarray(model["coefficients"])
        expected = np.zeros((12, 2))
        expected[1, 0], expected[10, 1] = 0.55, -0.40
        np.testing.assert_allclose(a, expected, atol=0.06)
        np.testing.assert_allclose(model["innovation"], np.eye(2) * 0.01, atol=0.001)

    def test_reject_short_or_rank_deficient_training_histories(self):
        for values in (np.zeros((49, 2)), np.zeros((50, 3)), np.full((50, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "roll and pitch"):
                motion.fit(values)
        with self.assertRaisesRegex(ValueError, "innovations"):
            motion.fit(np.tile(np.arange(60)[:, None], (1, 2)))

    def test_check_joint_stability_and_lower_triangular_innovation_factor(self):
        model = json.loads(REFERENCE.read_bytes())["model"]
        unstable = np.zeros((12, 2))
        unstable[:2] = [[0.6, 0.65], [0.5, 0.6]]
        with self.assertRaisesRegex(ValueError, "unstable"):
            motion.validate(dict(model, coefficients=unstable.tolist()))
        for changes in (
            dict(hz=15),
            dict(coefficients=[[0, 0]]),
            dict(coefficients=np.full((12, 2), np.inf)),
            dict(innovation=[[0.01, 0.01], [0, 0.01]]),
            dict(innovation=[[0, 0], [0, 0.01]]),
            dict(innovation=[[0.02, 0], [0, 0.11]]),
        ):
            with self.assertRaises(ValueError):
                motion.generate(dict(model, **changes), 4)

    def test_same_seed_preserves_the_prefix_across_episode_lengths(self):
        model = json.loads(REFERENCE.read_bytes())["model"]
        sample = motion.generate(model, 92)
        self.assertEqual(sample.shape, (1226, 2))
        np.testing.assert_array_equal(sample[:750], motion.generate(model, 92, 750))
        self.assertFalse(np.array_equal(sample, motion.generate(model, 93)))
        for seed, ticks in ((True, 10), (0, -1), (0, True), (4, 100001)):
            with self.assertRaises(ValueError):
                motion.generate(model, seed, ticks)

    def test_published_motion_statistics_follow_the_frozen_model(self):
        report = json.loads(REFERENCE.read_bytes())
        score = report["evaluation"]
        # Change the held-out walk while keeping the model and all 32 seeds fixed.
        flat = motion.compare(report["model"], np.zeros((score["ticks"], 2)))
        self.assertEqual(score["replicates"], 32)
        self.assertEqual(len(score["rows"]), 9)
        for measured, control in zip(score["rows"], flat["rows"]):
            self.assertEqual(measured["metric"], control["metric"])
            self.assertEqual(control["observed"], 0)
            if measured["metric"].endswith("Wasserstein distance"):
                self.assertLess(measured["simulated"], measured["ideal"])
            else:
                self.assertGreater(measured["observed"], 0)
                self.assertAlmostEqual(measured["simulated"], control["simulated"], places=5)

    @unittest.skipUnless(find_spec("PIL"), "The motion example imports the benchmark runner")
    def test_only_the_calibration_walk_reaches_the_fit(self):
        from examples import fidelity_motion as example

        calibration = coupled_walk()[: motion.CLIP]
        holdout = -calibration
        report = json.loads(REFERENCE.read_bytes())
        source = report["calibration"]
        test = report["evaluation"]["source"]
        folder = Path("walks")
        with (
            patch.object(
                example, "window", side_effect=[(calibration, source), (holdout, test)]
            ) as window,
            patch.object(motion, "fit", return_value=report["model"]) as fit,
            patch.object(motion, "compare", return_value={}) as compare,
        ):
            example.run(folder)
        self.assertEqual(window.call_args_list[0].args, (folder / "EIL_Box.txt", source["sha256"], 55))
        self.assertEqual(window.call_args_list[1].args, (folder / "EIL_Mix.txt", test["sha256"], 0))
        self.assertNotEqual(source["sha256"], test["sha256"])
        fit.assert_called_once_with(calibration)
        compare.assert_called_once_with(report["model"], holdout)
