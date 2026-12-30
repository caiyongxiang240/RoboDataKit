"""Check independence of the depth reference, temporal split and empirical sampler."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np

from examples import fidelity_depth as board
from robodatakit import fidelity_depth as depth


def measurements():
    rows = []
    for i, t in ((0, 0.0), (2, 0.067), (4, 0.134), (6, 0.2), (1000, 30.0), (1002, 30.067)):
        for j in range(4):
            rows.append([i, t, 1.5 + j, j, 10 * j + i % 1000])
    return rows


class CheckerboardTests(unittest.TestCase):
    def test_reject_unrecognized_input_before_decoding(self):
        with self.assertRaisesRegex(ValueError, "Freiburg 3"):
            board.run(Path(__file__))

    def test_interpolate_only_when_immediate_neighbors_have_valid_poses(self):
        times = [0, 33333, 66666, 100000, 200000]
        a, b = np.ones((25, 3)), np.ones((25, 3)) * 3
        positions = dict(zip(times, [a, b, None, b, a]))
        np.testing.assert_allclose(board.interpolate(times, positions, 11111), 1 + 2 / 3)
        for t in (-1, 42000, 90000, 130000, 210000):
            self.assertIsNone(board.interpolate(times, positions, t))

    def test_axial_residual_uses_registered_depth_units_and_valid_patch_majority(self):
        image = np.zeros((480, 640), dtype=np.uint16)
        points = np.array([[0.0, 0.0, 2.0]])
        patch = image[245:252, 317:324]
        patch.flat[:24] = 10100
        (point,) = board.patches(5, 2.0, points, image)
        self.assertTrue(np.isnan(point[-1]))
        patch.flat[24] = 14000
        (point,) = board.patches(5, 2.0, points, image)
        self.assertEqual(point[:4], (5, 2.0, 2.0, 0))
        self.assertAlmostEqual(point[-1], 20.0)


class DepthProfileTests(unittest.TestCase):
    def test_late_observations_and_guard_cannot_change_the_calibration(self):
        rows = measurements()
        original = depth.profile(rows)
        self.assertEqual(original["calibration"]["lag"], dict(pairs=12, correlation=1.0))
        for row in rows:
            if row[1] >= 30:
                row[-1] += 300
        rows.append([900, 26, 2.7, 0, -900])
        rows.append([901, 29.99, 2.7, 0, 2100])
        updated = depth.profile(rows)
        for key in ("calibration", "model"):
            self.assertEqual(updated[key], original[key])
        self.assertNotEqual(updated["evaluation"]["rows"], original["evaluation"]["rows"])
        self.assertEqual(updated["evaluation"]["patches"], 8)

    def test_duplicate_corners_and_reused_calibration_exposures_are_rejected(self):
        for row in ([0, 0, 1.5, 0, 0], [0, 32, 1.5, 5, 0], [1001, 1, 2, 1, 0]):
            with self.assertRaisesRegex(ValueError, "ordered depth"):
                depth.profile(measurements() + [row])

    def test_missing_depth_rejects_a_patch_and_reweights_the_remaining_quantiles(self):
        rows = measurements()
        rows[0][-1] = np.nan
        result = depth.profile(rows)
        self.assertEqual(result["calibration"]["invalid"], 1)
        model = result["model"]
        self.assertIsNone(depth.sample(model, 1.5, 0.24))
        minimum = model["bins"][0]["residuals_mm"][0]
        self.assertGreater(minimum, 0)
        self.assertAlmostEqual(depth.sample(model, 1.5, 0.25), 1.5 + minimum / 1000)
        json.dumps(result, allow_nan=False)

    def test_clamp_only_the_residual_band_outside_the_recording(self):
        model = depth.profile(measurements())["model"]
        for z, band in ((0.9, 0), (1.999, 0), (2, 1), (3, 2), (4, 3), (7, 3)):
            for q, idx in ((0.0, 0), (0.51, 32), (0.9999, 63)):
                self.assertAlmostEqual(
                    depth.sample(model, z, q) - z, model["bins"][band]["residuals_mm"][idx] / 1000
                )
        for z, q in ((0, 0.2), (float("nan"), 0.2), (2, -0.01), (2, 1), (2, False)):
            with self.assertRaises(ValueError):
                depth.sample(model, z, q)

    def test_invalid_or_incomplete_models_cannot_reach_the_simulator(self):
        model = depth.profile(measurements())["model"]
        for change in (
            {"support_m": [1, 3.99]},
            {"lag_correlation": 1.1},
            {"bins": model["bins"][::-1]},
            {"bins": model["bins"][:3]},
            {"evaluation": {}},
        ):
            with self.assertRaises(ValueError):
                depth.validate(dict(model, **change))
        changed = deepcopy(model)
        changed["bins"][0]["residuals_mm"].reverse()
        with self.assertRaises(ValueError):
            depth.validate(changed)
        with self.assertRaises(ValueError):
            depth.profile([r for r in measurements() if r[2] > 2])

    def test_wasserstein_distance_accounts_for_unequal_sample_counts_and_signed_bias(self):
        self.assertAlmostEqual(depth._distance([-2, 0, 2], [1, 1]), 5 / 3)
        self.assertAlmostEqual(depth._distance([-1, 1], [-1, -1, 1, 1]), 0)
        self.assertAlmostEqual(depth._distance([0], [-1, 1]), 1)

    def test_reference_has_two_distinct_temporal_windows_and_a_separate_sampler(self):
        path = Path(__file__).resolve().parents[1] / "reference" / "fidelity-depth.json"
        result = json.loads(path.read_bytes())
        self.assertEqual(result["source"]["sha256"], board.SHA256)
        self.assertEqual(result["format"], depth.FORMAT)
        depth.validate(result["model"])
        self.assertLess(result["calibration"]["end_s"], 26)
        self.assertGreaterEqual(result["evaluation"]["start_s"], 30)
        observed = result["evaluation"]
        self.assertEqual(
            sum(row["valid"] for row in observed["by_depth"]), observed["patches"] - observed["invalid"]
        )
        self.assertLess(observed["rows"][-1]["simulated"], observed["rows"][-1]["ideal"])
        self.assertGreater(
            observed["by_depth"][0]["simulated_w1_mm"], observed["by_depth"][0]["ideal_w1_mm"]
        )
