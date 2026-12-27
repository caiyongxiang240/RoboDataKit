"""Check timestamped motion playback and two independently calibrated camera frames."""

import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.scenario_sensor import (
    Camera,
    camera_pose,
    depth_intrinsics,
    depth_map,
    depth_pose,
    depth_rays,
    depth_summary,
    measure_depth,
    motion_csv,
    motion_id,
    project,
)


class MotionTests(unittest.TestCase):
    def recording(self, values, times=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "walk.csv"
        header = "gx,gy,gz,nj1,nj2,head_joint"
        if times is not None:
            header = "timestamp," + header
            values = np.column_stack([times, values])
        np.savetxt(path, values, delimiter=",", header=header, comments="")
        return path

    def test_resample_angles_across_a_wrapped_neck_joint(self):
        times = np.array([0, 0.05, 0.12, 0.20, 0.29, 0.38, 0.46, 0.48])
        zeros = np.zeros_like(times)
        pitch = 0.15 * times
        pan = (3.07 + times + pi) % (2 * pi) - pi
        signals = np.column_stack([-np.sin(pitch), zeros, -np.cos(pitch), pan, zeros, zeros])
        recorded = motion_csv(self.recording(signals, times + 10))
        self.assertEqual(recorded.shape, (25, 5))
        # A 25-sample clip has one period per baseline window.
        expected = np.arange(25) / 50 - 0.24
        np.testing.assert_allclose(recorded[:, 1], expected * 0.15, atol=1e-12)
        np.testing.assert_allclose(recorded[:, 2], expected, atol=1e-12)
        np.testing.assert_allclose(recorded[:, [0, 3, 4]], 0, atol=1e-12)

    def test_epoch_seconds_and_legacy_grid_identify_the_same_replay(self):
        signals = np.tile([0, 0, -1, 0, 0, 0.0], (28, 1))
        signals[0, 5] = 0.5
        legacy = motion_csv(self.recording(signals))
        timed = motion_csv(self.recording(signals, 1_800_000_000 + np.arange(28) / 50))
        np.testing.assert_array_equal(timed, legacy)
        self.assertAlmostEqual(timed[-1, 4], -0.5 / 25)
        self.assertEqual(motion_id(legacy), motion_id(timed.astype(">f8", order="F")))
        timed[1, 0] += 0.01
        self.assertNotEqual(motion_id(legacy), motion_id(timed))

    def test_reject_bad_clocks_before_interpolation(self):
        signals = np.tile([0, 0, -1, 0, 0, 0], (6, 1))
        for last in (0.39, 0.4, 0.51, np.nan, 0.47):
            with self.subTest(last=last), self.assertRaises(ValueError):
                motion_csv(self.recording(signals, [0, 0.1, 0.2, 0.3, 0.4, last]))
        clip = motion_csv(self.recording(signals, [0, 0.1, 0.2, 0.3, 0.4, 0.499]))
        self.assertEqual(len(clip), 25)

    def test_reject_ambiguous_columns_and_invalid_signals(self):
        path = self.recording(np.zeros((25, 6)))
        with self.assertRaisesRegex(ValueError, "gravity"):
            motion_csv(path)
        path.write_text("gx,gy,gz,nj1,nj2,head_joint,gx\n")
        with self.assertRaisesRegex(ValueError, "unique"):
            motion_csv(path)
        path.write_text("gx,gy,gz,nj1,nj2,head_joint\n0,0,-1,0,0\n")
        with self.assertRaisesRegex(ValueError, "line 2"):
            motion_csv(path)
        for bad in (np.zeros((3, 4)), np.full((3, 5), np.inf), np.zeros((0, 5))):
            with self.assertRaises(ValueError):
                motion_id(bad)


class DepthTests(unittest.TestCase):
    target = (3, 0, 1.7)

    def sample(self, **overrides):
        # The optical axis passes through the center of pixel (20, 15).
        camera = Camera(offset=0, depth_fx=20, depth_fy=20, depth_cx=20.5, depth_cy=15.5, **overrides)
        center, axes = camera_pose(camera, (0, 0, 0), np.zeros(5))
        return depth_map(camera, depth_rays(camera), center, axes, self.target)

    def test_native_pixel_centers_and_radial_distance(self):
        self.assertEqual(depth_intrinsics(Camera()), (27.5, 27.5, 20, 15))
        grid = self.sample()
        self.assertEqual(grid.shape, (30, 40))
        self.assertTrue(np.isnan(grid[0, 0]))
        self.assertAlmostEqual(grid[15, 20], 2.7)
        self.assertAlmostEqual(grid[15, 21], np.hypot(3, 0.15) - 0.3)
        summary = depth_summary(grid)
        self.assertEqual(summary["depth_hits"], int(np.isfinite(grid).sum()))
        self.assertAlmostEqual(summary["depth_coverage"], summary["depth_hits"] / 1200)
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)

    def test_baseline_and_orientation_move_the_depth_footprint(self):
        displaced = self.sample(depth_left=0.30)
        self.assertTrue(np.isnan(displaced[15, 20]))
        self.assertAlmostEqual(displaced[15, 22], np.hypot(3, 0.30) - 0.30)
        self.assertAlmostEqual(self.sample(depth_forward=0.2)[15, 20], 2.5)
        self.assertTrue(np.isnan(self.sample(depth_up=1)[15, 20]))
        self.assertTrue(np.isnan(self.sample(depth_yaw=pi / 2)).all())
        camera = Camera(depth_forward=0.2, depth_left=0.3, depth_up=0.4, depth_yaw=pi / 2)
        center, axes = camera_pose(camera, (0, 0, pi / 2), np.zeros(5))
        origin, rotation = depth_pose(camera, center.tolist(), axes.tolist())
        np.testing.assert_allclose(origin, [-0.3, 0.26, 1.55], atol=1e-12)
        np.testing.assert_allclose(rotation[:, 0], [-1, 0, 0], atol=1e-12)

    def test_independent_intrinsics_and_shared_measurement(self):
        center, axes = camera_pose(Camera(), (0, 0, 0), np.zeros(5))
        original = project(Camera(), center, axes, self.target)
        counts = []
        for fx in (20, 40):
            camera = Camera(depth_fx=fx)
            self.assertEqual(project(camera, center, axes, self.target), original)
            args = (camera, depth_rays(camera), center, axes, self.target)
            summary = depth_summary(depth_map(*args))
            recorded = depth_map(camera, args[1], center.tolist(), axes.tolist(), self.target)
            self.assertEqual(depth_summary(recorded), summary)
            self.assertEqual(summary["depth"], measure_depth(*args))
            counts.append(summary["depth_hits"])
        self.assertGreater(counts[1], counts[0])

    def test_range_limits_and_missing_measurements(self):
        # Reject the entire foreground when even the nearest return is inside the blind zone.
        for grid in (self.sample(minimum=2.71), self.sample(maximum=2.6)):
            self.assertEqual(depth_summary(grid), dict(depth=None, depth_hits=0, depth_coverage=0))
        summary = depth_summary(self.sample(maximum=2.701))
        self.assertEqual(summary["depth_hits"], 1)
        self.assertAlmostEqual(summary["depth"], 2.7)
        for invalid in (
            dict(maximum=0.01),
            dict(depth_fx=0),
            dict(depth_roll=np.nan),
            dict(depth_up=False),
            dict(fx=None),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Camera(**invalid)
