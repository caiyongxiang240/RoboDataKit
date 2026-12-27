"""Check independent exposure clocks, calibration perturbations and gait provenance."""

from hashlib import sha256
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.scenario import Scenario, World
from robodatakit.scenario_capture import CaptureRig, load_motion
from robodatakit.scenario_sensor import Camera, motion_csv, motion_id

ORIGIN = (0.0, 0.0, 0.0)


class CaptureTests(unittest.TestCase):
    def test_zero_perturbations_match_the_synchronous_sensors(self):
        scene = Scenario(
            distance=3.2, duration=6.2, outages=((1, 1.2, "rgb"), (2.4, 2.5, "depth"), (4, 4.2, "both"))
        )
        camera = Camera(depth_left=0.1, depth_pitch=-0.04)
        for motion in (None, np.arange(135).reshape(27, 5) * 0.0002):
            world = World(scene, camera=camera, motion=motion)
            rig = CaptureRig(scene, camera, motion)
            while not world.done:
                sample, row = world._capture()
                args = sample.time, row["tick"], world.robot
                rgb = rig.capture("rgb", *args)
                depth = rig.capture("depth", *args)
                self.assertEqual(rgb["pixels"], sample.pixels)
                self.assertEqual(rgb["pan"], sample.pan)
                self.assertEqual(rgb["status"] == "valid", world.observation.rgb)
                self.assertEqual(rgb["masked"], row["rgb_masked"])
                self.assertEqual(depth["masked"], row["depth_masked"])
                for key in ("depth", "depth_hits", "depth_coverage"):
                    self.assertEqual(depth[key], row[key])
                json.dumps([rgb, depth], allow_nan=False)
                world.step("approach")

    def test_exposure_time_moves_the_person_within_one_gait_tick(self):
        scene = Scenario(waypoints=((0.1, 2.9, 0.1),))
        rig = CaptureRig(scene, Camera())
        for channel in ("rgb", "depth"):
            later = rig.capture(channel, 0.018, 0, ORIGIN)
            earlier = rig.capture(channel, 0.002, 0, ORIGIN)
            self.assertNotEqual(later, earlier)
            self.assertEqual(rig.capture(channel, 0.018, 0, ORIGIN), later)
        self.assertEqual(rig.capture("rgb", 0.58, 29, ORIGIN)["status"], "valid")

    def test_masks_use_half_open_intervals_and_leave_no_hidden_readings(self):
        scene = Scenario(outages=((0.01, 0.015, "rgb"), (0.03, 0.04, "both")))
        rig = CaptureRig(scene, Camera())
        rgb = rig.capture("rgb", 0.01, 0, ORIGIN)
        self.assertEqual(set(rgb), {"pixels", "pan", "masked", "status"})
        self.assertEqual(rgb["status"], "masked")
        self.assertTrue(all(p is None for p in rgb["pixels"]))
        self.assertEqual(rig.capture("depth", 0.01, 0, ORIGIN)["status"], "valid")
        self.assertEqual(rig.capture("rgb", 0.015, 0, ORIGIN)["status"], "valid")
        self.assertEqual(
            rig.capture("depth", 0.03, 1, ORIGIN),
            dict(depth=None, depth_hits=0, depth_coverage=0.0, masked=True, status="masked"),
        )

    def test_partial_rgb_detection_and_depth_have_independent_status(self):
        rig = CaptureRig(Scenario(sway=0), Camera())
        edge = (0, 0, 0.6)
        rgb = rig.capture("rgb", 0, 0, edge)
        self.assertTrue(any(rgb["pixels"]))
        self.assertEqual(rgb["status"], "insufficient_landmarks")
        self.assertEqual(rig.capture("depth", 0, 0, edge)["status"], "valid")
        behind = (0, 0, pi)
        self.assertEqual(rig.capture("rgb", 0, 0, behind)["status"], "outside_view")
        self.assertEqual(rig.capture("depth", 0, 0, behind)["status"], "no_hit")

    def test_bias_precedes_both_range_limits(self):
        camera = Camera(
            offset=0, depth_fx=20, depth_fy=20, depth_cx=20.5, depth_cy=15.5, minimum=2.5, maximum=2.9
        )

        def measure(bias):
            rig = CaptureRig(Scenario(sway=0), camera, depth_bias_m=bias)
            return rig.capture("depth", 0, 0, ORIGIN)

        self.assertAlmostEqual(measure(0)["depth"], 2.7)
        self.assertAlmostEqual(measure(0.15)["depth"], 2.85)
        self.assertLess(measure(0.15)["depth_hits"], measure(0)["depth_hits"])
        for bias in (-0.25, 0.25):
            rejected = measure(bias)
            self.assertEqual(rejected["status"], "range_rejected")
            self.assertEqual(rejected["depth_hits"], 0)
            self.assertIsNone(rejected["depth"])

    def test_pitch_rotates_both_views_and_phase_shifts_only_the_gait(self):
        scene = Scenario("approach_center")
        camera = Camera()
        base = CaptureRig(scene, camera)
        tilted = CaptureRig(scene, camera, mount_pitch_rad=0.15)
        upward = CaptureRig(scene, camera, mount_pitch_rad=pi / 2)
        self.assertGreater(
            tilted.capture("rgb", 0, 0, ORIGIN)["pixels"][3][1],
            base.capture("rgb", 0, 0, ORIGIN)["pixels"][3][1],
        )
        self.assertEqual(upward.capture("depth", 0, 0, ORIGIN)["status"], "no_hit")
        advanced = CaptureRig(scene, camera, gait_phase_ticks=2)
        motion = np.zeros((3, 5))
        motion[2, 2] = 0.2
        delayed = CaptureRig(scene, camera, motion, gait_phase_ticks=-1)
        motion[:] = 0
        self.assertAlmostEqual(delayed.capture("rgb", 0, 0, ORIGIN)["pan"], 0.2)
        for channel in ("rgb", "depth"):
            self.assertEqual(
                advanced.capture(channel, 0, 0, ORIGIN), base.capture(channel, 0.04, 2, ORIGIN)
            )

    def test_clock_pose_and_perturbation_validation(self):
        scene = Scenario(duration=1)
        for options in (
            dict(gait_phase_ticks=True),
            dict(gait_phase_ticks=0.5),
            dict(depth_bias_m=np.nan),
            dict(mount_pitch_rad=np.inf),
            dict(motion=np.zeros((2, 4))),
            dict(motion=np.full((2, 5), np.nan)),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CaptureRig(scene, Camera(), **options)
        rig = CaptureRig(scene, Camera())
        for args in (
            ("both", 0, 0, ORIGIN),
            ("rgb", 0.02, 0, ORIGIN),
            ("rgb", 0.01, 1, ORIGIN),
            ("depth", 0, False, ORIGIN),
            ("depth", 1.01, 50, ORIGIN),
            ("rgb", -1, -50, ORIGIN),
            ("rgb", 0, 0, (0, 0, np.inf)),
            ("depth", 0, 0, (0, 0)),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                rig.capture(*args)

    def test_raw_recording_digest_is_separate_from_replay_identity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gait.csv"
            raw = b"gx,gy,gz,nj1,nj2,head_joint\r\n" + b"0,0,-1,0.1,0,0\r\n" * 25
            path.write_bytes(raw)
            motion, source, metadata = load_motion(path)
            self.assertEqual(source, raw)
            self.assertEqual(metadata["raw_sha256"], sha256(raw).hexdigest())
            self.assertEqual(metadata["motion_sha256"], motion_id(motion_csv(path)))
            self.assertEqual((metadata["ticks"], metadata["rate_hz"]), (25, 50))
            np.testing.assert_array_equal(motion, motion_csv(path))
            path.write_bytes(raw.replace(b"\r\n", b"\n"))
            _, _, changed = load_motion(path)
            self.assertNotEqual(metadata["raw_sha256"], changed["raw_sha256"])
            self.assertEqual(metadata["motion_sha256"], changed["motion_sha256"])
            samples, source, synthetic = load_motion()
            self.assertIsNone(samples)
            self.assertIsNone(source)
            self.assertEqual(synthetic["source"], "synthetic")
            json.dumps([metadata, synthetic], allow_nan=False)
