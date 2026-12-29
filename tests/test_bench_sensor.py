"""Exercise causal sensor delivery, path grouping and consistency with earlier loops."""

from hashlib import sha256
from importlib.util import find_spec
import json
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for the camera benchmark")

from robodatakit.bench_sensor import Sensor
from robodatakit.memory_replay import Rule, rollout
from robodatakit.mining_scene import PathShift
from robodatakit.scenario_sensor import motion_csv, motion_id

ORIGIN = (0.0, 0.0, 0.0)
SINGLE = dict(kind="single", scene=dict(case="approach_center", distance=3.2, duration=12.0))
CROSSING = dict(kind="crossing", schedule="extended")


class BenchSensorTests(unittest.TestCase):
    def test_zero_delay_reconstructs_state_images_and_identity_from_previous_releases(self):
        pairs = [
            ("clear", SINGLE),
            (PathShift("extended"), CROSSING),
            (
                PathShift("departure", side=-1, distance=3.31),
                dict(kind="crossing", schedule="departure", side=-1, distance=3.31),
            ),
        ]
        for scene, config in pairs:
            sensor = Sensor(config, {})
            run = rollout(scene, "fixed", Rule())
            for i, frame in enumerate(run["frames"]):
                packet = sensor.capture(i, frame["pose"])
                obs, view, actor, _, meta = sensor.observe(i, packet, packet)
                self.assertEqual(actor, frame["actor"])
                self.assertEqual(obs.state().tolist(), frame["state"])
                self.assertEqual(obs.track_id, frame["track"])
                self.assertEqual(sha256(view.tobytes()).hexdigest(), frame["view_sha256"])
                json.dumps(meta, allow_nan=False)

    def test_separate_exposures_keep_their_original_ranges_and_pixels(self):
        world = dict(
            kind="single",
            scene=dict(case="approach_side", move_after=0, move_for=1, outages=[[0.1, 0.5, "rgb"]]),
        )
        sensor = Sensor(world, {})
        first = sensor.capture(0, ORIGIN)
        second = sensor.capture(3, (0.3, 0.0, 0.0))
        obs, _, _, target, meta = sensor.observe(3, first, second)
        self.assertEqual(obs.time, 0.2)
        self.assertEqual(target, (3.0, 0.4))
        self.assertEqual(obs.pixels, first.color["pixels"])
        self.assertEqual(meta["depth_m"], second.depth["depth"])
        self.assertNotEqual(meta["depth_m"], first.depth["depth"])
        self.assertTrue(meta["rgb_visible"])
        obs, _, actor, _, meta = sensor.observe(4, second, None)
        self.assertEqual((meta["rgb_status"], meta["depth_status"]), ("masked", "missing"))
        self.assertFalse(obs.rgb)
        self.assertIsNone(obs.range_m)
        self.assertEqual(actor, 1)
        sensor.observe(5, None, None)
        self.assertIsNone(sensor.observe(6, None, None)[0].track_id)

    def test_inline_motion_digest_phase_and_depth_rejection(self):
        csv = "gx,gy,gz,nj1,nj2,head_joint\n" + "".join(
            f"0,0,-1,{0.1 if i == 1 else 0},0,0\n" for i in range(25)
        )
        sensor = Sensor(SINGLE, dict(gait_csv=csv))
        shifted = Sensor(
            SINGLE, dict(gait_csv=csv, gait_phase_ticks=1, depth_bias_m=0.25, camera=dict(maximum=3.0))
        )
        self.assertIsNone(Sensor(SINGLE, {}).motion_id)
        self.assertEqual(sensor.motion_id, motion_id(motion_csv(csv.encode())))
        self.assertEqual(sensor.motion_id, shifted.motion_id)
        first = sensor.capture(0, ORIGIN)
        other = shifted.capture(0, ORIGIN)
        self.assertNotEqual(first.color["pixels"], other.color["pixels"])
        self.assertEqual(first.depth["status"], "valid")
        obs, _, _, _, meta = shifted.observe(0, other, other)
        self.assertEqual(meta["depth_status"], "range_rejected")
        self.assertFalse(meta["depth_valid"])
        self.assertTrue(obs.rgb)
        self.assertIsNotNone(obs.range_m)

    def test_crossing_requires_aligned_capture_and_a_reference_before_tracking(self):
        sensor = Sensor(CROSSING, {})
        first, second = [sensor.capture(i, ORIGIN) for i in (0, 1)]
        obs, view, actor, _, meta = sensor.observe(0, None, None)
        self.assertIsNone(obs.track_id)
        self.assertIsNone(actor)
        self.assertFalse(view.any())
        self.assertEqual(meta["detections"], 0)
        for pair in ((first, second), (None, second), (second, second)):
            with self.assertRaises(ValueError):
                sensor.observe(1, *pair)
        obs, _, actor, _, meta = sensor.observe(1, first, first)
        self.assertEqual((obs.time, actor, meta["detections"]), (1 / 15, 1, 2))
        self.assertIsNone(sensor.observe(2, None, None)[0].track_id)

    def test_current_ground_truth_remains_separate_from_a_delayed_capture(self):
        sensor = Sensor(dict(kind="crossing", schedule="departure"), {})
        packet = sensor.capture(0, ORIGIN)
        obs, _, actor, target, _ = sensor.observe(30, packet, packet)
        self.assertEqual(actor, 1)
        self.assertIsNotNone(obs.track_id)
        self.assertIsNone(target)

    def test_scoring_mask_cannot_affect_the_selected_track(self):
        result = []
        for changed in (False, True):
            sensor = Sensor(CROSSING, dict(selector="motion"))
            packet = sensor.capture(0, ORIGIN)
            if changed:
                packet.mask[:] = 2
            result.append(sensor.observe(0, packet, packet))
        original, modified = result
        self.assertEqual((original[2], modified[2]), (1, 2))
        self.assertEqual(original[0], modified[0])
        np.testing.assert_array_equal(original[1], modified[1])

    def test_path_fingerprint_groups_mirrors_occlusions_and_equivalent_waypoints(self):
        base = Sensor(dict(kind="single", scene=dict(case="approach_side")), {})
        mirrored = Sensor(
            dict(
                kind="single", scene=dict(waypoints=[[5, 3, 0], [6, 3, -2]], outages=[[0, 0.1, "both"]])
            ),
            dict(mount_pitch_rad=0.08),
        )
        self.assertEqual(base.world, mirrored.world)
        self.assertNotEqual(base.world, Sensor(SINGLE, {}).world)
        first = Sensor(CROSSING, {})
        other = Sensor(dict(CROSSING, side=-1, uniform=True, schedule="brief"), dict(selector="nearest"))
        self.assertEqual(first.world, other.world)
        self.assertNotEqual(first.world, Sensor(dict(CROSSING, schedule="parallel"), {}).world)

    def test_reject_future_foreign_or_nonmonotonic_packets(self):
        sensor = Sensor(SINGLE, {})
        for packet in (sensor.capture(1, ORIGIN), Sensor(SINGLE, {}).capture(0, ORIGIN)):
            with self.assertRaises(ValueError):
                sensor.observe(0, None, packet)
        sensor.observe(1, None, None)
        for i in (True, -1, 1, 0, 200):
            with self.assertRaises(ValueError):
                sensor.observe(i, None, None)

    def test_reject_unsupported_or_ambiguous_options(self):
        for world, sensor in [
            ({}, {}),
            (dict(kind="single", scene={"hold": 3}), {}),
            (dict(kind="single", scene={"case": []}), {}),
            (dict(CROSSING, schedule="missing"), {}),
            (dict(CROSSING, distance=False), {}),
            (dict(CROSSING, distance=float("nan")), {}),
            (CROSSING, dict(selector="unknown")),
            (CROSSING, dict(camera={})),
            (SINGLE, dict(selector="nearest")),
            (SINGLE, dict(camera={"unknown": 0})),
            (SINGLE, dict(gait_csv="a filename")),
            (SINGLE, dict(gait_csv=None)),
        ]:
            with self.subTest(world=world, sensor=sensor), self.assertRaises(ValueError):
                Sensor(world, sensor)
