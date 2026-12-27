"""Exercise acquisition, loss and recovery on fixed and policy-dependent paths."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.cli import main
from robodatakit.scenario import Scenario, Tracker, recover, run_scenario, survey
from robodatakit.scenario_replay import export_video, render_views
from robodatakit.scenario_sensor import (
    Camera,
    camera_pose,
    depth_rays,
    measure_depth,
    motion_csv,
    project,
)


class ScenarioTests(unittest.TestCase):
    def test_motion_ticks_and_policy_boundary(self):
        calls = []

        def custom(observation, history):
            self.assertFalse(hasattr(observation, "person"))
            self.assertFalse(hasattr(observation, "robot"))
            self.assertEqual(history, tuple(calls))
            state = observation.state()
            self.assertEqual(state.dtype, np.float32)
            self.assertEqual(state.shape, (4,))
            action = "wait" if len(history) < 3 else "wander"
            calls.append((observation, action))
            return action

        trace = run_scenario(Scenario("approach_side", duration=1, turn=0), custom)
        frames = trace["frames"]
        self.assertEqual(len(calls), 16)
        self.assertEqual([r["tick"] for r in frames[:7]], [0, 3, 6, 10, 13, 16, 20])
        self.assertEqual(frames[3]["robot"], (0, 0, 0))
        self.assertEqual(frames[-1]["tick"], 50)
        self.assertAlmostEqual(frames[-1]["robot"][0], 0.15 * 0.8)
        self.assertNotEqual(frames[3]["range_m"], frames[-1]["range_m"])
        self.assertEqual(
            trace,
            run_scenario(
                Scenario(**trace["scenario"]), lambda obs, h: "wait" if len(h) < 3 else "wander"
            ),
        )

    def test_sideways_motion_requires_a_policy_to_recover(self):
        scene = Scenario("approach_side")
        trace = run_scenario(scene)
        self.assertEqual(trace, run_scenario(scene, recover))
        result = trace["summary"]
        self.assertEqual((result["losses"], result["recoveries"]), (1, 1))
        self.assertTrue(result["success"])
        self.assertAlmostEqual(result["distance_m"], 1.1, delta=0.05)
        frames = trace["frames"]
        self.assertEqual(frames[0]["track_id"], 1)
        self.assertEqual(frames[-1]["track_id"], 2)
        self.assertTrue(all(frame["range_m"] <= 1.1 for frame in frames[-6:]))
        paused = [f for f in frames if f["action"] == "wait"]
        self.assertEqual(len(paused), 30)
        self.assertTrue(all(f["robot"] == paused[0]["robot"] for f in paused))
        self.assertTrue(any(f["action"] == "wander" for f in frames))
        blocked = run_scenario(scene, lambda obs, h: "approach")
        self.assertFalse(blocked["summary"]["success"])
        self.assertEqual(blocked["summary"]["recoveries"], 0)

    def test_arrival_needs_six_readings(self):
        spec = Scenario("approach_center", distance=1, duration=4 / 15)
        self.assertFalse(run_scenario(spec)["summary"]["success"])
        full = run_scenario(Scenario("approach_center", distance=1))
        self.assertTrue(full["summary"]["success"])
        self.assertEqual(full["summary"]["frames"], 6)
        self.assertTrue(run_scenario(Scenario("approach_center"))["summary"]["success"])

    def test_search_and_sway_ablation(self):
        center = run_scenario(Scenario("wander_center"))
        self.assertIsNone(center["frames"][0]["track_id"])
        self.assertEqual(center["frames"][-1]["track_id"], 1)
        self.assertEqual(run_scenario(Scenario("wander_edge"))["summary"]["losses"], 1)
        moving = run_scenario(Scenario("wander_sway"))
        still = run_scenario(Scenario("wander_sway", sway=0), survey)
        self.assertEqual(moving["summary"]["losses"], 4)
        self.assertEqual(moving["summary"]["recoveries"], 4)
        self.assertEqual(still["summary"]["losses"], 0)
        for a, b in zip(moving["frames"], still["frames"]):
            self.assertEqual(a["robot"], b["robot"])
            self.assertEqual(a["person"], b["person"])
        self.assertTrue(all(trace["frames"][-1]["rgb"] for trace in [moving, still]))

    def test_close_target_color_depth_and_track_are_distinct(self):
        spec = Scenario("approach_close")
        original = run_scenario(spec)
        changed = run_scenario(spec, camera=Camera(correction=0))
        self.assertEqual(original["summary"]["losses"], 1)
        self.assertEqual(changed["summary"]["losses"], 0)
        a, b = original["frames"][82], changed["frames"][82]
        self.assertEqual(a["camera"], b["camera"])
        self.assertFalse(a["rgb"] or b["rgb"])
        self.assertIsNone(a["depth"])
        self.assertIsNotNone(b["depth"])
        self.assertEqual(a["track_id"], 1)
        self.assertIsNone(original["frames"][84]["track_id"])

    def test_depth_cannot_start_a_track_or_refresh_a_missing_bearing(self):
        tracker = Tracker()

        def observe(rgb, depth):
            return tracker.observe(0, (), rgb, depth, 1.5 if rgb else depth, 0.15 if rgb else None)

        np.testing.assert_array_equal(observe(False, 1.2).state(), [0, 0, 0, 0])
        self.assertEqual(observe(True, None).track_id, 1)
        self.assertIsNone(observe(False, 1.3).bearing)
        for _ in range(2):
            np.testing.assert_array_equal(observe(False, None).state(), [1, 0, 0, 0])
            self.assertEqual(observe(True, 1.5).track_id, 1)
        self.assertEqual([observe(False, None).track_id for _ in range(3)], [1, 1, None])
        self.assertEqual(observe(True, 1.2).track_id, 2)

    def test_projection_and_depth_in_front_and_behind(self):
        camera = Camera(k1=0, k2=0)
        center, axes = camera_pose(camera, (0, 0, 0), np.zeros(5))
        np.testing.assert_allclose(center, [0.06, 0, 1.15])
        rays = depth_rays(camera)
        self.assertEqual(rays.shape, (1200, 3))
        front = (3, 0, 1.7)
        visible = project(camera, center, axes, front)
        self.assertEqual(len(visible), 17)
        self.assertAlmostEqual(visible[3][0], 320)
        self.assertAlmostEqual(visible[6][0] - visible[5][0], 440 * 0.42 / 2.94)
        self.assertAlmostEqual(measure_depth(camera, rays, center, axes, front), 2.94 - 0.3, delta=0.01)
        back = (-3, 0, 1.7)
        self.assertTrue(all(p is None for p in project(camera, center, axes, back)))
        self.assertIsNone(measure_depth(camera, rays, center, axes, back))

    def test_motion_residuals_and_periodic_reuse(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.csv"
            header = "gx,gy,gz,nj1,nj2,head_joint\n"
            path.write_text(header + "0,0,-1,.5,.6,.7\n" * 24)
            with self.assertRaises(ValueError):
                motion_csv(path)
            with path.open("a") as file:
                file.write("0,0,-1,.75,.6,.7\n")
            residual = motion_csv(path)
        self.assertEqual(residual.shape, (25, 5))
        np.testing.assert_allclose(residual.mean(axis=0), 0, atol=1e-12)
        self.assertAlmostEqual(residual[-1, 2], 0.24)
        frames = run_scenario(Scenario(duration=1), lambda obs, h: "wait", motion=residual)["frames"]
        self.assertEqual(frames[0]["camera"], frames[-1]["camera"])

    def test_reject_invalid_input(self):
        for overrides in (
            {"duration": -1},
            {"move_for": 0},
            {"case": "unknown"},
            {"speed": float("nan")},
        ):
            with self.assertRaises(ValueError):
                Scenario(**overrides)
        with self.assertRaises(ValueError):
            Camera(fx=0)
        with self.assertRaises(ValueError):
            run_scenario(Scenario(), motion=np.zeros((1, 4)))
        with self.assertRaises(ValueError):
            run_scenario(Scenario(), lambda obs, h: "other")


@unittest.skipUnless(find_spec("PIL") and find_spec("av"), "requires replay extra")
class ReverseTests(unittest.TestCase):
    def test_reprojection_matches_the_policy_and_checks_pose_and_time(self):
        online = []

        def policy(obs, history):
            online.append(obs.image())
            return "wander"

        trace = json.loads(json.dumps(run_scenario(Scenario(duration=0.2), policy)))
        images = list(render_views(trace))
        self.assertEqual(len(images), 4)
        self.assertEqual(images[0].shape, (480, 640, 3))
        self.assertEqual(images[0].dtype, np.uint8)
        np.testing.assert_array_equal(images, online)
        trace["frames"][-1]["time"] = 0.21
        with TemporaryDirectory() as tmp:
            video = Path(tmp) / "broken.mp4"
            with self.assertRaisesRegex(ValueError, "clock"):
                export_video(trace, video)
            self.assertFalse(video.exists())
        trace["frames"][0]["camera"]["axes"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "pose"):
            next(render_views(trace))

    def test_commands_and_encoded_video(self):
        import av

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)
            data = path / "trace.json"
            params = path / "params.json"
            params.write_text('{"duration": 0.2}')
            self.assertEqual(
                main(["scenario", "approach_side", "--parameters", str(params), "--output", str(data)]),
                0,
            )
            trace = json.loads(data.read_text())
            self.assertEqual(trace["summary"]["frames"], 4)
            for width, flags in [(640, []), (960, ["--overview"])]:
                output = path / f"out{width}.mp4"
                self.assertEqual(
                    main(["scenario-replay", str(data), "--output", str(output), *flags]), 0
                )
                with av.open(str(output)) as container:
                    frames = list(container.decode(video=0))
                    self.assertEqual(len(frames), 4)
                    self.assertEqual(frames[0].width, width)
                    self.assertAlmostEqual(frames[-1].time, 0.2)
                with self.assertRaises(FileExistsError):
                    export_video(trace, output)
