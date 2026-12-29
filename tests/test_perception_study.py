"""Check causal image access, sensor timing, physical outcomes and the installed study path."""

from contextlib import redirect_stdout
from dataclasses import replace
import gzip
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from robodatakit.clean_tables import save_json
from robodatakit.cli import main
from robodatakit.perception_replay import Case, _truth, losses, predictions, run_visual
from robodatakit.perception_study import miss_parameters, miss_schedule, study
from robodatakit.scenario import Scenario
from robodatakit.scenario_async import run_latency
from robodatakit.scenario_sensor import Camera
from robodatakit.scenario_timing import Timing
from robodatakit.trajectory_alignment import _image
from robodatakit.trajectory_dataset import build_trajectories

REFERENCE = Path(__file__).resolve().parents[1] / "reference/camera-detection.json"
CONVERT = all(find_spec(n) for n in ("av", "PIL", "pandas"))


def proposal(image):
    return [dict(box=[60, 10, 100, 110], score=0.95, range_m=2.9)]


class ReplayTests(unittest.TestCase):
    def test_landmark_control_reproduces_v24(self):
        scene = Scenario(duration=2.0, outages=[(0.6, 1.1, "both")])
        for timing in (
            Timing(),
            Timing(
                rgb_hz=30,
                depth_hz=10,
                rgb_delay_ms=25,
                depth_delay_ms=75,
                command_ms=15,
                inference_ms=40,
            ),
        ):
            for controller in ("fixed", "pursuit"):
                case = Case(scene, timing, controller, Camera())
                old = run_latency(scene, timing, controller=controller)
                current = run_visual(case, None, delay_ms=timing.inference_ms)
                self.assertEqual(old["decisions"], current["decisions"])
                self.assertEqual(old["skipped"], current["skipped"])
                for key in ("robot", "sensor_arrival", "end", "verified", "final_gap_m"):
                    self.assertEqual(old["summary"][key], current["summary"][key])

    def test_physical_reference_uses_capture_and_base_pose(self):
        scene = Scenario(distance=3, lateral=1, move_after=0, move_for=1)
        packet = dict(capture=1500, available=1800, pixels=[(0, 0), (639, 479), None])
        (target,) = _truth(scene, (2, 0, 0.1), packet, 3000)
        self.assertEqual(target["box"], [0, 0, 160, 120])
        self.assertAlmostEqual(target["range_m"], np.hypot(1, 0.5))
        self.assertAlmostEqual(target["bearing_rad"], np.arctan2(0.5, 1) - 0.1)
        (box,) = predictions(proposal, None, Camera(cx=360), 0.25)
        self.assertAlmostEqual(box["bearing_rad"], 0.25 + np.arctan2(10, 110))

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_delayed_input_is_inferred_once_and_only_after_delivery(self):
        clock = Timing(rgb_hz=5, depth_hz=15, rgb_delay_ms=30, arrival_overrides=[("rgb", 1, 350)])
        case = Case(Scenario(duration=1.1), clock, "fixed", Camera())
        seen = []

        def observe(image):
            self.assertEqual((image.shape, image.dtype), ((120, 160, 3), np.uint8))
            seen.append(sha256(image.tobytes()).hexdigest())
            return proposal(image)

        run = run_visual(case, observe, delay_ms=0)
        self.assertEqual(seen, [p["sha256"] for p in run["frames"].values()])
        self.assertNotIn(1, run["frames"])
        self.assertFalse(run["decisions"][0]["detected"])
        self.assertLess(len(seen), len(run["decisions"]))
        for row in run["frames"].values():
            self.assertLessEqual(row["capture"], row["available"])
            self.assertLessEqual(row["available"], row["start"])

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_new_path_never_reuses_archived_future_images(self):
        scene = Scenario(distance=3.6, duration=1.5)
        source = run_latency(scene, controller="pursuit")
        case = Case.from_trace(source)
        archived = {
            i: sha256(_image(p).tobytes()).hexdigest() for i, p in enumerate(source["packets"]["rgb"])
        }
        source["packets"].clear()
        source["decisions"].clear()
        run = run_visual(case, proposal, delay_ms=0, drop=[0])
        self.assertEqual(run["decisions"][0]["action"], "wander")
        self.assertEqual(run["frames"][0]["sha256"], archived[0])
        self.assertTrue(any(p["sha256"] != archived[k] for k, p in run["frames"].items() if k > 0))

    def test_miss_chains_use_physical_time_and_calibration_only(self):
        data = json.loads(REFERENCE.read_text())
        model = miss_parameters(data)
        data["evaluation"]["summary"] = {}
        self.assertEqual(miss_parameters(data), model)
        self.assertEqual(model["p95_ms"], 32)
        self.assertAlmostEqual(model["after_hit"], 16 / 293)
        self.assertAlmostEqual(model["after_miss"], 41 / 58)
        case = Case(Scenario(duration=4), Timing(), "fixed", Camera())
        fast = replace(case, timing=Timing(rgb_hz=30, inference_ms=100))
        times = miss_schedule(case, model, 26)
        self.assertTrue(times)
        self.assertEqual(times, [i // 2 for i in miss_schedule(fast, model, 26) if i % 2 == 0])
        data["evaluation"]["sequence"] = data["calibration"]["sequence"]
        with self.assertRaisesRegex(ValueError, "independent"):
            miss_parameters(data)

    def test_recovery_clock_excludes_unfinished_inference(self):
        rows = [
            dict(complete=t, track_id=k)
            for t, k in [(150, 1), (200, None), (1200, 2), (1310, None), (1380, 3)]
        ]
        self.assertEqual(
            losses(rows, 1000, 1350),
            [
                dict(lost=200, recovered=1200, within_one_second=True),
                dict(lost=1310, recovered=None, within_one_second=False),
            ],
        )
        self.assertEqual(losses(rows, 1000, 1200)[0]["recovered"], 1200)

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_false_stops_use_actual_gap_not_inferred_range(self):
        case = Case(Scenario(duration=0.8, distance=3.6), Timing(), "pursuit", Camera())
        run = run_visual(case, lambda im: [dict(proposal(im)[0], range_m=1.0)], delay_ms=0)
        self.assertTrue(run["summary"]["false_stop"])
        self.assertFalse(run["summary"]["verified"])
        self.assertEqual(len(run["decisions"]), 6)
        self.assertAlmostEqual(run["summary"]["final_gap_m"], 3.6)

    def test_bad_plans_fail_before_expensive_replay(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            for delays in ([32], [0, -1], [0, 0], [0, True]):
                with self.assertRaisesRegex(ValueError, "delays"):
                    study(path, path.parent / "output-perception", delays=delays)


class CommandTests(unittest.TestCase):
    def test_score_and_camera_accept_the_same_frame_schema(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            labels = [[dict(id=1, box=[60, 10, 100, 110])]]
            save_json(root / "labels", labels)
            with (
                patch("robodatakit.perception_camera.SSDLite", return_value=proposal),
                patch(
                    "robodatakit.perception_cli._video",
                    return_value=[np.zeros((120, 160, 3), dtype=np.uint8)],
                ),
            ):
                self.assertEqual(
                    main(
                        [
                            "perception-camera",
                            "clip.mp4",
                            "--labels",
                            str(root / "labels"),
                            "--weights",
                            "local.pth",
                            "--output",
                            str(root / "detected"),
                        ]
                    ),
                    0,
                )
            camera = json.loads((root / "detected").read_text())
            save_json(root / "frames", camera["observations"])
            self.assertEqual(
                main(["perception-score", str(root / "frames"), "--output", str(root / "scores")]), 0
            )
            self.assertEqual(json.loads((root / "scores").read_text())["summary"], camera["summary"])
            self.assertEqual(camera["summary"]["tp"], 1)

    @unittest.skipUnless(CONVERT, "install the convert extra")
    def test_end_to_end_grouping_controls_and_local_report(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            sources = []
            for i, distance in enumerate((2.8, 3.6)):
                for delay in (0, 100):
                    label = f"{i}-{delay}.json"
                    trace = run_latency(
                        Scenario(duration=1.4, distance=distance),
                        Timing(inference_ms=delay),
                        controller="pursuit",
                    )
                    save_json(root / label, trace)
                    sources.append(dict(trace=label))
            save_json(root / "plan.json", dict(sources=sources))
            dataset = root / "dataset"
            build_trajectories(root / "plan.json", dataset)
            out = root / "report"
            self.assertEqual(
                main(
                    [
                        "perception-study",
                        str(dataset),
                        "--calibration",
                        str(REFERENCE),
                        "--seeds",
                        "26",
                        "27",
                        "--output",
                        str(out),
                    ]
                ),
                0,
            )
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["fit_episodes"], [0, 1])
            self.assertEqual({v["sequence"] for v in report["views"]}, {"episode-002", "episode-003"})
            # Replacing inference delay collapses the two variants to one physical case.
            self.assertEqual(len(report["conditions"]), 9)
            self.assertEqual(len(report["runs"]), 12)
            self.assertEqual([p["first_action_change"] for p in report["probes"]], [0, None])
            self.assertTrue(report["bias_checks"][-1]["false_stop"])
            for run in report["runs"]:
                self.assertEqual(run["sources"], [2, 3])
                detail = json.loads(gzip.decompress((out / run["path"]).read_bytes()))
                self.assertEqual(detail["summary"]["verified"], run["verified"])
                self.assertEqual(detail["method"], run["method"])
            page = (out / "report.html").read_text(encoding="utf-8")
            self.assertNotIn("___PERCEPTION_JSON___", page)
            self.assertIn("episode-002", page)
            with self.assertRaisesRegex(ValueError, "new output"):
                study(dataset, out)
