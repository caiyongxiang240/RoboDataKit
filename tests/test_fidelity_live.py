"""Exercise the live camera interface offline without downloading a checkpoint."""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("The calibrated camera requires Pillow")

from examples import fidelity_live as study
from robodatakit.batch_store import digest
from robodatakit.perception_camera import WEIGHTS_SHA256


class LiveTests(unittest.TestCase):
    def test_live_detector_uses_enrollment_once_then_only_the_current_image(self):
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        depth = np.zeros((120, 160), dtype=np.uint16)
        depth[20:52, 44:76] = 2700
        first = [dict(score=1.0, box=[1, 2, 3, 4])]
        body = dict(box=[40, 0, 80, 100], score=0.2)
        network = Mock(side_effect=[[body, dict(body, score=0.19)], []])
        detector = study.Live(network)
        self.assertEqual(detector.step(0, first, rgb, depth)[0], first)
        network.assert_not_called()
        with patch.object(study, "perf_counter_ns", side_effect=[0, 7_000_000, 8_000_000, 17_000_000]):
            rows, stats = detector.step(1, None, rgb, depth)
            second = rgb.copy()
            second[:] = 62
            self.assertEqual(detector.step(2, None, second, depth)[0], [])
        self.assertEqual(stats, dict(inputs=1, invalid=0))
        self.assertEqual(rows[0]["box"], [44, 20, 76, 52])
        self.assertEqual(rows[0]["range_m"], 2.7)
        self.assertEqual(detector.samples, [7.0, 9.0])
        self.assertIs(network.call_args_list[0].args[0], rgb)
        self.assertIs(network.call_args_list[1].args[0], second)

    def test_clipped_empty_or_unmeasurable_torsos_cannot_steer(self):
        bodies = [dict(score=0.7, box=b) for b in ([-1, 0, 10, 25], [4, 4, 4.1, 4.1], [0, 0, 100, 150])]
        detector = study.Live(lambda rgb: bodies)
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        depth = np.zeros((120, 160), dtype=np.uint16)
        rows, stats = detector.step(1, [], rgb, depth)
        self.assertEqual(rows, [])
        self.assertEqual(stats, dict(inputs=3, invalid=3))

    def test_every_exposure_after_enrollment_runs_inference_in_both_futures(self):
        angles = np.zeros((750, 2))
        network = Mock(return_value=[])
        report, samples = study.compare(angles, network)
        garment = report["results"]["Garment"]
        live = report["results"]["SSDLite"]
        self.assertEqual(len(live), 4)
        self.assertEqual(sum(r["queries"] for r in live), network.call_count)
        self.assertEqual(len(samples), network.call_count)
        for control, row in zip(garment, live):
            self.assertEqual((row["geometry"], row["future"]), (control["geometry"], control["future"]))
            self.assertEqual((row["accepted"], row["detections"]), (0, 0))
            self.assertIsNone(row["recovered_at"])
            self.assertEqual(row["outcome"], "timeout")

    def test_published_probe_preserves_the_motion_source_and_temporal_order(self):
        source = Path(__file__).resolve().parents[1] / "reference/fidelity-live.json"
        report = json.loads(source.read_bytes())
        self.assertEqual(report["source"]["sha256"], study.MIX)
        self.assertEqual(report["weights_sha256"], WEIGHTS_SHA256)
        self.assertEqual(report["protocol"], digest(study.reid_plan.load(study.DESIGN)))
        self.assertEqual(report["crop"], list(study.CROP))
        self.assertEqual((report["setting"]["arm"], report["setting"]["policy"]), ("Observe", "History"))
        self.assertNotIn("timing", report)
        results = report["results"]
        self.assertEqual([sum(r["clean"] for r in results[m]) for m in ("Garment", "SSDLite")], [2, 1])
        self.assertEqual(sum(r["queries"] for r in results["SSDLite"]), 867)
        for rows in results.values():
            for row in rows:
                self.assertLessEqual(row["detected_after_hide"], row["visible_after_hide"])
                self.assertLessEqual(row["correct_after_hide"], row["accepted_after_hide"])
                self.assertLessEqual(row["accepted_after_hide"], row["accepted"])
                if row["future"] == "departure":
                    self.assertIsNone(row["recovered_at"])
                    self.assertEqual(row["wrong_intervals"], 0)
                else:
                    self.assertEqual(row["recovered_at"], study.reid_plan.CLEAR + row["recovery_frames"])
                    if row["clean"]:
                        self.assertGreaterEqual(row["approach_start"], row["recovered_at"])
