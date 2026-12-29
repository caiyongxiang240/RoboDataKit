"""Check the camera adapter offline without acquiring videos or model parameters."""

from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from examples.camera_lab import DATA, parse_boxes
from robodatakit.perception_camera import (
    SSDLite,
    WEIGHTS_SHA256,
    calibration_counts,
    choose_threshold,
    detect_sequence,
)
from robodatakit.perception_metrics import evaluate_frames


class CameraTests(unittest.TestCase):
    def test_mot_edges_clipping_and_empty_frames(self):
        text = "1,7,1,1,5,10,1,-1,-1,-1\n3,9,-1,6,9,8,1,-1,-1,-1"
        rows = parse_boxes(text, 3, 5, 10)
        self.assertEqual(rows, [[dict(id=7, box=[0, 0, 5, 10])], [], [dict(id=9, box=[0, 5, 5, 10])]])
        for invalid in ("0,1,1,1,5,10,1", "4,2,1,1,5,10,1", "2,1,1,1,5,10,0", "1,1,6,1,2,1,1"):
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                parse_boxes(invalid + ",-1,-1,-1", 3, 5, 10)

    def test_rgb_only_and_time_distribution_exclude_warmup(self):
        images = [np.full((10, 5, 3), i, dtype=np.uint8) for i in (1, 2)]
        calls = []

        def detector(image):
            calls.append(image[0, 0, 0])
            return [dict(box=[0, 0, 5, 10], score=0.7)]

        truths = [[dict(id=2, box=[0, 0, 5, 10])], []]
        clock = [0, 5_000_000, 6_000_000, 7_000_000]
        with patch("robodatakit.perception_camera.perf_counter_ns", side_effect=clock):
            rows, timing = detect_sequence(detector, iter(images), truths, sequence="camera", warmup=2)
        self.assertEqual(calls, [1, 1, 1, 2])
        self.assertEqual(timing, dict(warmup=2, samples=2, p50_ms=1.0, p95_ms=5.0))
        result = evaluate_frames(rows)["summary"]
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertIsNone(result["range_m"]["mae"])

    def test_alignment_rejects_truncation_and_malformed_input(self):
        image = np.zeros((20, 10, 3), dtype=np.uint8)
        for frames, rows in (
            ([image], []),
            ([], [[]]),
            ([], []),
            ([image[..., 0]], [[]]),
            ([image.astype(float)], [[]]),
        ):
            with self.assertRaises(ValueError):
                detect_sequence(lambda x: [], frames, rows, sequence="test")
        with self.assertRaises(ValueError):
            detect_sequence(lambda x: [], [image], [[]], sequence="test", warmup=True)

    def test_f1_threshold_and_ties(self):
        row = dict(
            sequence="calibration",
            frame=0,
            truth=[dict(box=[0, 0, 5, 10], id=1)],
            predictions=[dict(box=[0, 0, 5, 10], score=0.45), dict(box=[6, 2, 10, 5], score=0.2)],
        )
        best, grid = choose_threshold([row])
        self.assertEqual(best, 0.4)
        self.assertEqual(grid[1]["fp"], 1)
        self.assertEqual(grid[2]["f1"], grid[3]["f1"])
        self.assertEqual(grid[4]["fn"], 1)
        with self.assertRaisesRegex(ValueError, "annotated"):
            choose_threshold([dict(row, truth=[])])

    def test_calibration_transitions_follow_visible_identity_and_frame_clock(self):
        def frame(sequence, number, hit):
            left, right = [0, 0, 8, 8], [12, 0, 20, 8]
            truth = [dict(id=1, box=left), dict(id=2, box=right)]
            predictions = [dict(box=left if hit else right, score=0.8)]
            return dict(sequence=sequence, frame=number, truth=truth, predictions=predictions)

        rows = [
            frame("a", 0, True),
            frame("a", 2, False),
            frame("a", 1, True),
            frame("b", 3, False),
            frame("a", 4, False),
        ]
        got = calibration_counts(rows, 0.5)
        self.assertEqual(got["transitions"], dict(hit_hit=1, hit_miss=1, miss_hit=1, miss_miss=1))
        self.assertEqual(got["summary"]["tp"], 5)
        self.assertEqual(got["summary"]["fn"], 5)

    def test_wrong_weights_fail_before_loading_a_model(self):
        with self.assertRaisesRegex(ValueError, "COCO_V1"):
            SSDLite(__file__)

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_person_filter_and_rgb_scaling(self):
        import torch

        def model(batch):
            (image,) = batch
            self.assertEqual(tuple(image.shape), (3, 4, 5))
            self.assertEqual(image[:, 0, 0].tolist(), [1.0, 0.0, 0.0])
            self.assertFalse(torch.is_grad_enabled())
            return [
                dict(
                    labels=torch.tensor([1, 2, 1]),
                    scores=torch.tensor([0.75, 0.9, 0.8]),
                    boxes=torch.tensor([[0, 0, 3, 4], [1, 0, 3, 4], [0, 0, 0, 2]]),
                )
            ]

        detector = SSDLite.__new__(SSDLite)
        detector.person, detector.model = 1, model
        rgb = np.zeros((4, 5, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255
        self.assertEqual(detector(rgb), [dict(box=[0, 0, 3, 4], score=0.75)])

    def test_reference_matches_input_digests_and_calibration_rule(self):
        path = Path(__file__).resolve().parents[1] / "reference/camera-detection.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["detector"]["sha256"], WEIGHTS_SHA256)
        self.assertEqual({n: row["sha256"] for n, row in report["inputs"].items()}, DATA)
        calibration = report["calibration"]
        evaluation = report["evaluation"]
        self.assertNotEqual(calibration["sequence"], evaluation["sequence"])
        for point in calibration["grid"]:
            tp, fp, fn = point["tp"], point["fp"], point["fn"]
            self.assertEqual(tp + fn, 359)
            self.assertAlmostEqual(point["f1"], 2 * tp / (2 * tp + fp + fn))
        best = max(calibration["grid"], key=lambda p: (p["f1"], p["threshold"]))
        self.assertEqual(report["score_threshold"], best["threshold"])
        for key in ("tp", "fp", "fn"):
            self.assertEqual(calibration["summary"][key], best[key])
        counts = calibration["transitions"]
        self.assertEqual(sum(counts.values()), 359 - 8)  # Eight unbroken annotated tracks.
        self.assertLessEqual(counts["hit_hit"] + counts["hit_miss"], best["tp"])
        self.assertLessEqual(counts["miss_hit"] + counts["miss_miss"], best["fn"])
        summary = evaluation["summary"]
        self.assertEqual(summary["tp"] + summary["fn"], 1156)
        self.assertAlmostEqual(summary["precision"], summary["tp"] / (summary["tp"] + summary["fp"]))
        self.assertAlmostEqual(summary["recall"], summary["tp"] / 1156)
        for trial, n in [(calibration, 71), (evaluation, 179)]:
            timing = trial["timing"]
            self.assertEqual(timing["samples"], n)
            self.assertTrue(0 < timing["p50_ms"] <= timing["p95_ms"])
