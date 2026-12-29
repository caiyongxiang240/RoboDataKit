"""Verify track histories, annotation boundaries and the coupled camera replay."""

from hashlib import sha256
import json
import unittest

import numpy as np

from examples.identity_lab import REFERENCE, _paired_returns
from robodatakit.identity_camera import METHODS, evaluate_tracks, track_sequence
from robodatakit.perception_camera import WEIGHTS_SHA256


LEFT = [1, 1, 6, 10]
RIGHT = [11, 1, 16, 10]


def frame(number, left, right=None, sequence="first"):
    truth = [dict(id=1, box=LEFT), dict(id=2, box=RIGHT)]
    predictions = [
        dict(track_id=track, score=0.5, box=box)
        for track, box in [(left, LEFT), (right, RIGHT)]
        if track is not None
    ]
    return dict(sequence=sequence, frame=number, truth=truth, predictions=predictions)


class CameraTrackingTests(unittest.TestCase):
    def test_swap_counts_both_identities_and_ignores_sequence_order(self):
        data = [frame(1, 7, 6), frame(0, 6, 7), frame(2, 1, 2, "second")]
        result = evaluate_tracks(data)
        summary = result["summary"]
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (6, 0, 0))
        self.assertEqual((summary["switches"], summary["adjacent_switches"]), (2, 2))
        self.assertEqual((summary["transitions"], summary["identities"]), (2, 4))
        self.assertEqual(summary["fragmentations"], 0)
        self.assertIsNone(summary["return_rate"])
        self.assertEqual([e["previous_track"] for e in result["switches"]], [6, 7])

    def test_reusing_a_number_after_following_another_person_is_not_recovery(self):
        data = [frame(0, 7), frame(1, None, 7), frame(2, 7)]
        report = evaluate_tracks(data)
        self.assertEqual(report["summary"]["switches"], 0)
        self.assertEqual(report["summary"]["eligible_returns"], 1)
        self.assertEqual(report["summary"]["return_rate"], 0.0)
        self.assertTrue(report["returns"][0]["borrowed"])
        self.assertEqual(report["summary"]["borrowed_returns"], 1)
        data[1] = frame(1, None, 8)
        self.assertEqual(evaluate_tracks(data)["summary"]["return_rate"], 1.0)

    def test_three_second_boundary_and_identity_change_after_a_gap(self):
        data = [frame(0, 2), frame(1, None), frame(2, None), frame(3, 2), frame(4, None), frame(5, 3)]
        result = evaluate_tracks(data, hz=1)
        summary = result["summary"]
        self.assertEqual((summary["gap_switches"], summary["adjacent_switches"]), (1, 0))
        self.assertEqual((summary["fragmentations"], summary["correct_returns"]), (2, 1))
        self.assertEqual(summary["return_rate"], 0.5)
        self.assertEqual(summary["changed_returns"], 1)
        self.assertEqual(result["switches"][0]["previous_frame"], 3)
        self.assertEqual(result["returns"][0]["gap_frames"], 2)
        expired = evaluate_tracks(data, hz=0.75)
        self.assertEqual(expired["summary"]["eligible_returns"], 1)
        self.assertIsNone(expired["returns"][0]["correct"])

    def test_interrupted_annotations_and_unfinished_gaps(self):
        data = [frame(0, 1), frame(1, None), frame(2, 3), frame(3, None), frame(5, 4), frame(6, None)]
        data[1]["truth"] = []
        summary = evaluate_tracks(data)["summary"]
        self.assertEqual(summary["gap_switches"], 2)
        self.assertEqual(summary["fragmentations"], 0)
        self.assertIsNone(summary["return_rate"])
        self.assertIsNone(evaluate_tracks([])["summary"]["return_rate"])

    def test_low_scores_create_misses_and_duplicates_do_not_change_identity(self):
        data = [frame(i, 1) for i in range(3)]
        data[1]["predictions"][0]["score"] = 0.49
        data[2]["predictions"].append(dict(box=LEFT, track_id=2, score=0.5))
        summary = evaluate_tracks(data)["summary"]
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (2, 1, 4))
        self.assertEqual((summary["switches"], summary["tracks"]), (0, 2))
        self.assertEqual(summary["correct_returns"], 1)

    def test_invalid_predictions_and_frame_clock(self):
        for invalid in (1, 0, -3, False, 0.5, "2", [], None):
            row = frame(1, 1, 2)
            row["predictions"][1]["track_id"] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "track IDs"):
                evaluate_tracks([row])
        with self.assertRaisesRegex(ValueError, "duplicate frame"):
            evaluate_tracks([frame(0, 1), frame(0, 2)])
        for hz in (0, -1, True, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "frame rate"):
                evaluate_tracks([], hz=hz)
            with self.assertRaisesRegex(ValueError, "frame rate"):
                list(track_sequence(None, [], hz=hz))

    def test_trackers_share_one_detection_call_per_frame_without_labels(self):
        images = [np.zeros((12, 20, 3), dtype=np.uint8) for _ in range(3)]
        calls = []

        def detect(image):
            calls.append(image)
            if len(calls) == 2:
                return []
            return [
                dict(box=LEFT, score=0.5, track_id=177, id=66),
                dict(box=RIGHT, score=0.49, track_id=90),
            ]

        rows = track_sequence(detect, images)
        first = next(rows)
        self.assertEqual(len(calls), 1)
        for method in METHODS:
            self.assertEqual(first[method], [dict(box=LEFT, score=0.5, track_id=1)])
        self.assertEqual(next(rows), dict(motion=[], appearance=[]))
        self.assertEqual(next(rows), first)
        self.assertEqual(len(calls), 3)

    def test_pair_returns_by_annotated_identity_and_frame_numbers(self):
        original = evaluate_tracks([frame(0, 1), frame(1, None), frame(2, 1)])
        changed = evaluate_tracks([frame(0, 2), frame(1, None), frame(2, 3)])
        report = _paired_returns(dict(motion=changed, appearance=original))
        self.assertEqual(report, dict(both=0, motion_only=0, appearance_only=1, neither=0))
        with self.assertRaisesRegex(ValueError, "same detection gaps"):
            _paired_returns(dict(motion=original, appearance=evaluate_tracks([])))

    def test_reference_retains_the_frozen_detections_and_thresholds(self):
        source = json.loads(REFERENCE.read_bytes())
        results = json.loads((REFERENCE.parent / "camera-tracking.json").read_bytes())
        self.assertEqual(results["reference_sha256"], sha256(REFERENCE.read_bytes()).hexdigest())
        self.assertEqual(results["weights_sha256"], WEIGHTS_SHA256)
        for key in ("score_threshold", "iou_threshold"):
            self.assertEqual(results[key], source[key])
        for split in ("calibration", "evaluation"):
            self.assertEqual(results[split]["sequence"], source[split]["sequence"])
            paired = results[split]["paired_returns"]
            self.assertNotIn("events", results[split])
            for method in METHODS:
                row = results[split]["methods"][method]
                self.assertEqual(sum(paired.values()), row["eligible_returns"])
                self.assertEqual(paired["both"] + paired[method + "_only"], row["correct_returns"])
                for key in ("frames", "tp", "fp", "fn", "precision", "recall"):
                    self.assertEqual(row[key], source[split]["summary"][key])
                self.assertEqual(row["gap_switches"] + row["adjacent_switches"], row["switches"])
                self.assertLessEqual(row["switches"], row["transitions"])
                self.assertEqual(
                    row["correct_returns"] + row["borrowed_returns"] + row["changed_returns"],
                    row["eligible_returns"],
                )
                self.assertLessEqual(row["eligible_returns"], row["fragmentations"])
                self.assertAlmostEqual(
                    row["return_rate"], row["correct_returns"] / row["eligible_returns"]
                )
