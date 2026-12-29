"""Separate association errors from detection errors in the offline camera comparison."""

import json
from math import sqrt
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from examples import identity_lab
from robodatakit.reid_hota import THRESHOLDS, evaluate_hota


def row(i, identities, predictions, sequence="walk"):
    """Construct ten-pixel boxes at a requested horizontal coordinate."""

    def box(x):
        return [x, 0, x + 10, 10]

    return dict(
        sequence=sequence,
        frame=i,
        truth=[dict(id=who, box=box(x)) for who, x in identities],
        predictions=[dict(track_id=track, box=box(x), score=0.5) for track, x in predictions],
    )


class HotaTests(unittest.TestCase):
    def test_switching_both_identifiers_only_reduces_association_accuracy(self):
        truth = [(1, 0), (2, 20)]
        stable = row(0, truth, truth)
        swapped = row(1, truth, [(2, 0), (1, 20)])
        self.assertEqual(evaluate_hota([stable])["HOTA"], 1.0)
        result = evaluate_hota([stable, swapped])
        self.assertEqual(result["DetA"], 1.0)
        self.assertAlmostEqual(result["AssA"], 1 / 3)
        self.assertAlmostEqual(result["HOTA"], sqrt(1 / 3))

    def test_average_geometric_means_after_testing_inclusive_iou_thresholds(self):
        first = row(0, [(0, 0)], [(1, 0)])
        second = row(1, [(0, 0)], [(2, 0)])
        second["predictions"][0]["box"][2] = 5
        score = evaluate_hota([first, second])
        self.assertEqual(len(score["thresholds"]), 19)
        self.assertEqual([r["alpha"] for r in score["thresholds"]], [i / 20 for i in range(1, 20)])
        self.assertEqual([r["tp"] for r in score["thresholds"]], [2] * 10 + [1] * 9)
        self.assertAlmostEqual(score["HOTA"], (10 * sqrt(1 / 2) + 9 * sqrt(1 / 6)) / 19)
        self.assertNotAlmostEqual(score["HOTA"], sqrt(score["DetA"] * score["AssA"]))

    def test_global_alignment_can_prefer_a_consistent_track_over_local_overlap(self):
        truth = [(1, 0), (2, 20)]
        frames = [row(i, truth, truth) for i in range(3)]
        # At the crossing, the established tracks have 2/3 overlap with their
        # original identities and perfect overlap with the other person.
        frames.append(row(3, [(1, 0), (2, 2)], [(1, 2), (2, 0)]))
        scores = evaluate_hota(frames)["thresholds"]
        self.assertEqual(scores[12]["tp"], 8)
        self.assertEqual(scores[12]["AssA"], 1.0)
        self.assertEqual(scores[13]["tp"], 6)
        self.assertAlmostEqual(scores[13]["AssA"], 0.6)
        self.assertAlmostEqual(scores[13]["DetA"], 0.6)

    def test_frame_order_and_reusing_a_track_in_a_different_video(self):
        frames = [row(0, [(1, 0)], [(3, 0)]), row(0, [(2, 0)], [(3, 0)], "bus")]
        self.assertEqual(evaluate_hota(frames), evaluate_hota(frames[::-1]))
        self.assertEqual(evaluate_hota(frames)["AssA"], 1.0)

    def test_rectangular_assignments_misses_and_low_scores(self):
        frames = [
            row(0, [(0, 0), (1, 30)], [(1, 30)]),
            row(1, [(1, 30)], [(1, 30), (2, 50)]),
            row(2, [], [(3, 0)]),
            row(3, [(0, 0)], []),
            row(4, [], []),
        ]
        score = evaluate_hota(frames)
        self.assertEqual(score["AssA"], 1.0)
        self.assertAlmostEqual(score["DetA"], 2 / 6)
        low = evaluate_hota(frames, score_threshold=0.51)
        for item in low["thresholds"]:
            self.assertEqual((item["tp"], item["fp"], item["fn"]), (0, 0, 4))
        self.assertEqual(low["HOTA"], 0)
        self.assertEqual(evaluate_hota([])["HOTA"], 0)

    def test_reject_duplicate_frames_ids_and_malformed_filters(self):
        valid = row(0, [], [])
        for sample in (
            [valid, valid],
            [row(1, [(1, 0), (1, 30)], [])],
            [row(1, [], [(1, 0), (1, 30)])],
            [row(1, [], [(False, 0)])],
            [row(1, [], [], " ")],
            [row(-1, [], [])],
        ):
            with self.assertRaises(ValueError):
                evaluate_hota(sample)
        for threshold in (-1, True, float("nan"), 2):
            with self.assertRaises(ValueError):
                evaluate_hota([valid], score_threshold=threshold)

    def test_hota_is_opt_in_and_can_accompany_per_gap_events(self):
        report = dict(tp=1, fp=0, fn=0, frames=1)
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        def detector(_):
            return [dict(score=0.9, box=[1, 1, 11, 11])]

        with (
            patch.object(identity_lab, "images", return_value=[image]),
            patch.object(identity_lab, "ZipFile") as archive,
        ):
            archive.return_value.__enter__.return_value.read.return_value = b"1,8,2,2,10,10,1,-1,-1,-1"
            inputs = (Path("clips"), detector, "walk", report, 25, 0.2, 0.5)
            original = identity_lab._measure(*inputs, include_events=True)
            result = identity_lab._measure(*inputs, include_events=True, hota=True)
        self.assertIn("events", original)
        self.assertNotIn("hota", original)
        self.assertEqual(result.pop("hota")["appearance"]["HOTA"], 1.0)
        self.assertEqual(result, original)

    def test_reference_preserves_existing_counts_and_aggregates_all_thresholds(self):
        folder = identity_lab.REFERENCE.parent
        enhanced = json.loads((folder / "reid-camera.json").read_bytes())
        self.assertEqual(enhanced.pop("input_sha256"), identity_lab.DATA)
        for split in ("calibration", "evaluation"):
            stats = enhanced[split].pop("hota")
            self.assertEqual(set(stats), {"motion", "appearance"})
            for method, summary in stats.items():
                base = enhanced[split]["methods"][method]
                rows = summary["thresholds"]
                self.assertEqual(tuple(r["alpha"] for r in rows), THRESHOLDS)
                for r in rows:
                    self.assertEqual(r["tp"] + r["fn"], base["tp"] + base["fn"])
                    self.assertEqual(r["tp"] + r["fp"], base["tp"] + base["fp"])
                    self.assertAlmostEqual(r["HOTA"], sqrt(r["DetA"] * r["AssA"]))
                for key in ("HOTA", "DetA", "AssA"):
                    self.assertAlmostEqual(summary[key], sum(r[key] for r in rows) / len(rows))
        self.assertEqual(enhanced, json.loads((folder / "camera-tracking.json").read_bytes()))
