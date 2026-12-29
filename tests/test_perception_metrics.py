"""Check fixed-view matching, physical residuals and gap-aware miss intervals."""

import json
from math import radians, sqrt
import unittest

from robodatakit.perception_metrics import evaluate_frames

BOX = [0, 0, 10, 10]


def truth(identity=0, box=BOX, **measurements):
    return dict(id=identity, box=box, **measurements)


def detection(score=0.9, box=BOX, **measurements):
    return dict(score=score, box=box, **measurements)


def view(index, targets=(), detections=(), sequence="hall"):
    return dict(sequence=sequence, frame=index, truth=list(targets), predictions=list(detections))


class PerceptionMetricsTests(unittest.TestCase):
    def test_greedy_one_to_one_matching_ignores_predicted_identity(self):
        # The high-confidence box claims the left target. The next prediction
        # can still use the right target despite its better overlap with the left.
        targets = [truth(1), truth(2, [2, 0, 12, 10])]
        detections = [detection(0.7), detection(0.9, id=2), detection(0.6), detection(0.3)]
        frame = dict(view(0, targets, detections), session="west")
        result = evaluate_frames([frame])
        row = result["frames"][0]
        indices = [(m["prediction"], m["truth"]) for m in row["matches"]]
        self.assertEqual(indices, [(1, 0), (0, 1)])
        self.assertAlmostEqual(row["matches"][1]["iou"], 80 / 120)
        self.assertEqual(row["unmatched_predictions"], [2])
        self.assertEqual(row["unmatched_truth"], [])
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (2, 1, 0))

    def test_source_order_breaks_ties_and_thresholds_include_equality(self):
        frame = view(0, [truth(9), truth(1)], [detection(0.5, [0, 0, 5, 10])] * 3)
        row = evaluate_frames([frame])["frames"][0]
        self.assertEqual([(m["prediction"], m["truth"]) for m in row["matches"]], [(0, 0), (1, 1)])
        self.assertEqual(row["unmatched_predictions"], [2])
        strict = evaluate_frames([frame], iou_threshold=0.51)["summary"]
        self.assertEqual((strict["tp"], strict["fp"], strict["fn"]), (0, 3, 2))
        filtered = evaluate_frames([frame], score_threshold=0.51)["summary"]
        self.assertIsNone(filtered["precision"])
        self.assertEqual(filtered["recall"], 0)

    def test_negative_views_and_mislocalized_detections_use_pooled_counts(self):
        result = evaluate_frames(
            [
                view(0),
                view(1, [], [detection()]),
                view(2, [truth()], [detection(box=[10, 0, 20, 10])]),
                view(3, [truth()], [detection()]),
            ]
        )
        summary = result["summary"]
        self.assertEqual((summary["frames"], summary["tp"], summary["fp"], summary["fn"]), (4, 1, 2, 1))
        self.assertAlmostEqual(summary["precision"], 1 / 3)
        self.assertAlmostEqual(summary["recall"], 1 / 2)
        self.assertEqual(summary["range_m"]["count"], 0)
        self.assertIsNone(summary["range_m"]["mae"])
        self.assertIsNone(summary["bearing_deg"]["bias"])
        self.assertEqual(result["frames"][2]["unmatched_truth"], [0])
        self.assertEqual(result["frames"][2]["unmatched_predictions"], [0])

    def test_wrap_angles_and_pool_only_pairs_with_both_measurements(self):
        frames = [
            view(
                0,
                [truth(bearing_rad=radians(179), range_m=4)],
                [detection(bearing_rad=radians(-179), range_m=3)],
            ),
            view(
                1,
                [truth(bearing_rad=radians(-178), range_m=2)],
                [detection(bearing_rad=radians(178), range_m=5)],
            ),
            view(2, [truth(range_m=None, bearing_rad=0)], [detection(range_m=3, bearing_rad=0)]),
            view(3, [truth(range_m=7)], [detection(bearing_rad=1)]),
        ]
        result = evaluate_frames(frames)
        self.assertAlmostEqual(result["frames"][0]["matches"][0]["bearing_error_deg"], 2)
        self.assertEqual(result["frames"][0]["matches"][0]["range_error_m"], -1)
        angle = result["summary"]["bearing_deg"]
        self.assertEqual(angle["count"], 3)
        self.assertAlmostEqual(angle["bias"], -2 / 3)
        self.assertAlmostEqual(angle["mae"], 2)
        self.assertAlmostEqual(angle["rmse"], sqrt(20 / 3))
        self.assertAlmostEqual(angle["p95_abs"], 4)
        radius = result["summary"]["range_m"]
        self.assertEqual(radius, dict(count=2, mae=2, bias=1, rmse=sqrt(5), p95_abs=3))
        json.dumps(result, allow_nan=False)

    def test_nearest_rank_uses_the_nineteenth_of_twenty_residuals(self):
        rows = [view(i, [truth(range_m=1)], [detection(range_m=1 + i)]) for i in range(20)]
        self.assertEqual(evaluate_frames(rows)["summary"]["range_m"]["p95_abs"], 18)

    def test_match_visibility_gap_and_sequence_break_miss_runs(self):
        entries = [
            view(7, [truth(1)]),
            view(4, [truth(1)]),
            view(3, [truth(1)]),
            view(8, [truth(1)], sequence="stairs"),
            view(1, [truth(1), truth(2)]),
            view(2, [truth(1), truth(2)], [detection()]),
            view(0, [truth(1)]),
            view(5),
            view(6, [truth(1)]),
            view(9, [truth(1)]),
        ]
        report = evaluate_frames(entries)
        self.assertEqual([f["frame"] for f in report["frames"]], [r["frame"] for r in entries])
        runs = report["misses"]
        self.assertEqual(
            [(r["sequence"], r["id"], r["start"], r["stop"]) for r in runs],
            [
                ("hall", 1, 0, 2),
                ("hall", 1, 3, 5),
                ("hall", 1, 6, 8),
                ("hall", 1, 9, 10),
                ("hall", 2, 1, 3),
                ("stairs", 1, 8, 9),
            ],
        )
        self.assertEqual(sum(r["length"] for r in runs), report["summary"]["fn"])
        self.assertEqual(report["summary"]["longest_miss"], 2)
        self.assertEqual(report["summary"]["miss_runs"], 6)

    def test_empty_input_preserves_undefined_ratios(self):
        summary = evaluate_frames([])["summary"]
        self.assertEqual(summary["longest_miss"], 0)
        self.assertIsNone(summary["precision"])
        self.assertIsNone(summary["recall"])
        self.assertEqual(evaluate_frames([view(0, [], [detection()])])["summary"]["precision"], 0)
        json.dumps(summary, allow_nan=False)

    def test_malformed_rows_fail_even_if_below_score_threshold(self):
        for bad in [
            None,
            [None],
            [{}],
            [view(True)],
            [view(-1)],
            [view(0, sequence=" ")],
            [view(0), view(0)],
            [view(0, [truth(-1)])],
            [view(0, [truth(1), truth(1)])],
            [view(0, [truth(box=[1, 2, 1, 5])])],
            [view(0, [truth(range_m=0)])],
            [view(0, [truth(bearing_rad=float("nan"))])],
            [view(0, [], [detection(0.1, [1, 0, 3, float("inf")])])],
            [view(0, [], [detection(True)])],
            [view(0, [], [detection(1.1)])],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_frames(bad)
        for options in [
            dict(iou_threshold=0),
            dict(iou_threshold=1.1),
            dict(score_threshold=False),
            dict(score_threshold=-1),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                evaluate_frames([], **options)
