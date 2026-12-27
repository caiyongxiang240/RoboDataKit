"""Known transition times, repeated attempts and pooled review metrics."""

import unittest

from robodatakit.annotation_metrics import compare_labels, review_summary


def _labels(*phases, outcome="unknown"):
    return dict(outcome=outcome, phases=[dict(start=i, phase=p) for i, p in phases])


def _review(draft, decision, comparison=None):
    return dict(draft_id=draft, decision=decision, comparison=comparison)


class AnnotationMetricsTests(unittest.TestCase):
    def test_phase_agreement_counts_frames_but_boundary_uses_seconds(self):
        a = _labels((0, "approach"), (2, "close"), (4, "lift"), outcome="success")
        b = _labels((0, "approach"), (1, "close"), (5, "lift"))
        m = compare_labels(a, b, [0, 0.1, 0.4, 0.5, 0.6, 1.1])
        self.assertEqual((m["matching_frames"], m["frames"], m["frame_accuracy"]), (4, 6, 4 / 6))
        self.assertEqual((m["matched"], m["extra"], m["missed"]), (2, 0, 0))
        self.assertAlmostEqual(m["boundary_mae_s"], (0.3 + 0.5) / 2)
        self.assertFalse(m["outcome_agreement"])

    def test_retry_matches_the_closer_boundary_once_and_preserves_order(self):
        retry = _labels((0, "approach"), (1, "close"), (3, "approach"), (8, "close"))
        single = _labels((0, "approach"), (7, "close"))
        m = compare_labels(retry, single, range(10))
        self.assertEqual((m["matched"], m["extra"], m["missed"]), (1, 2, 0))
        self.assertEqual(m["boundary_mae_s"], 1.0)

        a = _labels((0, "approach"), (1, "close"), (2, "lift"))
        b = _labels((0, "close"), (3, "lift"), (4, "approach"), (6, "close"))
        m = compare_labels(a, b, range(7))
        # Pairing both approach→close and close→lift would reverse their order.
        self.assertEqual((m["matched"], m["extra"], m["missed"]), (1, 1, 2))
        self.assertEqual(m["boundary_mae_s"], 1.0)

    def test_reverse_transitions_cannot_match_despite_identical_times(self):
        a = _labels((0, "approach"), (1, "close"))
        b = _labels((0, "close"), (1, "approach"))
        m = compare_labels(a, b, [0, 1])
        self.assertEqual((m["matched"], m["extra"], m["missed"]), (0, 1, 1))
        self.assertIsNone(m["boundary_mae_s"])
        self.assertTrue(m["outcome_agreement"])

    def test_each_metric_has_its_own_denominator(self):
        a = _labels((0, "approach"), (2, "close"))
        b = _labels((0, "approach"), (1, "close"), outcome="failure")
        c = _labels((0, "approach"), (1, "close"), (4, "lift"))
        records = [
            _review("A", "edited", compare_labels(a, b, [0, 0.1, 0.7])),
            _review("B", "accepted", compare_labels(c, c, range(7))),
            _review("C", "rejected"),
        ]
        s = review_summary(iter(records))
        self.assertEqual((s["total"], s["edited"], s["accepted"], s["rejected"]), (3, 1, 1, 1))
        self.assertEqual(s["edit_fraction"], 1 / 3)
        self.assertEqual(s["outcome_agreement"], 1 / 2)
        self.assertEqual(s["frame_accuracy"], 9 / 10)
        self.assertEqual(s["matched"], 3)
        self.assertAlmostEqual(s["boundary_mae_s"], 0.6 / 3)
        rejected = review_summary(records[-1:])
        for key in ("outcome_agreement", "frame_accuracy", "boundary_mae_s"):
            self.assertIsNone(rejected[key])

    def test_invalid_reports_are_not_pooled(self):
        a = _labels((0, "approach"))
        valid = compare_labels(a, a, [0])
        out = _review("1", "rejected")
        for records in (
            [],
            [out, out],
            [_review("2", "pending")],
            [_review("2", "accepted")],
            [_review("2", "rejected", valid)],
            [_review("2", "edited", dict(valid, matched=1))],
        ):
            with self.subTest(records=records), self.assertRaises(ValueError):
                review_summary(records)
        with self.assertRaises(ValueError):
            compare_labels(a, a, [0, 0])
        with self.assertRaises(ValueError):
            compare_labels(a, _labels((1, "approach")), [0, 1])
