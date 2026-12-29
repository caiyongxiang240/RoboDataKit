"""Check online association, ambiguous returns and track retirement on synthetic observations."""

from itertools import product
from math import inf, nan
import unittest

import numpy as np

from robodatakit.identity_tracker import Tracker, _assign, describe, distance


def person(x, feature=(1, 0)):
    return dict(box=[x, 0, x + 10, 30], score=0.9, feature=feature)


class AppearanceTests(unittest.TestCase):
    def test_clipped_crop_trims_background_and_separates_upper_and_lower_colors(self):
        rgb = np.zeros((16, 20, 3), dtype=np.uint8)
        rgb[:8, :, 0] = 255
        rgb[8:, :, 1] = 255
        area = [-5, 0, 25, 24]
        original = describe(rgb, area)
        self.assertEqual(original.shape, (1024,))
        self.assertAlmostEqual(original.sum(), 1.0)
        self.assertEqual(distance(original, describe(rgb[::-1], area)), 1.0)
        rgb[:, :3] = 100
        rgb[:, -3:] = 100
        self.assertEqual(distance(original, describe(rgb, area)), 0.0)

    def test_total_variation_normalizes_counts(self):
        self.assertAlmostEqual(distance([3, 1], [1, 0]), 0.25)
        self.assertEqual(distance([3, 1], [6, 2]), 0)
        for values in ([0, 0], [-1, 2], [inf, 0], [1, 2, 3], [[1, 2]], None):
            with self.assertRaises(ValueError):
                distance(values, [1, 2])

    def test_invalid_crops_and_images(self):
        rgb = np.zeros((16, 20, 3), dtype=np.uint8)
        for box in ([20, 8, 24, 10], [0, 2, 1, 2], [0, 0, 1, nan]):
            with self.assertRaises(ValueError):
                describe(rgb, box)
        for image in (rgb[..., 0], rgb.astype(float)):
            with self.assertRaises(ValueError):
                describe(image, [0, 0, 5, 10])


class AssignmentTests(unittest.TestCase):
    def test_joint_assignment_beats_greedy_and_excludes_blocked_edges(self):
        self.assertEqual(_assign([[0.1, 0.2], [0.15, inf]]), [1, 0])
        self.assertEqual(_assign([[inf], [0.9], [0.1]]), [None, None, 0])
        self.assertEqual(_assign([[0.1, 0.1], [0.1, 0.1]]), [0, 1])
        self.assertEqual(_assign([[], []]), [None, None])
        self.assertEqual(_assign([]), [])

    def test_compare_rectangular_costs_with_exhaustive_search(self):
        rng = np.random.default_rng(27)
        for n, m in [(1, 4), (2, 3), (3, 2), (4, 3)]:
            for _ in range(10):
                costs = rng.choice([0.1, 0.2, 0.7, 1.2, inf], size=(n, m)).tolist()

                def cost(columns):
                    used = [j for j in columns if j is not None]
                    if len(used) != len(set(used)):
                        return inf
                    return sum(1.0 if j is None else costs[i][j] for i, j in enumerate(columns))

                choices = product([None, *range(m)], repeat=n)
                self.assertAlmostEqual(cost(_assign(costs)), min(map(cost, choices)))


class TrackerTests(unittest.TestCase):
    def test_crossing_changes_image_order_and_preserves_identity(self):
        tracker = Tracker()
        self.assertEqual(tracker.update(0, [person(0), person(8, (0, 1))]), [1, 2])
        self.assertEqual(tracker.update(0.1, [person(4, (0, 1)), person(4)]), [2, 1])
        self.assertEqual(tracker.update(0.2, [person(8), person(0, (0, 1))]), [1, 2])

    def test_motion_predicts_across_irregular_frame_intervals(self):
        tracker = Tracker("motion")
        for i in range(11):
            self.assertEqual(tracker.update(i / 10, [person(2 * i)]), [1])
        # Of two equally distant candidates the right one follows the predicted motion.
        self.assertEqual(tracker.update(1.3, [person(16), person(24)]), [2, 1])

    def test_appearance_rejects_an_impostor_at_the_predicted_center(self):
        methods = {}
        for name in ("appearance", "motion"):
            tracker = Tracker(name)
            self.assertEqual(tracker.update(0, [person(0)]), [1])
            self.assertEqual(tracker.update(0.1, []), [])
            methods[name] = tracker.update(1.0, [person(0, (0, 1)), person(8)])
        self.assertEqual(methods["motion"], [1, 2])
        self.assertEqual(methods["appearance"], [2, 1])

    def test_ambiguous_return_does_not_claim_either_identity(self):
        tracker = Tracker()
        self.assertEqual(tracker.update(0, [person(0), person(10)]), [1, 2])
        self.assertEqual(tracker.update(1, [person(5)]), [3])
        tracker = Tracker()
        self.assertEqual(tracker.update(0, [person(5)]), [1])
        self.assertEqual(tracker.update(1, [person(0), person(10)]), [2, 3])

    def test_gallery_keeps_only_the_eight_most_recent_descriptors(self):
        for count, expected in [(7, 1), (8, 2)]:
            tracker = Tracker()
            cue = [1, 0]
            self.assertEqual(tracker.update(0, [person(0, cue)]), [1])
            cue[:] = [0, 1]
            for i in range(count):
                self.assertEqual(tracker.update(0.1 * (i + 1), [person(0, (1, 1))]), [1])
            self.assertEqual(tracker.update(2.0, [person(0)]), [expected])

    def test_retirement_uses_elapsed_time_even_without_empty_updates(self):
        tracker = Tracker(max_gap_s=3.0)
        self.assertEqual(tracker.update(0, [person(0)]), [1])
        self.assertEqual(tracker.update(3, [person(0)]), [1])
        self.assertEqual(tracker.update(6.001, [person(0)]), [2])
        self.assertEqual(tracker.update(6.01, [person(400)]), [3])

    def test_score_and_geometry_validation_does_not_advance_time(self):
        tracker = Tracker()
        self.assertEqual(tracker.update(0, [person(1)]), [1])
        for bad in (
            dict(person(0), score=nan),
            dict(person(0), box=[0, 0, 0, 1]),
            person(0, [1, 0, 0]),
            person(0, None),
        ):
            with self.assertRaises(ValueError):
                tracker.update(0.1, [person(2), bad])
        self.assertEqual(tracker.update(0.1, [person(2)]), [1])
        for now in (0, 0.1, nan, inf, True):
            with self.assertRaises(ValueError):
                tracker.update(now, [])

    def test_motion_ignores_appearance_and_input_identity_fields(self):
        tracker = Tracker("motion")
        self.assertEqual(tracker.update(0, [dict(person(0, None), id=700, track_id=12)]), [1])
        self.assertEqual(tracker.update(0.1, [dict(person(0), id=701, track_id=13)]), [1])
        with self.assertRaises(ValueError):
            Tracker("unknown")
        with self.assertRaises(ValueError):
            Tracker(max_gap_s=0)
