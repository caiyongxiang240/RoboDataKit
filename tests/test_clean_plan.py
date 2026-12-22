"""Frame-accurate interval planning against a simple per-frame reference."""

from copy import deepcopy
import json
from random import Random
import unittest

from robodatakit.clean_plan import plan_episode


def event(key, start, end=None, status="confirmed"):
    return dict(
        id=key,
        rule="manual",
        frame=start,
        end_frame=start if end is None else end,
        review={"status": status},
    )


class CleanPlan(unittest.TestCase):
    def test_inclusive_ranges_overlap_touch_and_padding(self):
        events = [
            event("right", 18, 19),
            event("middle", 6, 8),
            event("point", 3),
            event("left", 0),
            event("nested", 7),
        ]
        before = deepcopy(events)
        plan = plan_episode(20, events, pad=1)
        self.assertEqual(events, before)
        self.assertEqual(plan, json.loads(json.dumps(plan, allow_nan=False)))
        self.assertEqual(plan, plan_episode(20, events[::-1], pad=1))
        self.assertEqual(plan["removed"], [[0, 10], [17, 20]])
        self.assertEqual(plan["removed_frames"], 13)
        self.assertEqual(plan["kept"], [[10, 17]])
        self.assertEqual(plan["kept_frames"], 7)
        self.assertIsNone(plan["drop_reason"])

    def test_unresolved_default_blocks_even_when_episode_would_be_dropped(self):
        events = [
            event("one", 2),
            event("two", 2, status="dismissed"),
            event("three", 7, status="uncertain"),
            event("four", 8, status="pending"),
        ]
        for mode in ["trim", "drop"]:
            with self.assertRaisesRegex(ValueError, "unresolved"):
                plan_episode(10, events, mode=mode)
        plan = plan_episode(10, events, unresolved="keep")
        self.assertEqual(plan["counts"], dict(confirmed=1, dismissed=1, uncertain=1, pending=1))
        self.assertEqual(plan["confirmed_ids"], ["one"])
        self.assertEqual(plan["kept"], [[0, 2], [3, 10]])

    def test_drop_mode_and_unique_padded_coverage_threshold(self):
        clean = [event("fine", 2, status="dismissed")]
        self.assertEqual(plan_episode(10, clean, mode="drop")["kept"], [[0, 10]])
        events = [event("a", 4), event("b", 4)]
        dropped = plan_episode(10, events, mode="drop")
        self.assertEqual(dropped["drop_reason"], "confirmed")
        self.assertEqual(dropped["kept"], [])
        self.assertEqual(dropped["removed"], [[4, 5]])
        for threshold, reason in [(0.3, "drop_fraction"), (0.31, None)]:
            plan = plan_episode(10, events, pad=1, drop_fraction=threshold)
            self.assertEqual(plan["removed_frames"], 3)
            self.assertEqual(plan["drop_reason"], reason)
            self.assertEqual(plan["kept_frames"], 0 if reason else 7)

    def test_every_cut_is_a_new_boundary_and_short_tails_are_logged(self):
        events = [event("a", 2), event("b", 5, 6), event("c", 8)]
        plan = plan_episode(10, events, min_frames=2)
        self.assertEqual(plan["kept"], [[0, 2], [3, 5]])
        self.assertEqual(plan["too_short"], [[7, 8], [9, 10]])
        plan = plan_episode(10, events, min_frames=3)
        self.assertEqual(plan["kept"], [])
        self.assertEqual(plan["drop_reason"], "too_short")
        plan = plan_episode(10, [event("all", 1)], pad=100)
        self.assertEqual(plan["drop_reason"], "fully_removed")
        self.assertEqual(plan["too_short"], [])
        self.assertEqual(plan_episode(1, [], min_frames=1)["kept"], [[0, 1]])

    def test_invalid_inputs(self):
        for kwargs in (
            dict(mode="x"),
            dict(unresolved="ignore"),
            dict(min_frames=0),
            dict(min_frames=True),
            dict(pad=-1),
            dict(pad=0.5),
            dict(pad=False),
            dict(drop_fraction=0),
            dict(drop_fraction=1.01),
            dict(drop_fraction=float("nan")),
            dict(drop_fraction=True),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_episode(5, [], **kwargs)
        for length in (0, -1, 1.0, True):
            with self.assertRaises(ValueError):
                plan_episode(length, [])
        for events in [
            [event("a", 1), event("a", 2)],
            [event("a", 0, 5)],
            [event("a", 1, 0)],
            [event("a", False)],
            [event("a", -1)],
            [event("a", 1, status="typo")],
            [event("", 1)],
            [{}],
        ]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                plan_episode(5, events, unresolved="keep")

    def test_random_plans_match_independent_frame_masks(self):
        rng = Random(65)
        for _ in range(500):
            n = rng.randint(1, 100)
            pad, minimum = rng.randint(0, 4), rng.randint(1, 10)
            mask = [False] * n
            events = []
            for i in range(rng.randrange(12)):
                start = rng.randrange(n)
                end = rng.randint(start, min(start + 10, n - 1))
                events.append(event(str(i), start, end))
                for j in range(n):
                    if start - pad <= j <= end + pad:
                        mask[j] = True
            plan = plan_episode(n, events, pad=pad, min_frames=minimum)
            spans = dict(removed=[], kept=[], too_short=[])
            left = 0
            for right in range(1, n + 1):
                if right == n or mask[right] != mask[left]:
                    target = "too_short" if right - left < minimum else "kept"
                    spans["removed" if mask[left] else target].append([left, right])
                    left = right
            for name, expected in spans.items():
                self.assertEqual(plan[name], expected)
