"""Check source identity, transitive recording links and whole-group holdouts."""

from copy import deepcopy
import json
import unittest

import numpy as np

from robodatakit.batch_store import digest
from robodatakit.scenario import Scenario
from robodatakit.scenario_async import run_latency
from robodatakit.scenario_timing import Timing
from robodatakit.trajectory_split import split_sources, validate_splits


def run(distance, *, delay=0, motion=None, controller="fixed", **scene):
    return run_latency(
        Scenario(distance=distance, duration=0.2, **scene),
        Timing(command_ms=delay),
        controller=controller,
        motion=motion,
    )


class TrajectorySplitTests(unittest.TestCase):
    def test_route_session_and_motion_connect_transitively(self):
        motion = np.zeros((10, 5))
        traces = [
            run(2.8),
            run(2.8, delay=100, controller="pursuit", outages=[(0.05, 0.1, "both")]),
            run(3.2, motion=motion),
            run(3.6, motion=motion.copy()),
            run(4.0),
        ]
        sessions = [None, "room", "room", None, None]
        records = split_sources(traces, sessions)
        self.assertEqual([r["split"] for r in records], ["train"] * 4 + ["validation"])
        self.assertEqual(len({r["group_id"] for r in records[:4]}), 1)
        self.assertNotEqual(records[0]["group_id"], records[4]["group_id"])
        self.assertEqual([r["source_id"] for r in records], list(map(digest, traces)))
        validate_splits(traces, records)
        with self.assertRaisesRegex(ValueError, "independent"):
            split_sources(traces[:-1], sessions[:-1])

    def test_route_ignores_stops_and_subdivision_but_preserves_direction_changes(self):
        points = [(0.05, 3, 0), (0.1, 3, 1), (0.2, 3, 2)]
        traces = [
            run(3.0, move_after=0, move_for=0.2),
            run(3, waypoints=points, height=1.6),
            run(3, waypoints=[*points, (0.3, 3, 1)]),
        ]
        a, b, c = split_sources(traces, [None] * 3)
        self.assertEqual(a["group_id"], b["group_id"])
        self.assertNotEqual(a["group_id"], c["group_id"])

    def test_unseen_route_changes_and_different_labels_cannot_separate_identical_inputs(self):
        # Both runs end before the planned turn at 5 s or the first command delivery.
        a = run(3.0, delay=400, lateral=2.0)
        b = run_latency(
            Scenario(distance=3.0, duration=0.2, lateral=-2.0),
            Timing(command_ms=500),
            policy=lambda obs, history: "wait",
        )
        self.assertEqual(a["packets"], b["packets"])
        self.assertNotEqual(a["decisions"][0]["action"], b["decisions"][0]["action"])
        with self.assertRaisesRegex(ValueError, "independent"):
            split_sources([a, b], [None, None])
        traces = [a, b, run(3.2), run(3.6)]
        plan = split_sources(traces, [None, "room", "room", None])
        self.assertEqual(len({r["group_id"] for r in plan[:3]}), 1)
        self.assertNotEqual(plan[0]["split"], plan[3]["split"])
        validate_splits(traces, plan)

    def test_distinct_partial_views_can_share_the_same_numeric_state(self):
        # The target is visible at the image edge, outside the detector's usable region.
        scene = dict(delay=400, heading=0.62, sway=0, outages=[(0, 0.3, "depth")])
        a, b = (run(distance, **scene) for distance in (2.8, 3.2))
        self.assertFalse(a["decisions"][0]["detected"])
        self.assertFalse(b["decisions"][0]["detected"])
        self.assertNotEqual(a["packets"]["rgb"][0]["pixels"], b["packets"]["rgb"][0]["pixels"])
        left, right = split_sources([a, b], [None, None])
        self.assertNotEqual(left["split"], right["split"])

    def test_identical_images_do_not_hide_different_depth_measurements(self):
        a = run(3.0, delay=400, lateral=2.0)
        b = run_latency(
            Scenario(distance=3.0, duration=0.2, lateral=-2.0),
            Timing(command_ms=400, depth_bias_m=0.05),
        )
        self.assertEqual(a["packets"]["rgb"], b["packets"]["rgb"])
        self.assertNotEqual(a["packets"]["depth"][0]["depth"], b["packets"]["depth"][0]["depth"])
        left, right = split_sources([a, b], [None, None])
        self.assertNotEqual(left["split"], right["split"])

    def test_json_round_trip_and_relabeling_cannot_hide_duplicates(self):
        traces = [run(2.8), run(3.2)]
        copy = json.loads(json.dumps(traces[0], sort_keys=True))
        for extra in ({}, {"filename": "new.json", "notes": "second review"}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "duplicate"):
                split_sources([*traces, dict(copy, **extra)], ["one", None, "two"])

    def test_fraction_targets_the_nearest_attainable_episode_count(self):
        traces = [run(d, delay=i) for d, n in [(2.8, 4), (3.2, 3), (3.6, 2)] for i in range(n)]
        sessions = [None] * len(traces)
        plan = split_sources(traces, sessions, validation_fraction=0.55)
        self.assertEqual([r["split"] for r in plan], ["train"] * 4 + ["validation"] * 5)
        reversed_plan = split_sources(
            json.loads(json.dumps(traces[::-1], sort_keys=True)), sessions, validation_fraction=0.55
        )
        self.assertEqual(reversed_plan, plan[::-1])

    def test_seed_breaks_ties_independently_of_source_metadata(self):
        traces = [run(d) for d in (2.8, 3.0, 3.2, 3.6)]
        sessions = [None] * 4
        choices = set()
        for seed in range(8):
            plan = split_sources(traces, sessions, seed=seed)
            i = next(i for i, r in enumerate(plan) if r["split"] == "validation")
            choices.add(i)
            annotated = [dict(t, note="reviewed") for t in traces]
            self.assertEqual(split_sources(annotated, sessions, seed=seed)[i]["split"], "validation")
        self.assertGreater(len(choices), 1)

    def test_validator_rejects_reassigned_and_missing_sources(self):
        traces = [run(2.8), run(2.8, delay=20), run(3.2)]
        plan = split_sources(traces, [None] * 3)
        for key in ("split", "group_id", "source_id"):
            changed = deepcopy(plan)
            changed[0][key] = plan[2][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                validate_splits(traces, changed)
        with self.assertRaises(ValueError):
            validate_splits(traces, plan[:-1])
        with self.assertRaises(ValueError):
            validate_splits(traces, [{}] * 3)

    def test_invalid_plans_cannot_silently_produce_a_partition(self):
        traces = [run(2.8), run(3.2)]
        for sessions in ([], [None], "ab", [None, False], ["", None], ["lab ", "lab"]):
            with self.subTest(sessions=sessions), self.assertRaises(ValueError):
                split_sources(traces, sessions)
        for fraction in (0, 1, -0.1, float("nan"), True, "0.3"):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                split_sources(traces, [None, None], validation_fraction=fraction)
        for seed in (True, -1, 1.5, "1"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                split_sources(traces, [None, None], seed=seed)
