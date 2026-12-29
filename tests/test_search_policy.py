"""Check the public timer, paired evidence and search eligibility criteria."""

from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the search evaluator")

from robodatakit.bench_engine import _execute
from robodatakit.bench_plan import load_plan
from robodatakit.pair_plan import public, read
from robodatakit.pair_world import job_for, rig, simulate
from robodatakit.scenario import SENSOR_HZ
from robodatakit.search_policy import CONTROLS, Timer, make_policy, measure, rank, score, validate_timer

ROOT = Path(__file__).resolve().parents[1]
TIMER = dict(wait_calls=1, scan_calls=2, pause_calls=1)
FUTURES = ("return", "departure")


class _Search:
    def reset(self):
        self.activity = "wander"

    def predict(self, images, states, times, instruction):
        return self.activity


class TimerTests(unittest.TestCase):
    def test_only_bounded_integers_and_exact_keys(self):
        for w, s, p in product(range(5), range(1, 4), range(1, 4)):
            config = dict(wait_calls=w, scan_calls=s, pause_calls=p)
            copy = validate_timer(config)
            self.assertEqual(copy, config)
            self.assertIsNot(copy, config)
        invalid = [None, "Unknown", {}, dict(TIMER, deadline_ms=1000)]
        for key, low, high in (("wait_calls", 0, 4), ("scan_calls", 1, 3), ("pause_calls", 1, 3)):
            invalid.extend(dict(TIMER, **{key: value}) for value in (True, 1.0, "2", low - 1, high + 1))
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_timer(value)

    def test_only_actual_calls_advance_the_cycle_and_sightings_rearm_it(self):
        base = _Search()
        timer = Timer(base, TIMER)
        timer.reset()

        def call(time, tracked=False):
            return timer.predict(None, np.array([[tracked]]), [time], "")

        self.assertEqual(call(0), "wander")
        base.activity = "approach"
        self.assertEqual(call(1, True), "approach")
        self.assertEqual(call(2), "approach")
        base.activity = "wander"
        self.assertEqual(call(3), "wait")
        base.activity = "approach"
        self.assertEqual([call(i) for i in (6, 8, 9, 10)], ["wander", "wander", "wait", "wander"])
        self.assertEqual(call(11, True), "approach")
        base.activity = "wander"
        self.assertEqual(call(12), "wait")
        timer.reset()
        self.assertEqual(call(0), "wander")

    def test_job_binds_checkpoint_and_recovery_parameters(self):
        models = load_plan(ROOT / "examples/benchmark.json", all_seeds=True)["policies"]
        history, corrected, once = [make_policy(name, models, 29)[0] for name in CONTROLS]
        self.assertNotEqual(history, corrected)
        self.assertEqual(once["base"], history)
        timer = dict(TIMER)
        spec, wrapper = make_policy(timer, models, 29)
        timer["wait_calls"] = 4
        self.assertEqual(spec["base"], history)
        self.assertEqual(spec["timer"], TIMER)
        self.assertIsNot(spec["timer"], wrapper.timer)
        self.assertEqual(spec["source"], once["source"])
        with self.assertRaises(ValueError):
            make_policy(TIMER, models, -1)


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = public(read(ROOT / "examples/paired.json"))["cases"][0]
        cls.case = case
        cls.spec = dict(mode="idle", seed=29)
        cls.runs = [simulate(case, k, cls.spec) for k in FUTURES]
        cls.idle = measure(case, 29, *cls.runs)

    def test_stationary_control_has_no_physical_search(self):
        stats = score([self.idle], [self.idle])
        self.assertEqual((stats["timely"], stats["transitions"], stats["latency_s"]), (0, 0, 13.0))
        self.assertEqual(json.loads(json.dumps(stats, allow_nan=False)), stats)
        with self.assertRaises(ValueError):
            measure(self.case, 42, *self.runs)
        with self.assertRaises(ValueError):
            measure(self.case, 29, *reversed(self.runs))

    def test_one_extra_call_moves_the_measured_sweep_past_the_deadline(self):
        models = load_plan(ROOT / "examples/benchmark.json", all_seeds=True)["policies"]

        def run(candidate):
            spec, custom = make_policy(candidate, models, 29)
            runs = [simulate(self.case, future, spec, custom=custom) for future in FUTURES]
            return measure(self.case, 29, *runs)

        history, early, late = map(run, ("History", TIMER, dict(TIMER, wait_calls=2)))
        self.assertEqual(late["swept_frame"] - early["swept_frame"], SENSOR_HZ)
        self.assertTrue(score([early], [history])["eligible"])
        self.assertEqual(score([late], [history])["reasons"], ["lost timely search"])

    def test_an_expired_request_cannot_earn_a_sweep(self):
        runs = []
        for future in FUTURES:
            custom = _Search()
            job = job_for(self.case, future, self.spec, custom=custom)
            job["timing"].update(inference_ms=1100, command_ms=20, deadline_ms=1000)
            runs.append(_execute(job, rig(self.case, future), custom))
        row = measure(self.case, 29, *runs)
        self.assertGreater(row["departure_expired"], 0)
        self.assertIsNone(row["swept_frame"])
        self.assertFalse(row["timely"])
        self.assertIn("additional deadline miss", score([row], [self.idle])["reasons"])

    def test_equal_group_weights_and_matched_seeds(self):
        other = dict(self.idle, case="other", session="other", family="arc")
        reference = [self.idle, dict(self.idle, seed=31), other]
        rows = [dict(other, return_outcome="verified", clean=True), *reference[:2]]
        stats = score(rows, reference)
        self.assertEqual((stats["groups"], stats["pairs"], stats["clean"]), (2, 3, 1))
        self.assertEqual((stats["rate"], stats["delta"]), (0.5, 0.5))
        for wrong in ([], rows[:2], rows + rows, [dict(other, session="new"), *rows[1:]]):
            with self.assertRaises(ValueError):
                score(wrong, reference)

    def test_gains_in_other_cases_cannot_cancel_a_violation(self):
        first = dict(self.idle, timely=True, exposure_frames=SENSOR_HZ)
        second = dict(self.idle, case="other", family="arc")
        ref = [first, second]
        changes = [
            dict(timely=False),
            dict(return_outcome="wrong_person"),
            dict(departure_outcome="false_stop"),
            dict(return_expired=1),
        ]
        for change in changes:
            with self.subTest(change=change):
                trial = [dict(first, **change), dict(second, clean=True, return_outcome="verified")]
                result = score(trial, ref)
                self.assertFalse(result["eligible"])
                self.assertGreater(rank(result), rank(score(ref, ref)))
        trial = [self.idle, dict(second, exposure_frames=SENSOR_HZ)]
        self.assertFalse(score(trial, [dict(first, timely=False), second])["eligible"])

    def test_rank_is_stable_and_breaks_ties_in_protocol_order(self):
        ref = score([self.idle], [self.idle])
        self.assertIs(min([ref, dict(ref)], key=rank), ref)
        better = dict(ref, rate=0.5, wrong_seconds=1)
        faster = dict(ref, latency_s=1, transitions=99)
        self.assertLess(rank(better), rank(faster))
        self.assertLess(rank(faster), rank(ref))
        self.assertLess(rank(ref), rank(dict(faster, wrong_seconds=1)))
        self.assertLess(rank(ref), rank(dict(ref, transitions=1)))
