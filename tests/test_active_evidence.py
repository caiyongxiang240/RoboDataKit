"""Check live recording, policy reconstruction and the development timing boundary."""

from dataclasses import replace
import gzip
from importlib.util import find_spec
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to record paired policy evidence")

from robodatakit import active_evidence as evidence, active_memory, active_plan
from robodatakit.active_policy import ARMS
from robodatakit.batch_store import _encode
from robodatakit.bench_engine import unpack
from robodatakit.memory_replay import WINDOW

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        plan = active_plan.load(EXAMPLES / "active.json")
        development, validation = active_plan.panels(plan)
        case, seed = next((c, s) for c, s in development if c["delay_ms"] == 60 and s == 29)
        cls.validation = validation[0][0]
        cls.task = evidence.Trial(
            folder=Path(root.name),
            index=3,
            case=case,
            seed=seed,
            arm="History",
            controller="fixed",
            delay="zero",
            inference_ms=0,
            models=plan["benchmark"]["policies"],
        )
        cls.row = evidence.evaluate(cls.task, "record")

    def test_verify_and_exact_replay_reproduce_the_recorded_pair(self):
        self.assertEqual((self.row["index"], self.row["case"]), (3, self.task.case["id"]))
        self.assertEqual(evidence.evaluate(self.task, "verify"), self.row)
        self.assertEqual(evidence.evaluate(self.task, "replay"), self.row)

    def test_policy_windows_end_at_each_call_and_preserve_camera_delay(self):
        run = unpack(self.task.path("departure").read_bytes())
        calls = list(evidence.windows(run))
        frames = run["frames"]
        self.assertEqual([d for d, _ in calls], [f["decision"] for f in frames if f["decision"]])
        self.assertTrue(np.isnan(calls[0][1][-1][0]))
        images, states, times, poses, captures = calls[3][1]
        self.assertEqual((images.shape, images.dtype), ((WINDOW, 48, 48, 3), np.uint8))
        self.assertEqual((times[0], times[-1], captures[-1]), (1, 3, 44 / 15))
        np.testing.assert_array_equal(states, [f["state"] for f in frames[15:46]])
        np.testing.assert_array_equal(poses, [f["pose"] for f in frames[14:45]])

    def test_altered_decision_explanation_fails_verification_and_replay(self):
        with TemporaryDirectory() as folder:
            task = replace(self.task, folder=Path(folder))
            run = unpack(self.task.path("return").read_bytes())
            run["frames"][0]["decision"]["reason"] = "Changed after recording"
            task.path("return").write_bytes(gzip.compress(_encode(run), mtime=0))
            with self.assertRaisesRegex(ValueError, "decision differs"):
                evidence.evaluate(task, "verify")
            with self.assertRaisesRegex(ValueError, "exact replay"):
                evidence.evaluate(task, "replay")

    def test_profiles_use_the_same_public_windows_for_all_policies(self):
        rows = list(evidence.examples([self.task]))
        self.assertEqual([r["future"] for r in rows], ["return", "departure"])
        for row in rows:
            self.assertEqual(
                set(row), {"split", "future", "session", "states", "times", "odometry", "captures"}
            )
            self.assertEqual(row["split"], "development")
        model = active_memory.fit(rows)
        calls = sum(
            f["decision"] is not None for r in evidence.training_runs([self.task]) for f in r["frames"]
        )
        timer = dict(wait_calls=0, scan_calls=1, pause_calls=2)
        with patch.object(evidence, "perf_counter_ns", side_effect=count(step=1_000_001)):
            samples = evidence.profile([self.task], model, dict(legacy=timer, revised=timer))
        self.assertEqual(samples, {name: [1_000_001] * calls for name in ARMS})

    def test_fitting_and_profiling_reject_validation_and_other_policies_before_reading(self):
        for task in (replace(self.task, case=self.validation), replace(self.task, arm="Hold")):
            with self.subTest(arm=task.arm):
                with self.assertRaisesRegex(ValueError, "development History"):
                    list(evidence.examples([task]))
                with self.assertRaisesRegex(ValueError, "development History"):
                    evidence.profile([task], None, None)

    def test_fitting_and_profiling_bind_the_checkpoint_controller_and_inference_delay(self):
        for change in (dict(seed=30), dict(controller="pursuit"), dict(inference_ms=80, delay="stress")):
            task = replace(self.task, **change)
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "unexpected benchmark trace"):
                    list(evidence.examples([task]))
                with self.assertRaisesRegex(ValueError, "unexpected benchmark trace"):
                    evidence.profile([task], None, None)

    def test_remapped_future_cannot_enter_training(self):
        with TemporaryDirectory() as folder:
            task = replace(self.task, folder=Path(folder))
            task.path("return").write_bytes(self.task.path("departure").read_bytes())
            with self.assertRaisesRegex(ValueError, "unexpected benchmark trace"):
                next(evidence.training_runs([task]))


class DelayTests(unittest.TestCase):
    def test_use_the_nearest_rank_95th_percentile_and_round_up_to_milliseconds(self):
        # The twentieth sample is an outlier. The nineteenth crosses a millisecond boundary.
        samples = {name: [0] * 20 for name in ARMS}
        samples["Active"] = [40_000_000, 2_000_001] + [1] * 18
        samples["History"] = [2_000_000] * 20
        expected = {name: 1 for name in ARMS}
        expected.update(Active=3, History=2)
        self.assertEqual(evidence.delays(samples, 20), expected)

    def test_every_arm_requires_one_nonnegative_integer_timing_per_call(self):
        samples = {name: [1] for name in ARMS}
        for invalid in ([], [True], [1.0], [-1], [1, 2], None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evidence.delays(dict(samples, Active=invalid), 1)
        with self.assertRaises(ValueError):
            evidence.delays({name: [] for name in ARMS}, 0)
        with self.assertRaises(ValueError):
            evidence.delays({"History": [1]}, 1)
