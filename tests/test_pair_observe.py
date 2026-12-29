"""Check observable divergence, delayed transport and single-pixel cue rejection."""

from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to compare paired observations")

from robodatakit.batch_store import digest
from robodatakit.bench_analysis import window_id
from robodatakit.bench_engine import execute
from robodatakit.bench_plan import load_plan
from robodatakit.pair_observe import compare
from robodatakit.pair_world import simulate
from tests.test_bench_engine import Probe, episode


def change_pixel(run, i):
    """Give one trajectory a valid image containing an otherwise invisible one-level cue."""
    frame = run["frames"][i]
    image = bytearray(b64decode(run["views"][frame["view_sha256"]]))
    image[100] ^= 1
    frame["view_sha256"] = sha256(image).hexdigest()
    run["views"][frame["view_sha256"]] = b64encode(image).decode("ascii")


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = dict(
            id="0" * 64,
            split="development",
            session="alpha",
            family="linear",
            distance=3.37,
            seed=42,
            side=1,
            shirt="blue",
            turn=1,
            clear_frame=60,
            delay_ms=20,
        )
        plan = load_plan(Path(__file__).resolve().parents[1] / "examples/benchmark.json")
        model = plan["policies"]["baseline"]["models"][1]
        cls.a, cls.b = (simulate(case, future, model) for future in ("return", "departure"))

    def test_a_late_exposure_misses_the_call_at_the_clearing_boundary(self):
        comparison = compare(self.a, self.b, 60)
        self.assertEqual(comparison, compare(self.a, json.loads(json.dumps(self.b)), 60))
        expected = dict(
            private_frame=30,
            eligible_capture_frame=60,
            eligible_frame=61,
            prefix_frames=61,
            prefix_calls=5,
            public_frame=61,
            image_frame=61,
            state_frame=61,
            decision_frame=75,
            decision_lag_frames=14,
            control_frame=61,
            proposal_frame=75,
            action_frame=75,
            pose_frame=76,
            state_delta="tracked,measured,range_m,bearing_rad",
            censored=False,
            left_window=window_id(self.a, 75),
            right_window=window_id(self.b, 75),
        )
        for key, value in expected.items():
            self.assertEqual(comparison[key], value, key)
        self.assertGreater(comparison["changed_pixels"], 0)
        self.assertTrue(comparison["length_mismatch"])
        self.assertEqual(comparison["common_frames"], len(self.a["frames"]))
        for run in (self.a, self.b):
            prefix = [[f["view_sha256"], f["state"], f["t"]] for f in run["frames"][:61]]
            self.assertEqual(digest(prefix), comparison["prefix_digest"])

    def test_single_pixel_leak_at_clear_before_delivery_is_detected(self):
        leaked = deepcopy(self.b)
        change_pixel(leaked, 60)
        with self.assertRaisesRegex(ValueError, "image difference at frame 60 .*frame 61"):
            compare(self.a, leaked, 60)
        with self.assertRaisesRegex(ValueError, "hidden target"):
            compare(self.a, self.b, 59)
        with self.assertRaisesRegex(ValueError, "hidden target"):
            compare(self.b, self.a, 60)

    def test_distinct_sensor_and_policy_clocks_do_not_imply_a_reaction(self):
        base = execute(episode(3, inference_ms=1100), policy=Probe())
        changed = deepcopy(base)
        change_pixel(changed, 12)
        row = compare(base, changed, 12)
        self.assertEqual((row["changed_pixels"], row["public_frame"]), (1, 12))
        self.assertIsNone(row["state_frame"])
        self.assertEqual(row["decision_frame"], 30)
        self.assertIsNone(row["proposal_frame"])
        self.assertIsNone(row["action_frame"])
        self.assertIsNone(row["pose_frame"])
        self.assertNotEqual(row["left_window"], row["right_window"])

    def test_a_cue_outside_every_actual_input_never_reaches_the_policy(self):
        base = execute(episode(5, inference_ms=3100), policy=Probe())
        changed = deepcopy(base)
        change_pixel(changed, 10)
        row = compare(base, changed, 10)
        self.assertFalse(row["censored"])
        self.assertEqual((row["prefix_frames"], row["prefix_calls"]), (10, 2))
        self.assertIsNone(row["decision_frame"])
        self.assertIsNone(row["decision_lag_frames"])
        self.assertIsNone(row["left_window"])

    def test_without_fresh_packets_the_shared_history_can_remain_censored(self):
        base = execute(episode(2, rgb_hz=5, depth_hz=5), policy=Probe())
        result = compare(base, base, 28)
        self.assertTrue(result["censored"])
        self.assertEqual(result["prefix_frames"], 30)
        self.assertIsNone(result["eligible_frame"])
        self.assertIsNone(result["public_frame"])
        self.assertEqual(result["changed_pixels"], 0)
        delayed = compare(base, base, 1)
        self.assertEqual((delayed["eligible_capture_frame"], delayed["eligible_frame"]), (3, 3))
        truncated = deepcopy(base)
        truncated["frames"].pop()
        with self.assertRaisesRegex(ValueError, "unequal termination"):
            compare(base, truncated, 1)

    def test_depth_arriving_first_cannot_explain_an_early_color_difference(self):
        base = execute(episode(2, rgb_delay_ms=100, max_skew_ms=200), policy=Probe())
        changed = deepcopy(base)
        changed["frames"][10]["state"][2] = changed["frames"][10]["range_m"] = 2.75
        row = compare(base, changed, 10)
        self.assertEqual((row["public_frame"], row["state_delta"]), (10, "range_m"))
        self.assertIsNone(row["image_frame"])
        with self.assertRaisesRegex(ValueError, "state difference at frame 10"):
            compare(base, changed, 11)
        change_pixel(changed, 11)
        with self.assertRaisesRegex(ValueError, "image difference at frame 11 .*frame 12"):
            compare(base, changed, 10)

    def test_identical_inputs_cannot_cause_an_earlier_proposal_control_or_pose_change(self):
        base = execute(episode(), policy=Probe())
        other = execute(episode(), policy=Probe("wander"))
        with self.assertRaisesRegex(ValueError, "proposal difference at frame 0"):
            compare(base, other, 0)
        changed = deepcopy(base)
        changed["frames"][8]["control"]["moving"] = False
        with self.assertRaisesRegex(ValueError, "control difference at frame 8"):
            compare(base, changed, 4)
        changed = deepcopy(base)
        change_pixel(changed, 10)
        changed["frames"][10]["control"]["moving"] = False
        changed["frames"][10]["pose"] = (0, 0, 1)
        with self.assertRaisesRegex(ValueError, "pose difference at frame 10"):
            compare(base, changed, 4)

    def test_recorded_media_clocks_and_call_times_are_checked(self):
        base = execute(episode(2))
        for value in (-1, 1.0, False):
            with self.assertRaisesRegex(ValueError, "clearing frame"):
                compare(base, base, value)
        with self.assertRaisesRegex(ValueError, "clocks"):
            compare(base, execute(episode(2, rgb_delay_ms=20)), 10)
        other = deepcopy(base)
        other["frames"][2]["t"] += 0.01
        with self.assertRaisesRegex(ValueError, "inconsistent t"):
            compare(base, other, 1)
        other = deepcopy(base)
        other["frames"][2]["source"]["rgb"]["capture"] = 0
        with self.assertRaisesRegex(ValueError, "sensor lineage"):
            compare(base, other, 1)
        other = deepcopy(base)
        other["views"][other["frames"][5]["view_sha256"]] = b64encode(bytes(48 * 48 * 3)).decode()
        with self.assertRaisesRegex(ValueError, "view digest"):
            compare(base, other, 1)
