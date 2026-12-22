"""Paired control experiments, held-out IDs and post-action synchronization."""

from base64 import b64decode
from importlib.util import find_spec
from io import BytesIO
import json
import unittest

import numpy as np

from robodatakit.grasp import HIGH, HOLD_STEPS, HORIZON, LIFT, START
from robodatakit.vision_rollout import evaluate_grasp, wilson
from tests.test_grasp import _renderer_available


class EvaluationChecks(unittest.TestCase):
    def test_wilson_score_intervals(self):
        np.testing.assert_allclose(wilson(0, 20), [0, 0.16112515805])
        np.testing.assert_allclose(wilson(20, 20), [0.83887484195, 1])
        np.testing.assert_allclose(wilson(5, 10), [0.23659309, 0.76340691])
        for k, n in [(0, 0), (-1, 3), (4, 3), (1, True), (True, 2)]:
            with self.assertRaises(ValueError):
                wilson(k, n)

    def test_disjoint_seed_domain_and_input_contract(self):
        for kwargs in (
            dict(seed=999_999),
            dict(seed=True),
            dict(seed=1e6),
            dict(trials=0),
            dict(trials=True),
        ):
            with self.assertRaises(ValueError):
                evaluate_grasp("expert", **kwargs)
        for invalid in ("invalid", None, lambda s, i: START):
            with self.assertRaises(ValueError):
                evaluate_grasp(invalid)


def _decode(data):
    from PIL import Image

    prefix, payload = data.split(",", 1)
    if prefix != "data:image/png;base64":
        raise ValueError("expected lossless embedded RGB")
    return np.asarray(Image.open(BytesIO(b64decode(payload))))


@unittest.skipUnless(
    find_spec("mujoco") and find_spec("PIL") and _renderer_available(), "requires RGB MuJoCo"
)
class ControlTrials(unittest.TestCase):
    def test_controls_and_pairing(self):
        for mode, expected in [("expert", True), ("open", False)]:
            results = evaluate_grasp(mode, size=32, trials=3, seed=1_000_000)
            json.dumps(results, allow_nan=False)
            self.assertEqual(set(results), {"in_domain", "shifted"})
            for group in results.values():
                self.assertEqual(group["successes"], 3 * int(expected))
                self.assertEqual(group["trials"], 3)
                self.assertEqual(group["rate"], float(expected))
                self.assertEqual(group["ci95"], wilson(3 * int(expected), 3))
                self.assertEqual(
                    [r["seed"] for r in group["records"]], [1_000_000, 1_000_001, 1_000_002]
                )
                first = group["records"][0]
                clip = group["example"]
                self.assertEqual(clip["seed"], first["seed"])
                self.assertEqual(clip["success"], first["success"])
                self.assertEqual(first["ever_bilateral"], expected)
                self.assertEqual(first["final_height"], clip["heights"][-1])
                self.assertEqual(first["max_height"], max(clip["heights"]))
                self.assertEqual(first["held"], clip["held"][-1])
                self.assertEqual(first["held"] >= HOLD_STEPS, expected)
                self.assertEqual(first["final_height"] >= LIFT, expected)
                for key in ("actions", "raw_actions", "bilateral", "heights", "held", "images"):
                    self.assertEqual(len(clip[key]), HORIZON)
                self.assertEqual(np.shape(clip["actions"]), (HORIZON, 4))
                self.assertEqual(np.shape(clip["images"]), (HORIZON, 2))

    def test_policy_reset_and_post_action_frames(self):
        class Record:
            def __init__(self):
                self.traces = []

            def reset(self):
                self.traces.append([])

            def __call__(self, q, images):
                self.traces[-1].append((q.copy(), images.copy()))
                return np.array([0.10, 0, 0.145, 0.2], np.float32)

        policy = Record()
        results = evaluate_grasp(policy, size=32, trials=2)
        self.assertEqual(len(policy.traces), 4)
        for trajectory in policy.traces:
            self.assertEqual(len(trajectory), HORIZON)
            np.testing.assert_allclose(trajectory[0][0][:4], START)
            for t, (q, rgb) in enumerate(trajectory):
                self.assertEqual(q.shape, (5,))
                self.assertAlmostEqual(q[-1], t / HORIZON)
                self.assertEqual(rgb.dtype, np.uint8)
                self.assertEqual(rgb.shape, (2, 32, 32, 3))
        for name, trajectory in zip(("in_domain", "shifted"), policy.traces[::2]):
            clip = results[name]["example"]
            self.assertFalse(clip["success"])
            self.assertEqual(clip["actions"][0][3], HIGH[3])
            self.assertGreater(clip["raw_actions"][0][3], HIGH[3])
            for t in range(HORIZON - 1):
                post = np.stack([_decode(view) for view in clip["images"][t]])
                np.testing.assert_array_equal(post, trajectory[t + 1][1])
            self.assertFalse(np.array_equal(trajectory[0][1], trajectory[1][1]))
