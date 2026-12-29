"""Test timing, observation isolation and physical scoring on live benchmark trajectories."""

from hashlib import sha256
from importlib.util import find_spec
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the benchmark engine")

from robodatakit.bench_engine import execute, score, simulate, unpack
from robodatakit.bench_plan import CONTRACT, revision
from robodatakit.bench_score import evaluate
from robodatakit.vla_scenario import APPROACH


def episode(duration=4, **timing):
    scene = dict(case="approach_center", distance=2.5, duration=duration)
    return dict(
        id="straight",
        session="route",
        arm="baseline",
        split="development",
        world=dict(kind="single", scene=scene),
        controller="fixed",
        timing=timing,
        policy=dict(mode="rule", seed=28),
        contract=CONTRACT,
        simulator=revision(),
    )


class Probe:
    """Record only the arrays visible to a policy, then deliberately overwrite its local copy."""

    def __init__(self, activity="wait"):
        self.activity = activity
        self.calls = []

    def reset(self):
        self.calls.clear()

    def predict(self, images, states, times, instruction):
        self.calls.append((images.copy(), states.copy(), times.copy(), instruction))
        images.fill(0)
        states.fill(-1)
        times.fill(-1)
        return self.activity


class EpisodeTests(unittest.TestCase):
    def test_policy_sees_only_the_observation_prefix_and_cannot_edit_past_inputs(self):
        policy = Probe()
        frames = execute(episode(), policy=policy)["frames"]
        self.assertEqual(len(policy.calls), 4)
        for i, (images, states, times, prompt) in enumerate(policy.calls):
            end = i * 15 + 1
            window = frames[max(0, end - 31) : end]
            self.assertEqual(prompt, APPROACH)
            self.assertEqual(images.shape, (len(window), 48, 48, 3))
            self.assertEqual(images.dtype, np.uint8)
            self.assertEqual(states.shape, (len(window), 4))
            np.testing.assert_array_equal(times, [f["t"] for f in window])
            np.testing.assert_array_equal(states, [f["state"] for f in window])
            self.assertEqual(
                [sha256(image.tobytes()).hexdigest() for image in images],
                [f["view_sha256"] for f in window],
            )
        execute(episode(1), policy=policy)
        self.assertEqual(len(policy.calls), 1)
        with self.assertRaises(ValueError):
            execute(episode(), policy=Probe("stop"))

    def test_late_packets_cannot_replace_newer_measurements_or_count_twice(self):
        job = episode(1, rgb_delay_ms=20, depth_hz=5, arrival_overrides=[["rgb", 1, 200]])
        frames = execute(job)["frames"]
        self.assertIsNone(frames[0]["source"]["rgb"])
        for channel, expected in (("rgb", [0, *range(2, 14)]), ("depth", list(range(5)))):
            used = []
            for f in frames:
                packet = f["source"][channel]
                if packet is not None:
                    self.assertLessEqual(packet["capture"], packet["available"])
                    self.assertLessEqual(packet["available"], f["tick"])
                    used.append(packet["index"])
            self.assertEqual(used, expected)

    def test_slow_cameras_require_six_exposures_and_preserve_the_track_between_them(self):
        job = episode(3, rgb_hz=5, depth_hz=5)
        job["world"]["scene"].update(distance=1.08, sway=0)
        run = execute(job)
        self.assertEqual(evaluate(run)["outcome"], "verified")
        frames = run["frames"]
        self.assertEqual(len(frames), 16)
        self.assertEqual([f["held_from"] for f in frames[:4]], [None, 0, 0, None])
        self.assertEqual(sum(f["source"]["rgb"] is not None for f in frames), 6)
        job["world"] = dict(kind="crossing", schedule="parallel")
        score = evaluate(execute(job))
        self.assertEqual(score["losses"], 0)
        self.assertEqual(score["outcome"], "verified")

    def test_controller_tick_rounding_can_expire_a_completed_command(self):
        # 80 ms of inference plus 40 ms in transit misses the first 15 Hz tick.
        job = episode(1, inference_ms=80, command_ms=40, deadline_ms=134)
        frames = execute(job)["frames"]
        self.assertEqual(frames[0]["proposal"], "approach")
        self.assertEqual(frames[0]["complete"], 240)
        self.assertEqual(frames[0]["due"], frames[2]["tick"])
        self.assertEqual([f["action"] for f in frames[:3]], ["wait", "wait", "approach"])
        self.assertEqual(frames[2]["issued_frame"], 0)
        job["timing"]["deadline_ms"] = 133
        expired = execute(job)["frames"]
        self.assertEqual(expired[0]["status"], "expired")
        self.assertTrue(all(f["issued_frame"] is None and f["action"] == "wait" for f in expired))

    def test_busy_calls_are_skipped_and_partial_work_remains_pending(self):
        job = episode(3, inference_ms=1100, command_ms=20)
        frames = execute(job)["frames"]
        self.assertEqual([f["status"] for f in frames[::15]], ["applied", "busy", "pending"])
        self.assertIsNone(frames[15]["proposal"])
        self.assertEqual(frames[-1]["issued_frame"], 0)
        self.assertEqual(score(simulate(job))["busy"], 1)

    def test_all_six_stop_readings_require_the_intended_person_at_the_true_distance(self):
        job = episode(10)
        raw = simulate(job)
        self.assertEqual(raw, simulate(job))
        self.assertEqual(score(raw)["outcome"], "verified")
        for field, altered in (("actor", 2), ("track", 999), ("gap_m", 2.5), ("range_m", None)):
            run = unpack(raw)
            run["frames"][-6][field] = altered
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate(run)

    def test_only_real_decisions_outside_the_test_split_accept_interventions(self):
        job = episode(2)
        trial = execute(job, override=(0, "wait"))
        self.assertEqual(trial["frames"][0]["action"], "wait")
        self.assertNotEqual(trial["frames"][15]["pose"], execute(job)["frames"][15]["pose"])
        with self.assertRaises(ValueError):
            execute(job, override=(1, "wait"))
        with self.assertRaises(ValueError):
            execute(dict(job, split="test"), override=(0, "wait"))

    def test_reject_invalid_sensor_clocks(self):
        for timing in (dict(depth_hz=10), dict(inference_ms=-1), dict(command_ms=True)):
            with self.subTest(timing=timing), self.assertRaises(ValueError):
                execute(episode(**timing))
        with self.assertRaises(ValueError):
            execute(dict(episode(depth_delay_ms=30), world=dict(kind="crossing", schedule="brief")))

    def test_reject_malformed_interventions_before_inference(self):
        for override in ((), (0,), (0, "wait", 1), (False, "wait"), (0.0, "wait"), (-1, "wait")):
            policy = Probe()
            with self.subTest(override=override), self.assertRaises(ValueError):
                execute(episode(1), policy=policy, override=override)
            self.assertFalse(policy.calls)

    def test_enrollment_requires_a_valid_packet_at_the_next_observation_tick(self):
        world = dict(kind="crossing", schedule="brief")
        job = dict(episode(rgb_delay_ms=100, depth_delay_ms=100, max_age_ms=133), world=world)
        # The packet arrives at 100 ms and the first eligible observation occurs at 133.33 ms.
        with self.assertRaises(ValueError):
            execute(job)
        job["timing"]["max_age_ms"] = 134
        frames = execute(job)["frames"]
        self.assertIsNone(frames[1]["source"]["rgb"])
        self.assertEqual(frames[2]["source"]["rgb"]["index"], 0)
        self.assertTrue(frames[2]["correct"])
