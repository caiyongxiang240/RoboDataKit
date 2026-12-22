"""Physics, uninterrupted grasp and synchronized-camera tests for the optional simulator."""

from importlib.util import find_spec
import os
import sys
import unittest

import numpy as np

from robodatakit.grasp import (
    ACTION_NAMES,
    CAMERAS,
    FPS,
    HIGH,
    HOLD_STEPS,
    HORIZON,
    LIFT,
    LOW,
    START,
    STATE_NAMES,
    SUBSTEPS,
    GraspEnv,
)


def _renderer_available():
    backend = os.environ.get("MUJOCO_GL", "").lower()
    if backend in ("disable", "disabled", "off", "false", "0"):
        return False
    if sys.platform.startswith("linux"):
        return backend in ("osmesa", "egl") or bool(os.environ.get("DISPLAY"))
    return True


@unittest.skipUnless(find_spec("mujoco"), "requires MuJoCo")
class GraspTests(unittest.TestCase):
    def setUp(self):
        self.env = GraspEnv(size=64)
        self.addCleanup(self.env.close)

    def test_reset_proprioception_timebase_and_actuator_limits(self):
        env = self.env
        for op in (env.observe, env.expert, lambda: env.step(START)):
            with self.assertRaises(RuntimeError):
                op()
        for seed in (True, -1, 0.5):
            with self.assertRaises(ValueError):
                env.reset(seed)
        with self.assertRaises(ValueError):
            env.reset(1, shifted="false")
        q = env.reset(1)
        self.assertEqual(q.dtype, np.float32)
        self.assertEqual(len(q), len(STATE_NAMES))
        np.testing.assert_allclose(q, START)
        self.assertEqual(env.model.neq, 0)  # No weld, including during grasp.
        self.assertEqual(env.model.nv, 5 + 6)
        self.assertAlmostEqual(env.model.opt.timestep * SUBSTEPS, 1 / FPS)
        for invalid in ([1, 2, 3], [0, np.inf, 2, 0], [0, 1, 2, np.nan], [START]):
            with self.assertRaises(ValueError):
                env.step(invalid)
        t0 = env.data.time
        env.step([9, -9, 9, -9])
        self.assertAlmostEqual(env.data.time - t0, 1 / FPS)
        np.testing.assert_allclose(env.data.ctrl, [HIGH[0], LOW[1], HIGH[2], LOW[3] / 2, LOW[3] / 2])

    def test_seeded_demonstrations_both_domains(self):
        env = self.env
        q = env.reset(11)
        for shifted in (False, True):
            for seed in range(4):
                np.testing.assert_array_equal(q, env.reset(seed, shifted=shifted))
                xy = env.data.qpos[5:7].copy()
                radius = np.abs(xy).max()
                self.assertTrue(0.08 <= radius <= 0.10 if shifted else radius <= 0.07)
                for i in range(HORIZON):
                    command = env.expert()
                    self.assertEqual(command.shape, (len(ACTION_NAMES),))
                    self.assertEqual(command.dtype, np.float32)
                    state, info = env.step(command)
                    self.assertEqual(info["success"], i == HORIZON - 1)
                    if i >= HORIZON - HOLD_STEPS:
                        self.assertEqual(info["contacts"], (True, True))
                        self.assertTrue(info["bilateral"])
                        self.assertGreaterEqual(info["height"], LIFT)
                        self.assertFalse(info["lost"])
                self.assertGreaterEqual(info["held"], HOLD_STEPS)
                self.assertGreater(state[-1], command[-1])  # Cube prevents closing fully.
                for op in (env.expert, lambda: env.step(START)):
                    with self.assertRaises(RuntimeError):
                        op()
                env.reset(seed, shifted=shifted)
                np.testing.assert_array_equal(xy, env.data.qpos[5:7])

    def test_open_gripper_and_grip_without_lift_fail(self):
        env = self.env
        for lift in (True, False):
            env.reset(5)
            for t in range(HORIZON):
                a = env.expert()
                if lift:
                    a[3] = START[3]
                elif t >= 13:
                    a[2] = 0.024
                _, info = env.step(a)
            self.assertEqual(info["bilateral"], not lift)
            self.assertLess(info["height"], LIFT)
            self.assertEqual(info["held"], 0)
            self.assertFalse(info["success"])

    def test_release_then_regrasp_fails_even_with_final_hold(self):
        env = self.env
        env.reset(0)
        actions = []
        for _ in range(HORIZON):
            actions.append(env.expert())
            env.step(actions[-1])
        # Reopen once after closure, then regrasp and perform the same lift.
        env.reset(0)
        for a in (actions[:13] + [actions[10], actions[12]] + actions[13:])[:HORIZON]:
            _, info = env.step(a)
        self.assertTrue(info["lost"])
        self.assertTrue(info["bilateral"])
        self.assertGreaterEqual(info["height"], LIFT)
        self.assertGreaterEqual(info["held"], HOLD_STEPS)
        self.assertFalse(info["success"])

    def test_last_instant_lift_fails_without_hold(self):
        env = self.env
        env.reset(0)
        for t in range(HORIZON):
            a = env.expert()
            if 13 <= t < HORIZON - 2:
                a[2] = 0.024
            _, info = env.step(a)
        self.assertLess(info["held"], HOLD_STEPS)
        self.assertFalse(info["success"])

    @unittest.skipUnless(_renderer_available(), "requires an OpenGL backend for the two RGB views")
    def test_views_share_time_and_render_cannot_change_state(self):
        env = self.env
        env.reset(0)
        pose = env.data.qpos.copy()
        clock = env.data.time
        rgb = env.observe()
        self.assertEqual(rgb.shape, (len(CAMERAS), 64, 64, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertFalse(np.array_equal(rgb[0], rgb[1]))
        for camera in rgb:
            red = (camera[:, :, 0] > 140) & (camera[:, :, 1] < 60) & (camera[:, :, 2] < 60)
            self.assertGreater(red.sum(), 2)
        np.testing.assert_array_equal(rgb, env.observe())
        np.testing.assert_array_equal(pose, env.data.qpos)
        self.assertEqual(env.data.time, clock)
        env.step(env.expert())
        self.assertFalse(np.array_equal(rgb, env.observe()))
        env.reset(0)
        np.testing.assert_array_equal(rgb, env.observe())
        env.close()
        env.close()
