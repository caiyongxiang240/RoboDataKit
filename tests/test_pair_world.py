"""Check that physical paths, screens and camera nuisance factors vary independently."""

from importlib.util import find_spec
from itertools import product
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise paired scenes")

from robodatakit.batch_store import digest
from robodatakit.bench_analysis import difference
from robodatakit.identity_scene import render
from robodatakit.pair_world import FAMILIES, rig, simulate
from robodatakit.scenario import SENSOR_HZ
from robodatakit.vla_scenario import APPROACH


ORIGIN = (0.0, 0.0, 0.0)
IDLE = dict(mode="idle", seed=29)


def case(**changes):
    values = dict(
        split="development",
        session="alpha",
        family="linear",
        distance=3.37,
        seed=42,
        side=1,
        shirt="blue",
        turn=1,
        clear_frame=66,
        delay_ms=0,
    )
    values.update(changes)
    return dict(values, id=digest(values))


class _Turn:
    """Issue one search without consulting any part of the scene description."""

    def reset(self):
        self.calls = []

    def predict(self, images, states, times, instruction):
        self.calls.append((images.shape, states.shape, times[-1], instruction))
        return "wander" if len(self.calls) == 5 else "wait"


class WorldTests(unittest.TestCase):
    def test_target_leaves_at_frame_30_but_exposures_agree_until_clearing(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                trial = case(family=family)
                a, b = (rig(trial, future) for future in ("return", "departure"))
                for i in (0, 29, 30, 31, 65, 66):
                    target, other = a.crossing.actors(i / SENSOR_HZ)
                    person, distractor = b.crossing.actors(i / SENSOR_HZ)
                    self.assertEqual(other, distractor)
                    self.assertEqual(person, target if i < 30 else None)
                    x, y = a.capture(i, ORIGIN), b.capture(i, ORIGIN)
                    for field in ("color", "depth", "mask"):
                        self.assertEqual(np.array_equal(getattr(x, field), getattr(y, field)), i < 66)
                    if 30 <= i < 66:
                        self.assertFalse((x.mask == 1).any())
                        self.assertTrue((x.mask == 2).any())

    def test_changing_clear_time_alone_changes_the_visible_screen(self):
        first = rig(case(clear_frame=42), "departure")
        last = rig(case(clear_frame=96), "departure")
        for i in (41, 42, 60, 95, 96):
            self.assertEqual(first.crossing.actors(i / SENSOR_HZ), last.crossing.actors(i / SENSOR_HZ))
            x, y = (r.capture(i, ORIGIN) for r in (first, last))
            np.testing.assert_array_equal(x.depth, y.depth)
            self.assertEqual(np.array_equal(x.color, y.color), not 42 <= i < 96)

    def test_distinct_motion_profiles_with_fixed_distractor_and_common_endpoints(self):
        paths = [rig(case(family=f), "return").crossing for f in FAMILIES]
        for t in (0, 5):
            self.assertEqual(len({p.actors(t) for p in paths}), 1)
        self.assertEqual(len({p.actors(1.1)[0] for p in paths}), 4)
        self.assertEqual(len({p.actors(1.1)[1] for p in paths}), 1)
        paused = paths[FAMILIES.index("pause")]
        self.assertEqual(paused.actors(2.4)[0], paused.actors(2.8)[0])
        arc = paths[FAMILIES.index("arc")]
        self.assertAlmostEqual(arc.actors(2.6)[0][0], 3.37 + 0.24)

    def test_enrollment_follows_geometry_when_shirts_change(self):
        for side, shirt in product((-1, 1), ("blue", "orange")):
            with self.subTest(side=side, shirt=shirt):
                device = rig(case(side=side, shirt=shirt), "return")
                packet = device.capture(0, ORIGIN)
                red, _, blue = packet.color.astype(int).transpose(2, 0, 1)
                for actor, wears_blue in ((1, shirt == "blue"), (2, shirt == "orange")):
                    torso = (packet.mask == actor) & (np.abs(red - blue) >= 80)
                    self.assertTrue(torso.any())
                    self.assertTrue(((blue[torso] > red[torso]) == wears_blue).all())
                obs, _, identity, _, _ = device.observe(0, packet, packet)
                self.assertEqual(identity, 1)
                self.assertGreater(obs.bearing * side, 0)

    def test_lighting_is_addressed_by_session_and_exposure_independent_of_visit_order(self):
        a = rig(case(), "return")
        b = rig(case(turn=-1, clear_frame=80), "departure")
        changed = rig(case(seed=41), "return")
        levels, others = [], []
        for i in (5, 10, 3, 0, 1, 3, 2):
            x = a.capture(i, ORIGIN)
            reference = render(a.projection, ORIGIN, i / SENSOR_HZ)[0]
            np.testing.assert_array_equal(x.color, b.capture(i, ORIGIN).color)
            np.testing.assert_array_equal(x.color >> 5, reference >> 5)
            self.assertLessEqual(np.max(np.abs(x.color.astype(int) - reference)), 4)
            levels.append(x.color[0, 0, 0])
            others.append(changed.capture(i, ORIGIN).color[0, 0, 0])
        self.assertGreater(len(set(levels)), 1)
        self.assertEqual(levels[2], levels[5])
        self.assertNotEqual(levels, others)

    def test_delayed_pair_uses_the_same_earlier_packets(self):
        trial = case(delay_ms=100)
        a, b = (simulate(trial, future, IDLE) for future in ("return", "departure"))
        self.assertEqual(difference(a, b)["observation"], 68)
        self.assertEqual(a["frames"][68]["source"]["rgb"]["index"], 66)
        self.assertEqual(a["frames"][68]["source"]["depth"]["index"], 66)
        self.assertEqual(a["job"]["pair"], b["job"]["pair"])
        self.assertNotEqual(a["key"], b["key"])

    def test_search_direction_and_policy_actions_change_future_views(self):
        control = simulate(case(), "return", IDLE)
        for sign in (-1, 1):
            policy = _Turn()
            run = simulate(case(turn=sign), "return", {"mode": "single-turn", "seed": 29}, custom=policy)
            self.assertEqual(policy.calls[4], ((31, 48, 48, 3), (31, 4), 4.0, APPROACH))
            self.assertEqual(run["frames"][60]["pose"], ORIGIN)
            self.assertAlmostEqual(run["frames"][75]["pose"][2], sign * 0.09)
            delta = difference(control, run)
            self.assertEqual((delta["action"], delta["pose"]), (60, 61))
            self.assertGreater(delta["observation"], delta["action"])
            device = rig(case(turn=sign), "return")
            frame = run["frames"][75]
            packet = device.capture(75, frame["pose"])
            self.assertFalse(np.array_equal(packet.color, device.capture(75, ORIGIN).color))

    def test_ambiguous_or_invalid_controls_are_rejected(self):
        for updates in (
            {"seed": True},
            {"family": "invalid"},
            {"shirt": "red"},
            {"side": 0},
            {"turn": 1.0},
            {"delay_ms": 101},
            {"distance": float("nan")},
            {"clear_frame": 30},
            {"clear_frame": 151},
            {"split": "unknown"},
            {"future": "return"},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                rig(case(**updates), "departure")
        with self.assertRaises(ValueError):
            rig(case(), "unknown")
        with self.assertRaises(ValueError):
            rig(case(), "return").capture(0, (0, 0, float("inf")))
