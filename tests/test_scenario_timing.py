"""Check the clock, transport ordering and information available at each decision."""

from dataclasses import FrozenInstanceError, asdict
from itertools import islice
import json
from math import lcm
import unittest

from robodatakit.scenario_timing import Inbox, Timing


class TimingTests(unittest.TestCase):
    def test_default_clock_starts_with_two_immediate_observations(self):
        timing = Timing()
        self.assertEqual(timing.hz, 3000)
        self.assertEqual(timing.ticks(1), 3)
        initial = [(0, name, 0) for name in ("rgb", "depth", "rgb_ready", "depth_ready", "decision")]
        self.assertEqual(list(timing.events(0)), initial)
        # A long horizon can be consumed incrementally.
        events = timing.events(10**9)
        self.assertEqual(list(islice(events, 5)), initial)
        self.assertEqual(next(events), (200, "rgb", 1))

    def test_coprime_rates_and_delays_have_no_accumulated_drift(self):
        timing = Timing(rgb_hz=29, depth_hz=13, decision_hz=17, rgb_delay_ms=11, depth_delay_ms=7)
        hz = lcm(1000, 50, 15, 29, 13, 17)
        self.assertEqual(timing.hz, hz)
        events = list(timing.events(30))
        times = [tick for tick, _, _ in events]
        self.assertEqual(times, sorted(times))
        for name, rate, delay in (("rgb", 29, 11), ("depth", 13, 7), ("decision", 17, 0)):
            ticks = [(tick, i) for tick, kind, i in events if kind == name]
            self.assertEqual(ticks, [(i * hz // rate, i) for i in range(30 * rate + 1)])
            if delay:
                ready = [(tick, i) for tick, kind, i in events if kind == name + "_ready"]
                self.assertEqual(ready, [(tick + delay * hz // 1000, i) for tick, i in ticks[:-1]])

    def test_multiple_arrivals_share_a_tick_before_the_decision(self):
        timing = Timing(
            rgb_hz=10,
            depth_hz=10,
            decision_hz=10,
            rgb_delay_ms=200,
            arrival_overrides=[["rgb", 1, 100], ["rgb", 2, 0]],
        )
        self.assertEqual(timing.delay("rgb", 1), timing.ticks(100))
        self.assertEqual(timing.delay("rgb", 2), 0)
        self.assertEqual(timing.delay("rgb", 3), timing.ticks(200))
        events = list(timing.events(0.2))
        self.assertEqual(
            events[-7:],
            [
                (600, "rgb", 2),
                (600, "depth", 2),
                (600, "rgb_ready", 0),
                (600, "rgb_ready", 1),
                (600, "rgb_ready", 2),
                (600, "depth_ready", 2),
                (600, "decision", 2),
            ],
        )
        self.assertEqual(list(timing.events(0.19999)), events[:-7])

    def test_json_round_trip_does_not_retain_mutable_lists(self):
        overrides = [["rgb", 5, 12], ["depth", 1, 0]]
        timing = Timing(
            arrival_overrides=overrides, mount_pitch_rad=-0.1, gait_phase_ticks=-5, depth_bias_m=-0.03
        )
        overrides[0][2] = 99
        self.assertEqual(timing.delay("rgb", 5), timing.ticks(12))
        self.assertEqual(Timing(**json.loads(json.dumps(asdict(timing)))), timing)
        with self.assertRaises(FrozenInstanceError):
            timing.rgb_hz = 99

    def test_invalid_rates_offsets_budgets_and_packets(self):
        for name in ("rgb_hz", "depth_hz", "decision_hz"):
            for value in (0, -1, True, 15.0, 241):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    Timing(**{name: value})
        for name in asdict(Timing()):
            if name.endswith("_ms"):
                for value in (-1, False, 0.5):
                    with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                        Timing(**{name: value})
        for overrides in (
            None,
            "rgb",
            [["rgb", 1]],
            [["left", 0, 10]],
            [["depth", 0, 10], ["depth", 0, 20]],
            [["depth", -1, 10]],
            [["rgb", True, 10]],
            [["rgb", 1, -1]],
            [["depth", 1, 1.5]],
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                Timing(arrival_overrides=overrides)
        for options in (
            dict(mount_pitch_rad=float("nan")),
            dict(depth_bias_m=float("inf")),
            dict(gait_phase_ticks=0.1),
        ):
            with self.assertRaises(ValueError):
                Timing(**options)
        for value in (-1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                list(Timing().events(value))


class InboxTests(unittest.TestCase):
    def test_delayed_old_packet_cannot_replace_newer_capture(self):
        timing = Timing(
            rgb_hz=10,
            depth_hz=10,
            decision_hz=20,
            arrival_overrides=[["rgb", 0, 250]],
        )
        inbox = Inbox(timing)
        captures, decisions, rejected = {}, {}, []
        for tick, kind, index in timing.events(0.25):
            if kind == "decision":
                decisions[index] = inbox.select(tick)
            elif kind.endswith("_ready"):
                channel = kind.removesuffix("_ready")
                if not inbox.deliver(channel, index, captures[channel, index], tick):
                    rejected.append((channel, index))
            else:
                captures[kind, index] = tick
        self.assertEqual(rejected, [("rgb", 0)])
        self.assertEqual(decisions[0], {"rgb": None, "depth": 0})
        self.assertEqual(decisions[2], {"rgb": 1, "depth": 1})
        self.assertEqual(decisions[5], {"rgb": 2, "depth": 2})

    def test_age_and_skew_use_capture_times_with_inclusive_bounds(self):
        timing = Timing(max_age_ms=100, max_skew_ms=20)
        inbox = Inbox(timing)
        self.assertEqual(inbox.select(0), {"rgb": None, "depth": None})
        self.assertTrue(inbox.deliver("rgb", 0, 0, 200))
        self.assertTrue(inbox.deliver("depth", 0, 60, 200))
        self.assertEqual(inbox.select(300), {"rgb": 0, "depth": 0})
        self.assertEqual(inbox.select(301), {"rgb": None, "depth": 0})
        self.assertTrue(inbox.deliver("rgb", 1, 121, 301))
        self.assertEqual(inbox.select(301), {"rgb": 1, "depth": None})
        self.assertTrue(inbox.deliver("depth", 1, 182, 301))
        self.assertEqual(inbox.select(301), {"rgb": None, "depth": 1})
        self.assertEqual(inbox.select(483), {"rgb": None, "depth": None})

    def test_duplicate_packets_and_invalid_time_order(self):
        inbox = Inbox(Timing())
        self.assertTrue(inbox.deliver("rgb", 1, 2, 3))
        self.assertFalse(inbox.deliver("rgb", 1, 2, 4))
        with self.assertRaises(ValueError):
            inbox.select(3)
        self.assertEqual(inbox.select(10)["rgb"], 1)
        for args in (
            ("rgb", 2, 5, 9),
            ("depth", 2, 12, 11),
            ("depth", 2, -1, 11),
            ("depth", False, 11, 11),
            ("depth", 2, 1, 11.5),
            ("camera", 2, 11, 11),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                inbox.deliver(*args)
        for tick in (9, 10.0, None):
            with self.assertRaises(ValueError):
                inbox.select(tick)
        self.assertTrue(inbox.deliver("depth", 0, 10, 10))
