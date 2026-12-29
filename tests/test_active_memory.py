"""Check the information boundary, missing-track estimates and development-only fit."""

import json
from math import atan2, hypot, pi
import unittest

import numpy as np

from robodatakit.active_memory import Memory, fit


def _episode(sign=1, future="return", delay=0.0, gap=2.0, *, moving=False):
    captures = np.arange(61) / 10
    poses = np.zeros((len(captures), 3))
    if moving:
        poses[:, 0] = 0.15 * captures
        poses[:, 1] = 0.20 * captures
        poses[:, 2] = 0.25 * captures
    states = np.zeros((len(captures), 4))
    for i, (t, (x, y, yaw)) in enumerate(zip(captures, poses)):
        if t <= 1.5 or (t >= 1.5 + gap and future == "return"):
            dx, dy = 4 - x, sign * (-0.75 + t * 0.4) - y
            states[i] = 1, 1, hypot(dx, dy), atan2(dy, dx) - yaw
    return dict(
        split="development",
        session="lab",
        future=future,
        states=states,
        times=captures + delay,
        odometry=poses,
        captures=captures,
    )


def _feed(memory, episode, start, stop):
    return memory.update(
        *(episode[key][start:stop] for key in ("states", "times", "odometry", "captures"))
    )


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = [_episode(), _episode(future="departure")]
        cls.model = fit(cls.train)

    def test_fit_is_reproducible_and_cannot_use_held_out_sessions(self):
        self.assertEqual(json.loads(json.dumps(self.model, allow_nan=False)), fit(self.train))
        self.assertEqual(self.model["samples"], 28)
        self.assertEqual(self.model["gaps"], 2)
        for split in ("validation", "test"):
            with self.assertRaisesRegex(ValueError, "development"):
                fit(self.train + [dict(_episode(), split=split)])
        with self.assertRaisesRegex(ValueError, "both development futures"):
            fit([_episode()])

    def test_missing_likelihood_counts_recoveries_and_censored_tracks_separately(self):
        self.assertEqual(self.model["survival"], [1.0, 0.75, 0.1875])
        censored = fit([_episode(gap=8), self.train[1]])
        self.assertEqual(censored["survival"][2], 0.75**2)
        delayed = _episode(delay=0.15)
        memory = Memory(self.model)
        just_before = _feed(memory, delayed, 0, 25)
        self.assertAlmostEqual(just_before["age_s"], 1.05)
        self.assertEqual(just_before["return_probability"], 0.5)
        one_second = _feed(memory, delayed, 0, 26)
        self.assertAlmostEqual(one_second["return_probability"], 0.75 / 1.75)
        reacquired = _feed(memory, delayed, 10, 36)
        self.assertEqual(reacquired["return_probability"], 1.0)
        self.assertAlmostEqual(reacquired["age_s"], 0.15)
        self.assertEqual(reacquired["velocity_m_s"], 0)

    def test_estimate_accounts_for_robot_motion_and_sensor_time(self):
        data = _episode(moving=True, delay=0.1)
        result = _feed(Memory(self.model), data, 0, 26)
        self.assertAlmostEqual(result["velocity_m_s"], 0.4)
        x, y, yaw = data["odometry"][25]
        self.assertAlmostEqual(result["bearing_rad"], atan2(-0.75 + 2.6 * 0.4 - y, 4 - x) - yaw)
        self.assertAlmostEqual(result["age_s"], 1.1)

    def test_both_predictors_reverse_the_stale_bearing_and_reset_without_future_information(self):
        for recurrent in (False, True):
            memory = Memory(self.model, recurrent=recurrent)
            for sign in (1, -1):
                predictions = []
                for future in ("return", "departure"):
                    data = _episode(sign, future)
                    memory.reset()
                    first = _feed(memory, data, 0, 16)
                    later = _feed(memory, data, 0, 26)
                    self.assertLess(sign * first["bearing_rad"], 0)
                    self.assertGreater(sign * later["bearing_rad"], 0)
                    self.assertGreater(sign * later["velocity_m_s"], 0.3)
                    self.assertGreater(later["sigma_rad"], first["sigma_rad"])
                    predictions.append(later)
                self.assertEqual(*predictions)

    def test_overlapping_windows_and_duplicate_exposures_are_idempotent(self):
        data = _episode(future="departure")
        for recurrent in (False, True):
            memory = Memory(self.model, recurrent=recurrent)
            _feed(memory, data, 0, 11)
            _feed(memory, data, 2, 22)
            last = _feed(memory, data, 15, 46)
            self.assertEqual(last, _feed(memory, data, 15, 46))
            self.assertEqual(last, _feed(Memory(self.model, recurrent=recurrent), data, 0, 46))
            later = _feed(memory, data, 30, 61)
            self.assertEqual(last["bearing_rad"], later["bearing_rad"])
            self.assertGreater(later["sigma_rad"], last["sigma_rad"])
        data["captures"][16] = data["captures"][15]
        data["states"][16] = [1, 1, 5, 0]
        result = _feed(Memory(self.model), data, 0, 17)
        self.assertAlmostEqual(result["velocity_m_s"], 0.4)
        self.assertAlmostEqual(result["age_s"], 0.1)

    def test_mask_retains_the_clock_but_removes_sighting_geometry(self):
        for recurrent in (False, True):
            results = [
                _feed(Memory(self.model, masked=True, recurrent=recurrent), _episode(sign), 0, 26)
                for sign in (-1, 1)
            ]
            self.assertEqual(*results)
            row = results[0]
            self.assertEqual((row["velocity_m_s"], row["bearing_rad"]), (0.0, 0.0))
            self.assertAlmostEqual(row["sigma_rad"], pi)
            self.assertEqual(row["age_s"], 1)
            self.assertAlmostEqual(row["return_probability"], 0.75 / 1.75)

    def test_reject_future_or_reordered_packets_and_ignore_unavailable_ranges(self):
        memory = Memory(self.model)
        sample = _episode()
        sample["states"][0, 1] = 0
        self.assertIsNone(_feed(memory, sample, 0, 1))
        sample["captures"][1] = np.nan
        self.assertIsNone(_feed(memory, sample, 0, 2))
        sample["captures"][3] = 2
        with self.assertRaisesRegex(ValueError, "causal"):
            _feed(memory, sample, 0, 4)
        _feed(memory, _episode(), 0, 20)
        with self.assertRaisesRegex(ValueError, "advance"):
            _feed(memory, _episode(), 0, 19)
