"""Offline tests of prediction alignment and paired trial counts."""

import math
import unittest

import numpy as np

from examples.temporal_ensemble import TemporalEnsemble, paired, summarize


class Counter:
    """Overwrites a shared buffer each call, like an optimized inference adapter."""

    def __init__(self, horizon=3):
        self.cfg = dict(horizon=horizon)
        self.chunk = np.empty((horizon, 2), np.float32)
        self.reset()

    def reset(self):
        self.step = 0

    def predict_chunk(self, state, images):
        values = 10 * self.step + np.arange(len(self.chunk))
        self.chunk[:, 0] = values
        self.chunk[:, 1] = -values
        self.step += 1
        return self.chunk


class Ensemble(unittest.TestCase):
    def test_current_diagonal_weights_expiry_and_reset(self):
        controller = Counter()
        average = TemporalEnsemble(controller, decay=math.log(2))
        average.reset()
        for i, x in enumerate(
            [
                0,
                (10 + 0.5 * 1) / 1.5,
                (20 + 0.5 * 11 + 0.25 * 2) / 1.75,
                (30 + 0.5 * 21 + 0.25 * 12) / 1.75,
            ]
        ):
            np.testing.assert_allclose(average(None, None), [x, -x], rtol=1e-6)
            self.assertEqual(controller.step, i + 1)
        average.reset()
        self.assertEqual(len(average.pending), 0)
        np.testing.assert_array_equal(average(None, None), [0, 0])

    def test_single_step_no_decay_and_invalid_proposals(self):
        single = TemporalEnsemble(Counter(1))
        for t in range(4):
            np.testing.assert_array_equal(single(None, None), [10 * t, -10 * t])
        flat = TemporalEnsemble(Counter(), decay=0)
        flat(None, None)
        np.testing.assert_array_equal(flat(None, None), [5.5, -5.5])
        for bad in (-1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                TemporalEnsemble(Counter(), bad)
        flat.controller.predict_chunk = lambda *args: np.full((3, 2), np.nan)
        with self.assertRaises(ValueError):
            flat(None, None)

    def test_matched_trials_counts_and_excluded_images(self):
        def suite(sequence):
            records = [
                dict(seed=i, success=bool(v), ever_bilateral=True, lost=not v)
                for i, v in enumerate(sequence)
            ]
            return dict(
                successes=sum(sequence),
                trials=len(sequence),
                rate=sum(sequence) / len(sequence),
                ci95=[0.1, 0.9],
                records=records,
                example={"images": ["large"]},
            )

        a = suite([1, 0, 0, 1, 0])
        b = suite([1, 1, 1, 0, 0])
        self.assertEqual(paired(a, b), dict(wins=2, ties=2, losses=1, rate_difference=0.2))
        summary = summarize(a)
        self.assertNotIn("example", summary)
        self.assertEqual(summary["ever_bilateral"], 5)
        self.assertEqual(summary["lost"], 3)
        b["records"].reverse()
        with self.assertRaises(ValueError):
            paired(a, b)
