"""Verify the orientation convention without downloading the recording."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples import jeplo_motion
from robodatakit.scenario_sensor import motion_csv


class RecordedOrientationTests(unittest.TestCase):
    def test_level_body_and_quarter_turns(self):
        quaternions = np.array([[1, 0, 0, 0], [1, 0, 0, -1], [1, 0, -1, 0]], dtype=float)
        gravity = jeplo_motion.body_gravity(quaternions)
        np.testing.assert_allclose(gravity, [[0, 0, -1], [0, -1, 0], [1, 0, 0]], atol=1e-12)
        with self.assertRaises(ValueError):
            jeplo_motion.body_gravity(np.zeros((1, 4)))

    def test_pin_interval_and_fixed_neck(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "raw.txt"
            target = Path(tmp) / "motion.csv"
            t = np.r_[0, np.arange(5500, 8001) / 100]
            np.savetxt(source, np.column_stack([t, np.tile([0, 0, 0, 1, 0, 0, 0], (len(t), 1))]))
            with self.assertRaisesRegex(ValueError, "pinned"):
                jeplo_motion.convert(source, target)
            self.assertFalse(target.exists())
            with patch.object(jeplo_motion, "SHA256", hashlib.sha256(source.read_bytes()).hexdigest()):
                self.assertEqual(jeplo_motion.convert(source, target), 2500)
            np.testing.assert_array_equal(motion_csv(target), np.zeros((1250, 5)))
