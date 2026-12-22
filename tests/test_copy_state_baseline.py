"""Hold-position baseline must copy raw current positions, never the next observation."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if find_spec("torch") is not None:
    import numpy as np

    from examples import copy_state_baseline as baseline
    from robodatakit.reach import ACTION_NAMES, STATE_NAMES


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class HoldPosition(unittest.TestCase):
    def setUp(self):
        feature = dict(names=["a.pos", "b.pos"], shape=[2])
        self.data = SimpleNamespace(
            schema=dict(state=feature.copy(), action=feature.copy()),
            scale=[2, 8],
            train=[dict(q=np.array([[0, 0], [2, 4]]), u=np.array([[10, 20], [18, 24]]))],
            validation=[
                dict(q=np.array([[0, 2], [2, 6]]), u=np.array([[1, 4], [3, 8]])),
                dict(q=np.array([[5, 9]]), u=np.array([[6, 11]])),
            ],
        )

    def test_raw_units_current_step_and_masked_offsets(self):
        output = StringIO()
        with patch.object(baseline, "load_data", return_value=self.data), redirect_stdout(output):
            baseline.main(["export", "--horizon", "3"])
        result = json.loads(output.getvalue())
        self.assertEqual(result["mae_by_axis"], [1, 2])
        self.assertEqual(result["mae"], 1.5)
        self.assertEqual(result["nmae"], 0.375)
        self.assertEqual(result["valid_by_offset"], [3, 1, 0])
        self.assertEqual(result["nmae_by_offset"], [0.375, 1.125, None])
        self.assertEqual(result["chunk_nmae"], 0.5625)

    def test_rejects_reordered_missing_and_non_position_axes(self):
        for feature in [
            dict(names=["b.pos", "a.pos"], shape=[2]),
            dict(shape=[2]),
            dict(names=["a.pos", "b.pos"], shape=[3]),
        ]:
            self.data.schema["action"] = feature
            with self.assertRaisesRegex(ValueError, "hold-position"):
                baseline.evaluate(self.data)
        self.data.schema = dict(
            state=dict(names=list(STATE_NAMES), shape=[len(STATE_NAMES)]),
            action=dict(names=list(ACTION_NAMES), shape=[len(ACTION_NAMES)]),
        )
        with self.assertRaisesRegex(ValueError, "hold-position"):
            baseline.evaluate(self.data)
