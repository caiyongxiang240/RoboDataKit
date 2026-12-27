"""Check sequence boundaries independently of TFDS and rosbag2."""

import base64
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.conversion_events import compare_events, read_events, select_events, write_events
from robodatakit.conversion_model import Camera, Episode, validate_events


class Events(unittest.TestCase):
    def setUp(self):
        self.events = {
            "end": "terminal",
            "reward": [0.1, 0.2, 1.0],
            "discount": [1, 1, 0],
            "final": {
                "time": 3.0,
                "state_time": 2.99,
                "state": [0.25],
                "cameras": {"up": {"time": 2.97, "rgb": base64.b64encode(b"RGB").decode("ascii")}},
            },
            "messages": {
                key: [[i * 10**9, i * 10**9 + 123] for i in range(3)]
                for key in ("action", "state", "up")
            },
        }
        ids = np.arange(3)
        self.ep = Episode(
            7,
            ids,
            ids.astype(float),
            np.zeros((3, 1)),
            np.ones((3, 1)),
            np.zeros(3, dtype=np.int64),
            ids.astype(float),
            {"up": Camera((1, 1, 3), lambda: iter(()))},
            self.events,
        )

    def test_cut_preserves_only_the_original_ending(self):
        validate_events(self.ep, "test")
        head = select_events(self.events, 0, 2, 3)
        tail = select_events(self.events, 2, 3, 3)
        self.assertEqual(head["end"], "truncated")
        self.assertNotIn("final", head)
        self.assertEqual(head["reward"], [0.1, 0.2])
        self.assertEqual(head["discount"], [1, 1])
        self.assertEqual(tail["end"], "terminal")
        self.assertEqual(tail["reward"], [1.0])
        self.assertEqual(tail["final"], self.events["final"])
        self.assertEqual(tail["messages"]["up"], [[2_000_000_000, 2_000_000_123]])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "robodatakit").mkdir()
            info = {"total_episodes": 2}
            write_events(root, info, [head, tail])
            self.assertEqual(read_events(root, info, True), [head, tail])

    def test_event_corruption_is_detected_independently_of_training_rows(self):
        for field in ("reward", "discount", "end", "final", "messages"):
            e = deepcopy(self.events)
            if field == "final":
                e["final"]["cameras"]["up"]["rgb"] = base64.b64encode(b"rgb").decode("ascii")
            elif field == "messages":
                e[field]["action"][-1][1] += 1
            elif field == "end":
                e[field] = "truncated"
            else:
                e[field][-1] = 0.5
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare_events(self.events, e, "episode 0")

    def test_malformed_fields(self):
        final = self.events["final"]
        for update in [
            {"end": "success"},
            {"reward": [0, 0]},
            {"discount": [1, 1, float("nan")]},
            {"final": dict(final, time=1.5)},
            {"final": dict(final, cameras={"up": {"time": 2.9, "rgb": "YQ=="}})},
            {"messages": dict(self.events["messages"], state=[[0, 0]])},
            {"messages": dict(self.events["messages"], action=[[0, 0], [0, 1], [1, 2]])},
        ]:
            with self.subTest(field=list(update)), self.assertRaises(ValueError):
                validate_events(replace(self.ep, events=dict(self.events, **update)), "episode 0")
