"""Check causal sequence construction independently of video codecs."""

from dataclasses import replace
import unittest

import numpy as np

from robodatakit.conversion_model import Camera, Dataset, Episode
from robodatakit.trajectory_windows import history_overlap, iter_windows, validate_windows, window_rows

FRONT = "observation.images.front"


def episode(number, length, reads, *, frames=None):
    shape = (2, 4, 3)
    start = 10 * (number + 1)

    def decode():
        rgb = np.empty(shape, dtype=np.uint8)
        for i in range(length if frames is None else frames):
            reads.append((number, i))
            rgb[:] = [start + i, 1, 2]
            yield i / 15, rgb

    times = np.arange(length) / 15
    return Episode(
        source_episode=number,
        source_frame=np.arange(length),
        time=times,
        state_time=times,
        state=start + np.arange(length, dtype=float)[:, None],
        action=np.eye(3)[(np.arange(length) + number) % 3],
        task_index=np.zeros(length, dtype=np.int64),
        cameras={FRONT: Camera(shape, decode)},
        events={"evaluator_only": "hidden"},
    )


class WindowIndex(unittest.TestCase):
    def test_short_episodes_and_unit_windows(self):
        rows = window_rows([2, 1], history=2, horizon=3)
        self.assertEqual(
            rows,
            [
                dict(episode_index=0, frame_index=0, history=[-1, 0], horizon=[0, 1, -1]),
                dict(episode_index=0, frame_index=1, history=[0, 1], horizon=[1, -1, -1]),
                dict(episode_index=1, frame_index=0, history=[-1, 0], horizon=[0, -1, -1]),
            ],
        )
        validate_windows(rows, [2, 1], history=2, horizon=3)
        row = window_rows([3], history=1, horizon=1)[1]
        self.assertEqual(row["history"], row["horizon"])
        self.assertEqual(row["history"], [1])

    def test_broken_windows(self):
        for args in [
            {"lengths": []},
            {"lengths": [0]},
            {"lengths": [2, True]},
            {"lengths": [2], "history": 1.0},
            {"lengths": [2], "horizon": -1},
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                window_rows(**args)
        rows = window_rows([2, 1])
        for change in [
            {"episode_index": 1},
            {"frame_index": False},
            {"history": [-1, -1, -1, 1]},
            {"history": [-1, -1, -1, 0.0]},
            {"horizon": [0, 1, 2, -1, -1, -1]},
            {"success": True},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_windows([{**rows[0], **change}, *rows[1:]], [2, 1])
        for altered in (rows[1:], rows[:-1], rows + rows, rows[::-1]):
            with self.assertRaises(ValueError):
                validate_windows(altered, [2, 1])


class WindowStream(unittest.TestCase):
    def setUp(self):
        self.reads = []
        lengths = [5, 1, 2]
        self.data = Dataset(
            {"splits": {"train": "0:2", "validation": "2:3"}},
            [episode(i, n, self.reads) for i, n in enumerate(lengths)],
        )
        self.rows = window_rows(lengths, history=3, horizon=2)

    def stream(self, **kwargs):
        return iter_windows(self.data, self.rows, history=3, horizon=2, **kwargs)

    def test_one_pass_past_only_inputs_and_independent_outputs(self):
        stream = self.stream()
        first = next(stream)
        self.assertEqual(self.reads, [(0, 0)])
        self.assertEqual(
            set(first), {FRONT, "observation.state", "action", "observation_mask", "action_mask"}
        )
        self.assertEqual(first[FRONT].shape, (3, 3, 2, 4))
        self.assertEqual(first[FRONT].dtype, np.uint8)
        for key in ("observation.state", "action"):
            self.assertEqual(first[key].dtype, np.float32)
        for key in ("observation_mask", "action_mask"):
            self.assertEqual(first[key].dtype, np.bool_)
        np.testing.assert_array_equal(first["observation_mask"], [False, False, True])
        np.testing.assert_array_equal(first["action_mask"], [True, True])
        np.testing.assert_array_equal(first["observation.state"][:, 0], [0, 0, 10])
        np.testing.assert_array_equal(first[FRONT][:, :, 0, 0], [[0, 0, 0], [0, 0, 0], [10, 1, 2]])
        np.testing.assert_array_equal(first["action"], [[1, 0, 0], [0, 1, 0]])
        for array in first.values():
            array.fill(0)
        second, _, _, last, single = stream
        np.testing.assert_array_equal(second[FRONT][:, 0, 0, 0], [0, 10, 11])
        np.testing.assert_array_equal(second["observation.state"][:, 0], [0, 10, 11])
        np.testing.assert_array_equal(second["action"], [[0, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(last[FRONT][:, 0, 0, 0], [12, 13, 14])
        np.testing.assert_array_equal(last["action"], [[0, 1, 0], [0, 0, 0]])
        np.testing.assert_array_equal(last["action_mask"], [True, False])
        np.testing.assert_array_equal(single[FRONT][:, 0, 0, 0], [0, 0, 20])
        np.testing.assert_array_equal(single["observation.state"][:, 0], [0, 0, 20])
        self.assertEqual(self.reads, [(0, i) for i in range(5)] + [(1, 0)])

    def test_history_overlap_counts_inputs_even_when_targets_differ(self):
        self.assertEqual(history_overlap(self.data, history=2), 0)
        matching = episode(0, 2, self.reads)
        self.data.episodes[2] = replace(matching, action=matching.action[:, ::-1])
        self.assertEqual(history_overlap(self.data, history=2), 2)
        matching.state[0, 0] += 1
        self.assertEqual(history_overlap(self.data, history=2), 0)
        self.assertEqual(history_overlap(self.data, history=1), 1)

    def test_validation_only_and_reject_invalid_split(self):
        a, b = self.stream(split="validation")
        np.testing.assert_array_equal(a["observation.state"][:, 0], [0, 0, 30])
        np.testing.assert_array_equal(b[FRONT][:, 0, 0, 0], [0, 30, 31])
        self.assertEqual(self.reads, [(2, 0), (2, 1)])
        with self.assertRaises(ValueError):
            next(self.stream(split="test"))
        for span in ("0:3", "1:3", "2:2", "-1:3"):
            self.data.meta["splits"]["validation"] = span
            with self.assertRaises(ValueError):
                next(self.stream())

    def test_reject_late_forgery_before_first_decode(self):
        self.rows[-1]["history"][-1] += 1
        with self.assertRaisesRegex(ValueError, "history"):
            next(self.stream())
        self.assertEqual(self.reads, [])

    def test_mismatched_clip_lengths(self):
        for count in (0, 4, 6):
            self.data.episodes[0] = episode(0, 5, self.reads, frames=count)
            with self.assertRaisesRegex(ValueError, "length"):
                list(self.stream())
