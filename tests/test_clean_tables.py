"""Check split boundaries, mixed-task crops and pooled population moments."""

import unittest

import numpy as np
import pyarrow as pa

from robodatakit.clean_tables import make_piece, numeric_stats, pool, remap_splits


def crop(times, vocab):
    data = pa.table(
        {
            "index": range(100, 105),
            "episode_index": [9] * 5,
            "frame_index": range(5),
            "timestamp": pa.array(times, type=pa.float32()),
            "task_index": [6, 8, 3, 8, 6],
            "observation.state": [[i, i + 1] for i in range(5)],
            "action": [[-i] for i in range(5)],
        }
    )
    return make_piece(
        data,
        {"episode_index": 9, "dataset_from_index": 100},
        1,
        4,
        2,
        17,
        10,
        {3: "open", 6: "skip", 8: "lift"},
        vocab,
        {"observation.state": {"shape": [2]}, "action": {"shape": [1]}},
    )


class CleanTables(unittest.TestCase):
    def test_children_stay_in_parent_split_and_drops_shift_boundary(self):
        segments = [{"source_episode": ep} for ep in [0, 2, 2, 4, 4]]
        info = {"total_episodes": 5, "splits": {"train": "0:3", "test": "3:5"}}
        self.assertEqual(remap_splits(info, segments), {"train": "0:3", "test": "3:5"})
        self.assertEqual(remap_splits(info, segments[1:]), {"train": "0:2", "test": "2:4"})
        self.assertEqual(remap_splits(info, segments[3:]), {"test": "0:2"})
        for stop in [2, 5]:  # leaves parent 2 uncovered or assigns parent 4 twice
            info["splits"]["train"] = f"0:{stop}"
            with self.assertRaises(ValueError):
                remap_splits(info, segments)

    def test_pooled_variance_matches_concatenated_frames(self):
        # Distinct means, unequal weights and a constant first channel per episode.
        data = pa.table({"x": [[1.0, 0.0], [1.0, 6.0], [7.0, 3.0], [7.0, 6.0], [7.0, 9.0]]})
        pooled = pool([numeric_stats(t)["x"] for t in (data.slice(0, 2), data.slice(2))])
        for key, value in numeric_stats(data)["x"].items():
            np.testing.assert_allclose(pooled[key], value)
        self.assertGreater(pooled["std"][0], 0)

    def test_mixed_tasks_reuse_vocabulary_and_rebase_clocks(self):
        vocab = {"open": 0}
        piece = crop([0, 0.1, 0.2, 0.3, 0.4], vocab)
        self.assertEqual(vocab, {"open": 0, "lift": 1})
        self.assertEqual(piece["source_tasks"], [8, 3, 8])
        self.assertEqual(piece["tasks"], ["lift", "open"])
        self.assertEqual(piece["segment"]["source_index"], 101)
        np.testing.assert_allclose(piece["times"], [0.1, 0.2, 0.3])
        rows = piece["table"].to_pydict()
        np.testing.assert_allclose(rows.pop("timestamp"), [0, 0.1, 0.2])
        self.assertEqual(
            rows,
            {
                "index": [17, 18, 19],
                "episode_index": [2] * 3,
                "frame_index": [0, 1, 2],
                "task_index": [1, 0, 1],
                "observation.state": [[1, 2], [2, 3], [3, 4]],
                "action": [[-1], [-2], [-3]],
            },
        )

    def test_irregular_clock_is_not_silently_regularized(self):
        for middle in [0.09, 0.1, 0.205, float("nan"), float("inf")]:
            with self.subTest(middle=middle), self.assertRaisesRegex(ValueError, "clock"):
                crop([0, 0.1, middle, 0.3, 0.4], {})
