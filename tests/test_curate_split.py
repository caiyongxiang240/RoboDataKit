"""Group and independently recheck demonstration boundaries before subset export."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robodatakit.clean_tables import MAP
from robodatakit.curate_split import group_and_split, audit_split, lineage_origins


def episode(i):
    return dict(
        episode=i,
        primary=i % 2,
        t=np.array([0.0, 1.0]),
        q=np.array([[i, 1.0], [i, 2.0]]),
        u=np.array([[i], [i + 1.0]]),
    )


class Split(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.episodes = [episode(i) for i in range(8)]
        self.X = np.arange(8.0)[:, None]
        self.info = {"total_episodes": 8, "total_frames": 16}

    def plan(self, threshold=0.25, fraction=0.25, seed=7, **options):
        return group_and_split(
            self.root, self.info, self.episodes, self.X, threshold, fraction, seed, **options
        )

    def write_map(self, **cols):
        path = self.root / MAP
        path.parent.mkdir(exist_ok=True)
        pq.write_table(pa.table(cols), path)

    def test_transitive_chain_and_inclusive_boundary_across_tasks(self):
        self.X[:3, 0] = [0, 0.25, 0.5]
        plan = self.plan()
        self.assertEqual(plan["group_count"], 6)
        self.assertEqual(
            plan["near_edges"], [dict(a=0, b=1, distance=0.25), dict(a=1, b=2, distance=0.25)]
        )
        self.assertEqual([plan["group_of"][i] for i in [0, 1, 2]], [0, 0, 0])
        self.assertRaises(ValueError, self.plan, validation_ids=[2])
        # Even dropping the bridge episode 1 later must not split 0 and 2.
        audit = audit_split(plan, [0], [2], self.episodes, self.X, 0.25)
        self.assertFalse(audit["passed"])
        self.assertEqual((audit["overlap_groups"], audit["near_count"]), ([0], 0))

    def test_exact_raw_stream_independent_of_label_clock_and_signed_zero(self):
        self.episodes[1].update(
            q=self.episodes[0]["q"].copy(), u=self.episodes[0]["u"].copy(), t=np.array([0.0, 3.0])
        )
        self.episodes[1]["q"][0, 0] = -0.0
        self.episodes[3]["q"] = self.episodes[2]["q"].copy()  # different commands
        plan = self.plan()
        self.assertEqual(plan["exact_edges"], [dict(a=0, b=1)])
        self.episodes[4].update(q=self.episodes[0]["q"], u=self.episodes[0]["u"])
        self.assertEqual(self.plan()["exact_edges"], [dict(a=0, b=1), dict(a=0, b=4), dict(a=1, b=4)])
        self.assertEqual(plan["near_edges"], [])
        self.assertRaises(ValueError, self.plan, validation_ids=[1])
        plan["group_of"][1] = 1  # damaged plan cannot hide identical numeric streams
        audit = audit_split(plan, [0], [1], self.episodes, self.X, 0.25)
        self.assertFalse(audit["passed"])
        self.assertEqual(audit["exact_count"], 1)

    def test_parent_session_and_distance_links_compose(self):
        self.write_map(
            episode_index=list(range(8)),
            source_episode=list(range(8)),
            origin_episode=[20, 20, 21, 22, 23, 24, 25, 26],
        )
        sessions = {i: str(i) for i in range(8)}
        sessions[2] = sessions[1]
        self.X[3] = self.X[2]
        plan = self.plan(groups=sessions, validation_ids=[4, 5])
        self.assertEqual([plan["group_of"][i] for i in range(4)], [0] * 4)
        audit = audit_split(plan, [0, 1], [1, 2], self.episodes, self.X, 0.25)
        self.assertEqual(audit["overlap_ids"], [1])
        self.assertEqual(audit["overlap_origins"], [20])
        self.assertEqual(audit["overlap_sessions"], [1])
        self.assertFalse(audit["passed"])

    def test_frame_lineage_and_v05_fallback(self):
        self.assertEqual(lineage_origins(self.root, self.info), {})
        ids = [i for i in range(8) for _ in range(2)]
        source = [10 + i // 2 for i in ids]
        self.write_map(episode_index=ids, frame_index=[0, 1] * 8, source_episode=source)
        plan = self.plan(validation_ids={0, 1})
        self.assertEqual(plan["origin_of"][1], 10)
        self.assertEqual(plan["group_count"], 4)
        self.assertRaises(ValueError, self.plan, validation_ids=[0])
        self.write_map(episode_index=ids, source_episode=source, origin_episode=ids)
        self.assertRaises(ValueError, self.plan)
        for columns in [
            dict(episode_index=ids),
            dict(episode_index=ids, source_episode=source[:-1] + [20]),
            dict(episode_index=ids[:-2], source_episode=source[:-2]),
            dict(episode_index=ids, frame_index=[0] * 16, source_episode=source),
            dict(episode_index=ids[:-1], frame_index=([0, 1] * 8)[:-1], source_episode=source[:-1]),
        ]:
            self.write_map(**columns)
            self.assertRaises(ValueError, self.plan)

    def test_stratified_reproducible_even_if_rows_reversed(self):
        p = self.plan()
        self.assertEqual(Counter(i % 2 for i in p["validation_ids"]), {0: 1, 1: 1})
        self.episodes.reverse()
        self.X = self.X[::-1]
        self.assertEqual(self.plan(), p)
        self.assertNotEqual(self.plan(seed=12)["validation_ids"], p["validation_ids"])
        self.assertEqual(len(self.plan(fraction=0.5)["validation_ids"]), 4)

    def test_fixed_sparse_partition_and_two_episodes(self):
        self.episodes = [self.episodes[i] for i in (1, 6)]
        self.X = self.X[[1, 6]]
        p = self.plan(validation_ids=[6], groups={1: 9, 6: 10})
        self.assertEqual((p["train_ids"], p["validation_ids"], p["fixed"]), ([1], [6], True))
        self.assertEqual(len(self.plan()["train_ids"]), 1)
        for ids in ([0], [], [1, 1], [1, 6]):
            self.assertRaises(ValueError, self.plan, validation_ids=ids)
        for groups in ({1: "only"}, {1: "same", 6: "same"}, {1: True, 6: 8}):
            self.assertRaises(ValueError, self.plan, groups=groups)

    def test_audit_recomputes_selected_cross_distances(self):
        p = self.plan(validation_ids=[6, 7])
        train = [1, 5, 3]
        a = audit_split(p, train, p["validation_ids"], self.episodes, self.X, 0.25)
        self.assertTrue(a["passed"])
        self.assertEqual(a["pairs_checked"], 6)
        self.assertEqual(a["closest_pair"], {"train": 5, "validation": 6})
        self.assertEqual(a["min_distance"], 1.0)
        json.dumps(a, allow_nan=False)
        moved = audit_split(p, [1, 7], [6], self.episodes, self.X, 0.25)
        self.assertFalse(moved["passed"])
        self.assertEqual(moved["unexpected_train_ids"], [7])
        self.X[7] = 1.25
        a = audit_split(p, train, p["validation_ids"], self.episodes, self.X, 0.25)
        self.assertEqual((a["passed"], a["near_count"]), (False, 1))
        for ids in ([], [8], [1, 1]):
            self.assertRaises(ValueError, audit_split, p, ids, [6], self.episodes, self.X, 0.25)

    def test_reject_invalid_parameters(self):
        for kwargs in [
            dict(threshold=1),
            dict(threshold=-1),
            dict(threshold=float("nan")),
            dict(seed=True),
            dict(fraction=0),
            dict(fraction=1),
        ]:
            self.assertRaises(ValueError, self.plan, **kwargs)
        self.X[1] = np.nan
        self.assertRaises(ValueError, self.plan)
        self.X = self.X[:1]
        self.assertRaises(ValueError, self.plan)


if __name__ == "__main__":
    unittest.main()
