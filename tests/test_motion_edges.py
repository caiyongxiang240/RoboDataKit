"""Exercise trajectory checks through the public API on real Parquet files."""

import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from examples.make_demo import make_demo
from robodatakit import check


class MotionEdges(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_demo(self.root)
        self.first = self.root / "data/chunk-000/file-000.parquet"
        self.last = self.root / "data/chunk-000/file-001.parquet"

    @staticmethod
    def write(path, rows):
        schema = pq.read_schema(path)
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)

    def test_jump_on_first_row_of_second_batch(self):
        # A single episode. The only jump straddles the 4096-row read boundary.
        n = 4097
        info_path = self.root / "meta/info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info.update(total_frames=n, total_episodes=1)
        info_path.write_text(json.dumps(info), encoding="utf-8")
        manifest = self.root / "meta/episodes/chunk-000/file-000.parquet"
        ep = pq.read_table(manifest).to_pylist()[0]
        ep.update(length=n, dataset_to_index=n)
        self.write(manifest, [ep])
        self.last.unlink()
        rows = []
        for i in range(n):
            x = 1.0 if i == n - 1 else 0.0
            rows.append(
                {
                    "index": i,
                    "episode_index": 0,
                    "frame_index": i,
                    "task_index": 0,
                    "timestamp": i / info["fps"],
                    "observation.state": [x, 0.0],
                    "action": [x, 0.0],
                }
            )
        self.write(self.first, rows)

        report = check(
            self.root, trajectory={"max_speed": 20, "max_acceleration": 500, "max_action_step": 0.5}
        )
        self.assertEqual(report["status"], "WARN")
        self.assertEqual(report["counts"], {"joint_speed": 1, "joint_acceleration": 1, "action_jump": 1})
        self.assertCountEqual(
            [(e["rule"], e["episode"], e["frame"]) for e in report["examples"]],
            [("joint_speed", 0, 4096), ("joint_acceleration", 0, 4095), ("action_jump", 0, 4096)],
        )

    def test_episode_boundary_even_when_time_is_continuous(self):
        # Eliminate time resets as a possible reason for suppressing the jump.
        for path in (self.first, self.last):
            rows = pq.read_table(path).to_pylist()
            for row in rows:
                row["timestamp"] = row["index"] / 30
                row["action"] = row["observation.state"] = [100.0 * row["episode_index"], 0.0]
            self.write(path, rows)
        report = check(
            self.root, trajectory={"max_speed": 1, "max_acceleration": 1, "max_action_step": 1}
        )
        self.assertEqual(report["counts"], {})

    def test_no_motion_across_invalid_samples_or_gaps(self):
        original = pq.read_table(self.first)
        for fault in ("non_finite", "frame_sequence", "time_order", "time_interval"):
            with self.subTest(fault=fault):
                rows = original.to_pylist()
                for i, row in enumerate(rows[:6]):
                    x = 100.0 if i >= 3 else 0.0
                    row["action"] = row["observation.state"] = [x, 0.0]
                if fault == "non_finite":
                    rows[2]["action"] = rows[2]["observation.state"] = [float("nan"), 0.0]
                elif fault == "frame_sequence":
                    # Keep dt regular so only the missing frame breaks continuity.
                    rows.pop(2)
                    for i, row in enumerate(rows[:5]):
                        row["timestamp"] = i / 30
                else:
                    offset = -1 if fault == "time_order" else 1
                    for i in range(3, 6):
                        rows[i]["timestamp"] = (i + offset) / 30
                self.write(self.first, rows)
                report = check(
                    self.root, trajectory={"max_speed": 10, "max_acceleration": 10, "max_action_step": 1}
                )
                self.assertIn(fault, report["counts"])
                for rule in ("joint_speed", "joint_acceleration", "action_jump"):
                    self.assertNotIn(rule, report["counts"])

    def test_stationary_tail_flushed_once_at_end_of_file(self):
        rows = pq.read_table(self.last).to_pylist()
        for row in rows[2:]:
            row["observation.state"] = [0.2, 0.2]
        self.write(self.last, rows)
        limits = {"idle_speed": 0.01, "idle_range": 0.001, "idle_seconds": 0.09}
        report = check(self.root, trajectory=limits)
        self.assertEqual(report["counts"], {"stationary_segment": 1})
        event = report["examples"][0]
        self.assertEqual((event["episode"], event["frame"], event["end_frame"]), (2, 2, 5))
        # Four samples span three intervals, i.e. 0.10 s, not 0.133 s.
        limits["idle_seconds"] = 0.11
        self.assertEqual(check(self.root, trajectory=limits)["counts"], {})

    def test_acceleration_uses_both_intervals_and_the_middle_frame(self):
        rows = pq.read_table(self.first).to_pylist()
        # q = -t^2 has constant acceleration -2 even with alternating intervals.
        for row, t in zip(rows, [0, 0.030, 0.067, 0.097, 0.134, 0.164]):
            row["timestamp"] = t
            row["observation.state"] = [-t * t, 0.0]
        self.write(self.first, rows)
        high = check(self.root, trajectory={"max_acceleration": [2.05, None]})
        self.assertEqual(high["counts"], {})
        low = check(self.root, trajectory={"max_acceleration": [1.95, None]})
        self.assertEqual(low["counts"], {"joint_acceleration": 4})
        self.assertCountEqual(
            [(e["episode"], e["frame"]) for e in low["examples"]], [(0, 1), (0, 2), (0, 3), (0, 4)]
        )

    def test_threshold_vectors_must_match_feature_dimensions(self):
        for key in ("max_speed", "max_acceleration", "max_action_step", "idle_speed", "idle_range"):
            limits = {"idle_speed": 1, "idle_range": 1, "idle_seconds": 1}
            limits[key] = [1.0]  # The demo has two state axes and two action axes.
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(self.root, trajectory=limits)
