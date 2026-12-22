"""Check synthetic task/mode balance, local control targets and metric coordinates."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow.parquet as pq

if find_spec("pandas") is None:
    raise unittest.SkipTest("Distribution demo requires pandas")

import pandas as pd
from examples.make_distribution_demo import TASKS, make_demo
from robodatakit import check


class DistributionDemo(unittest.TestCase):
    def test_two_shards_and_external_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo"
            make_demo(root)
            with self.assertRaises(FileExistsError):
                make_demo(root)
            audit = check(root)
            self.assertEqual((audit["status"], audit["episodes_seen"]), ("PASS", 72))
            tasks = pd.read_parquet(root / "meta/tasks.parquet")
            self.assertEqual(tasks["task_index"].to_dict(), dict(zip(TASKS, range(3))))
            labels = json.loads((root / "robodatakit/known_modes.json").read_text())
            files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
            self.assertEqual(len(files), 2)
            frames = pq.read_table(files)
            meta = pq.read_table(root / "meta/episodes").to_pylist()

        self.assertNotIn("mode", frames.column_names)
        self.assertNotIn("mode", meta[0])
        np.testing.assert_array_equal(frames["index"].to_numpy(), np.arange(len(frames)))
        self.assertGreater(len({m["length"] for m in meta}), 20)
        q = np.array(frames["observation.state"].to_pylist())
        action = np.array(frames["action"].to_pylist())
        counts = np.zeros((3, 4), int)
        for ep, m in enumerate(meta):
            lo, hi = m["dataset_from_index"], m["dataset_to_index"]
            task = frames["task_index"][lo].as_py()
            self.assertEqual(m["tasks"], [TASKS[task]])
            label = labels["episodes"][ep]
            self.assertEqual(label["episode_index"], ep)
            counts[task, label["mode"]] += 1
            targets = np.minimum(np.arange(lo, hi) + 2, hi - 1)
            np.testing.assert_array_equal(action[lo:hi], q[targets])
        np.testing.assert_array_equal(counts, [[10] * 4, [6] * 4, [2] * 4])

        profile = Path(__file__).resolve().parents[1] / "examples/distribution_demo.json"
        config = json.loads(profile.read_text())
        for values, key in ((q, "joint_limits"), (action, "action_limits")):
            lower, upper = np.asarray(config[key]).T
            self.assertTrue(np.all((lower <= values) & (values <= upper)))
        self.assertEqual((action[:, 3].min(), action[:, 3].max()), (0.0, 1.0))
        box = config["workspace"]
        base, first, second = box["links"]
        yaw, shoulder, elbow = q[:, :3].T
        r = first["a"] * np.cos(shoulder) + second["a"] * np.cos(shoulder + elbow)
        z = base["d"] + first["a"] * np.sin(shoulder) + second["a"] * np.sin(shoulder + elbow)
        xyz = np.column_stack((r * np.cos(yaw), r * np.sin(yaw), z))
        self.assertTrue(np.all((xyz >= box["lower"]) & (xyz < box["upper"])))
        np.testing.assert_allclose(z[[m["dataset_from_index"] for m in meta]], 0.12, atol=1e-6)
