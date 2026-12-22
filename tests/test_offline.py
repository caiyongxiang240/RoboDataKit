"""Offline plugin and copying regressions with a physical v0.8 split."""

import json
import unittest
from contextlib import redirect_stdout
from copy import copy, deepcopy
from dataclasses import dataclass, field
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from examples.make_demo import make_demo
from examples.offline_baseline import main
from robodatakit.clean_tables import MAP
from robodatakit.curate_export import export_subsets
from robodatakit.offline import (
    ClipPolicy,
    EpisodeReplay,
    FrameReplay,
    IdentityPolicy,
    MeanModel,
    OfflineLearner,
    RidgeModel,
)


def sequences():
    # State and command identify both the local episode and the actual step.
    return [
        {
            "episode": i,
            "q": (i * 100 + np.arange(n))[:, None],
            "u": (i * 100 + np.arange(n) + 10)[:, None],
        }
        for i, n in [(7, 2), (9, 8)]
    ]


@dataclass
class OffsetPolicy(IdentityPolicy):
    options: dict = field(default_factory=lambda: {"offsets": [0.0, 0.0]})

    def __call__(self, states):
        return super().__call__(states) + self.options["offsets"]


class ReplayAndCopy(unittest.TestCase):
    def test_replay_keeps_local_indices_and_never_pads(self):
        for replay, expected in [(FrameReplay(seed=15), 0.2), (EpisodeReplay(seed=15), 0.5)]:
            batch = replay.sample(sequences(), 8192)
            self.assertAlmostEqual(np.mean(batch.episode == 7), expected, delta=0.025)
            np.testing.assert_array_equal(batch.q[:, 0], batch.episode * 100 + batch.step)
            np.testing.assert_array_equal(batch.u, batch.q + 10)
            self.assertEqual(set(batch.step[batch.episode == 7]), set(range(2)))
            self.assertEqual(set(batch.step[batch.episode == 9]), set(range(8)))
            with self.assertRaises(ValueError):
                replay.sample(sequences(), 0)
            bad = sequences()
            bad[0]["u"] = bad[0]["u"][:1]
            with self.assertRaises(ValueError):
                replay.sample(bad, 8)

    def test_default_clone_is_fresh_after_fit(self):
        learner = OfflineLearner()
        learner.batch_ = batch = learner.replay.sample(sequences(), 32)
        learner.model.fit(batch.q, batch.u)
        learner.policy.fit(learner.model, batch.u)
        self.assertEqual(learner.policy(batch.q).shape, (32, 1))
        clone = learner.clone()
        self.assertEqual(clone, OfflineLearner())
        self.assertFalse(hasattr(clone, "batch_"))
        self.assertFalse(hasattr(clone.model, "weights_"))
        self.assertFalse(hasattr(clone.policy, "model_"))
        np.testing.assert_array_equal(clone.replay.sample(sequences(), 32).q, batch.q)

    def test_custom_copy_retains_nested_configuration_only(self):
        learner = OfflineLearner(
            model=RidgeModel(alpha=0.83),
            policy=OffsetPolicy({"offsets": [0.1, -0.3], "extra": {"scales": [2.0, 3.0]}}),
            replay=FrameReplay(seed=301),
            samples=133,
        )
        first = learner.replay.sample(sequences(), 4)
        learner.model.fit(first.q, first.u)
        learner.policy.fit(learner.model, first.u)
        for duplicate in [learner.clone(), learner.copy(), copy(learner), deepcopy(learner)]:
            self.assertEqual(duplicate, learner)
            self.assertIsInstance(duplicate.replay, FrameReplay)
            self.assertIsInstance(duplicate.policy, OffsetPolicy)
            self.assertIsNot(duplicate.model, learner.model)
            self.assertIsNot(duplicate.replay.rng, learner.replay.rng)
            self.assertFalse(hasattr(duplicate.model, "weights_"))
            self.assertFalse(hasattr(duplicate.policy, "model_"))
            np.testing.assert_array_equal(duplicate.replay.sample(sequences(), 4).q, first.q)
            duplicate.policy.options["extra"]["scales"][0] = -7
            self.assertEqual(learner.policy.options["extra"]["scales"], [2.0, 3.0])
        bounded = ClipPolicy(lower=[0.0, 0.0], upper=[2.0, 3.0])
        bounded.clone().upper[0] = 99.0
        self.assertEqual(bounded.upper[0], 2.0)


@unittest.skipIf(find_spec("pandas") is None, "Requires pandas for LeRobot tables")
class PhysicalBaseline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "raw"
        make_demo(root)
        self.out = root.parent / "out"
        report = {
            "schema": "robodatakit.curation/1",
            "train_ids": [0, 1],
            "validation_ids": [2],
            "leakage": {"passed": True},
            "episodes": [
                {
                    "episode": i,
                    "group": i,
                    "origin": i,
                    "frames": 6,
                    "status": "train" if i < 2 else "validation",
                }
                for i in range(3)
            ],
        }
        export_subsets(root, self.out, report)

    def test_future_state_is_not_a_training_input(self):
        from robodatakit.convert_lerobot import META

        split = self.out / "train"
        (split / META).write_text("{}")
        path = split / MAP
        table = pq.read_table(path)
        times = table["source_timestamp"].to_numpy()
        pq.write_table(table.append_column("state_time", pa.array(times - 0.01)), path)
        OfflineLearner().run(self.out)
        pq.write_table(table.append_column("state_time", pa.array(times + 0.01)), path)
        with self.assertRaisesRegex(ValueError, "future state"):
            OfflineLearner().run(self.out)

    def test_training_only_scaling_and_clipping(self):
        learner = OfflineLearner(policy=ClipPolicy(), samples=256)
        metrics = learner.run(self.out)
        self.assertEqual(metrics["validation_frames"], 6)
        self.assertEqual(set(learner.batch_.episode), {0, 1})
        # Validation alone has value .2 on channel 1.
        self.assertLess(learner.batch_.q[:, 1].max(), 0.11)
        np.testing.assert_allclose(learner.model.mean_, learner.batch_.q.mean(0))
        np.testing.assert_allclose(learner.policy.hi_, [0.6, 0.1])
        self.assertAlmostEqual(metrics["mae_by_axis"][1], 0.1)
        self.assertEqual(metrics, learner.clone().run(self.out))
        self.assertEqual(metrics, learner.run(self.out))
        with self.assertRaises(ValueError):
            OfflineLearner(policy=ClipPolicy(lower=[0.0], upper=[1.0])).run(self.out)

    def test_independent_plugin_swaps_and_cli(self):
        learner = OfflineLearner(model=MeanModel(), replay=FrameReplay(seed=7), samples=23)
        metrics = learner.run(self.out)
        self.assertEqual(metrics["model"], "MeanModel")
        np.testing.assert_allclose(learner.policy(np.zeros(2)), learner.batch_.u.mean(0))
        learner.policy = OffsetPolicy({"offsets": [0.5, 0.5]})
        updated = learner.run(self.out)
        self.assertGreater(updated["mae"], metrics["mae"])
        text = StringIO()
        with redirect_stdout(text):
            main(
                [str(self.out), "--model", "mean", "--replay", "frame", "--seed", "7", "--samples", "23"]
            )
        self.assertEqual(json.loads(text.getvalue()), metrics)

    def test_refuse_unverified_or_contaminated_splits(self):
        path = self.out / "curation.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for patch in ("leakage", "status", "group"):
            report = deepcopy(original)
            if patch == "leakage":
                report["leakage"]["passed"] = False
            else:
                report["episodes"][2][patch] = report["episodes"][0][patch]
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                OfflineLearner().run(self.out)
        path.write_text(json.dumps(original), encoding="utf-8")
        lineage = self.out / "validation" / MAP
        table = pq.read_table(lineage)
        index = table.schema.get_field_index("source_episode")
        pq.write_table(table.set_column(index, "source_episode", pa.array([0] * 6)), lineage)
        with self.assertRaisesRegex(ValueError, "source mapping"):
            OfflineLearner().run(self.out)
