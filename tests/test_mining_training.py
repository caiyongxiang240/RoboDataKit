"""Check matched continuation runs and audit the boundary between selection and testing."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for the failure mining experiment")

from robodatakit import mining_runs as runs, mining_scene as scene, mining_study as study
from robodatakit import mining_train as training
from robodatakit.batch_store import digest
from robodatakit.memory_cpu import Activity
from robodatakit.vision_corpus import _digest


class ContinuationTests(unittest.TestCase):
    def test_only_the_intended_inputs_labels_and_draws_change(self):
        rng = np.random.default_rng(28)
        x = rng.normal(size=(300, 11))
        y = np.eye(3)[rng.integers(3, size=len(x))]
        weights = dict(
            w1=rng.normal(size=(11, 16)), b1=np.zeros(16), w2=rng.normal(size=(16, 3)), b2=np.zeros(3)
        )
        initial = _digest(weights)
        base = Activity("history", weights, dict(seed=28, corpus="sample"))
        events = [
            dict(id="a", x=x[0], original="wander", label="wait"),
            dict(id="b", x=x[1], original="approach", label="approach"),
        ]
        with patch.object(training, "_train", wraps=training._train) as optimizer:
            models = dict(training.continue_training(base, (x, y), events))
        self.assertEqual(_digest(base.weights), initial)
        self.assertEqual(tuple(models), training.ARMS)
        self.assertEqual(optimizer.call_count, len(models))
        random, hard, corrected, resampled = [call.args for call in optimizer.call_args_list]
        sample = models["random"].report["background"]
        self.assertEqual(len(set(sample)), training.POOL)
        np.testing.assert_array_equal(random[0], x[sample])
        np.testing.assert_array_equal(random[1], y[sample])
        for arm, (inputs, labels, _, draws) in zip(models, (random, hard, corrected, resampled)):
            report = models[arm].report
            self.assertEqual(report["initial"], initial)
            self.assertEqual(draws.shape, (64, 64))
            self.assertEqual(report["weights_sha256"], _digest(models[arm].weights))
            if arm != "resampled":
                np.testing.assert_array_equal(draws, random[3])
            if arm == "random":
                self.assertEqual(report["hard_draws"], 0)
                continue
            self.assertEqual(report["background"], sample[2:])
            self.assertEqual(report["events"], ["a", "b"])
            self.assertEqual(report["hard_draws"], int((draws < 2).sum()))
            np.testing.assert_array_equal(inputs[:2], x[:2])
            np.testing.assert_array_equal(inputs[2:], random[0][2:])
            np.testing.assert_array_equal(labels[2:], random[1][2:])
        np.testing.assert_array_equal(hard[1][:2], [[1, 0, 0], [0, 1, 0]])
        np.testing.assert_array_equal(corrected[1][:2], [[0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(resampled[1], corrected[1])
        self.assertTrue((resampled[3][:, :16] < 2).all())
        np.testing.assert_array_equal(resampled[3][:, 16:], corrected[3][:, 16:])
        self.assertGreater(
            models["resampled"].report["hard_draws"], models["corrected"].report["hard_draws"]
        )


def _row(arm, seed, session, variant, outcome="timeout"):
    score = dict(
        departure=variant == "departure",
        outcome=outcome,
        wrong_commands=0,
        losses=1,
        recovered=0,
        first_search=None,
    )
    return dict(arm=arm, seed=seed, session=session, scene=variant, score=score)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            _row(arm, seed, group["session"], variant)
            for group in scene.sessions("validation")
            for seed in (28, 29)
            for arm in ("baseline", *training.ARMS)
            for variant in scene.SCENES
        ]

    def test_selection_prioritizes_safety_then_arrivals_then_departure_searches(self):
        self.assertEqual(training.select(self.rows), "random")
        for row in self.rows:
            score = row["score"]
            if row["arm"] == "random" and row["seed"] == 29:
                score["wrong_commands"] = 1
            if row["arm"] != "hard" and not score["departure"]:
                score["outcome"] = "verified"
            if row["arm"] == "resampled" and score["departure"]:
                score["first_search"] = 0
        self.assertEqual(training.select(self.rows), "resampled")
        for row in self.rows:
            if row["arm"] == "resampled" and row["score"]["departure"]:
                row["score"]["outcome"] = "false_stop"
        self.assertEqual(training.select(self.rows), "corrected")

    def test_every_seed_requires_each_arm_path_and_scene_exactly_once(self):
        rows = self.rows
        for invalid in (
            [],
            rows[1:],
            rows + [rows[0]],
            [rows[1], *rows[1:]],
            [dict(rows[0], session="test-01"), *rows[1:]],
            [r for r in rows if r["arm"] != "hard" or r["seed"] != 29],
        ):
            with self.assertRaises(ValueError):
                training.select(invalid)

    def test_sign_flips_group_all_seeds_and_variants_on_one_path(self):
        rows = [
            _row(arm, seed, path, variant, "verified" if arm == "corrected" else "timeout")
            for path in ("test-01", "test-02")
            for variant in ("extended", "crossing", "departure")
            for seed in (28, 29)
            for arm in ("baseline", "corrected")
        ]
        result = training.paired(rows, "corrected")
        self.assertEqual(result["pairs"], 8)
        self.assertEqual(result["gains"], 8)
        self.assertEqual(result["group_deltas"], {"test-01": 4, "test-02": 4})
        self.assertEqual(result["sign_flip_p"], 0.5)
        for row in rows:
            if row["session"] == "test-02" and not row["score"]["departure"]:
                row["score"]["outcome"] = "verified" if row["arm"] == "baseline" else "timeout"
        reversal = training.paired(rows, "corrected")
        self.assertEqual((reversal["gains"], reversal["regressions"]), (4, 4))
        self.assertEqual((reversal["delta_pp"], reversal["sign_flip_p"]), (0, 1))
        for invalid in (rows[1:], rows + [rows[0]], rows + rows[:2]):
            with self.assertRaises(ValueError):
                training.paired(invalid, "corrected")


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "experiment"

    def test_abort_discards_staging_and_success_never_overwrites_prior_work(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with runs.publish(self.output) as stage:
                runs.write(stage / "selection.json", {})
                self.assertFalse(self.output.exists())
                raise RuntimeError("interrupted")
        self.assertEqual(list(self.root.iterdir()), [])
        with runs.publish(self.output) as stage:
            runs.write(stage / "selection.json", {"selected": "hard"})
        with self.assertRaises(FileExistsError), runs.publish(self.output):
            self.fail("an existing experiment must remain intact")
        self.assertEqual(runs.read(self.output / "selection.json"), {"selected": "hard"})

    @patch.object(scene, "SCENES", ("extended",))
    @patch.object(training, "SCENES", ("extended",))
    @patch.dict(scene._GROUPS, {k: v[:1] for k, v in scene._GROUPS.items()})
    def test_real_run_locks_finalists_before_testing_and_rejects_altered_artifacts(self):
        dataset = self.root / "dataset"
        with ZipFile(
            Path(__file__).resolve().parents[1] / "reference" / "memory-activities.zip"
        ) as archive:
            archive.extractall(dataset)
        collection = self.root / "collection"
        runs.collect(dataset, collection, seeds=(28,))
        scheduled = []

        def schedule(root, models, split, **kwargs):
            scheduled.append(split)
            self.assertFalse(self.output.exists())
            if split == "test":
                lock = runs.read(root / "selection.json")
                self.assertEqual(lock["validation"], digest(runs.read(root / "validation/index.json")))
                self.assertCountEqual([a for a, _ in models], ["baseline", lock["selected"]])
                self.assertEqual(
                    [c["model"] for c in lock["checkpoints"]],
                    [digest(scene.encode_policy(p)) for _, p in models],
                )
            return runs.run_split(root, models, split, **kwargs)

        with patch.object(study, "run_split", schedule):
            result = study.train(dataset, collection, self.output, simulate_review=True)
        self.assertEqual(scheduled, ["validation", "test"])
        audit = study.verify(self.output)
        self.assertEqual(audit["selected"], result["selected"])
        self.assertGreater(audit["media_checked"], 0)
        for name, key in (
            ("review.json", "reviewer"),
            ("selection.json", "selected"),
            ("summary.json", "retained"),
            ("checkpoints/baseline-28.json", "corpus"),
            ("validation/index.json", "key"),
            ("test/index.json", "key"),
        ):
            path = self.output / name
            original = path.read_bytes()
            data = json.loads(original)
            row = data[0] if isinstance(data, list) else data
            row[key] = "changed"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.subTest(file=name), self.assertRaises(ValueError):
                study.verify(self.output)
            path.write_bytes(original)
        trace = next((self.output / "test/traces").glob("*.json.gz"))
        trace.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            study.verify(self.output)
