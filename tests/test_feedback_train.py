"""Exercise the training boundary from a verified release to a new exportable candidate."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples.make_batch_demo import make_batch_demo
from robodatakit.batch import run_batch
from robodatakit.batch_store import digest
from robodatakit.deploy_export import export_release, read_source
from robodatakit.feedback_train import adapt
from robodatakit.stream_pack import pack_stream
from robodatakit.stream_store import read_manifest


def clip(release, number, n, split="train"):
    stamps = np.arange(1, n + 1, dtype=np.int64) * 100_000_000
    q = np.arange((n + 1) * 2, dtype=np.float32).reshape(n + 1, 2) / 25 + number / 100
    result = dict(
        id=digest(["clip", number]),
        review_id=digest(["review", number]),
        session=digest(["session", number]),
        split=split,
        release=release["id"],
        stamps=stamps,
        state=np.stack([q[:-1], q[1:]], axis=1),
        action=np.full((n, 2), 0.9, dtype=np.float32),
    )
    if release["schema"]["cameras"]:
        result.update(
            rgb=np.full((n, *release["schema"]["rgb_shape"]), number, dtype=np.uint8),
            camera_stamps=stamps[:, None] - np.array([100, 200], np.int64),
        )
    return result


@unittest.skipUnless(
    all(
        find_spec(k)
        for k in ("torch", "onnx", "onnxruntime", "webdataset", "h5py", "av", "PIL", "pandas")
    ),
    "Requires the deployment and conversion extras",
)
class FeedbackTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from robodatakit.stream_train import train_stream

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.stream, cls.source, cls.store = (cls.root / k for k in ("stream", "run", "releases"))
        run_batch(make_batch_demo(cls.root / "input", count=2, frames=5), cls.root / "collection")
        pack_stream(cls.root / "collection", cls.stream, shard_size=3, images=True)
        train_stream(cls.stream, cls.source, batch_size=5, device="cpu")
        cls.release = export_release(cls.source, stream=cls.stream, store=cls.store)

    def setUp(self):
        self.train = clip(self.release, 1, 3)
        self.validation = clip(self.release, 2, 2, "validation")
        self.options = dict(
            source=self.source,
            stream=self.stream,
            release=self.release,
            replay=4,
            epochs=2,
            batch_size=4,
            clips=[self.train, self.validation],
        )
        self.output = self.root / self._testMethodName

    def test_corrections_stop_at_clip_end_and_replay_preserves_originals(self):
        from robodatakit.streaming import make_loader

        train2 = clip(self.release, 3, 1)
        self.options["clips"].append(train2)
        report = adapt(output=self.output, **self.options)
        self.assertEqual(report, json.loads((self.output / "adaptation.json").read_text()))
        saved, identity = read_source(self.output / "run")
        self.assertEqual(saved["feedback"]["parent_checkpoint"], self.release["checkpoint_sha256"])
        self.assertEqual(identity["weights_sha256"], report["candidate_weights_sha256"])
        self.assertNotEqual(identity["weights_sha256"], self.release["weights_sha256"])
        self.assertEqual(saved["steps"], 4)
        self.assertTrue(all(int(row["step"]) == 4 for row in saved["optimizer"]["state"].values()))
        stream = self.output / "stream"
        manifest = read_manifest(stream, report["stream_id"])
        self.assertEqual(manifest["stats"], read_manifest(self.stream)["stats"])
        self.assertNotIn(self.validation["id"], json.dumps(manifest))
        original = next(iter(make_loader(self.stream, shuffle=0, batch_size=10)))
        batch = next(iter(make_loader(stream, shuffle=0, batch_size=8)))
        for i, meta in enumerate(batch["metadata"][:4]):
            self.assertNotEqual(meta["recording"], self.validation["id"])
            row = self.train if meta["recording"] == self.train["id"] else train2
            self.assertEqual(meta["camera_stamps_ns"], row["camera_stamps"][meta["step"]].tolist())
            self.assertEqual(int(batch["valid"][i].sum()), len(row["state"]) - meta["step"])
            np.testing.assert_array_equal(batch["rgb"][i].numpy(), row["rgb"][meta["step"]])
        indices = report["replay_indices"]
        self.assertEqual(len(set(indices)), 4)
        for field in ("state", "action", "valid", "rgb"):
            np.testing.assert_array_equal(batch[field][4:].numpy(), original[field][indices].numpy())

    def test_holdout_labels_and_margin_do_not_influence_learning(self):
        small = clip(self.release, 3, 1, "validation")
        self.options["clips"].append(small)
        report = adapt(output=self.output, **self.options)
        self.assertEqual(sorted(row["coordinates"] for row in report["sessions"]), [2, 6])
        for key in ("parent_mae", "candidate_mae"):
            self.assertAlmostEqual(report[key], np.mean([r[key] for r in report["sessions"]]))
        self.assertTrue(report["accepted"])
        strict = adapt(output=self.root / "strict", min_improvement=1e6, **self.options)
        self.assertFalse(strict["accepted"])
        self.validation["action"].fill(-8)
        self.validation["review_id"] = digest("new targets")
        self.options["clips"].reverse()
        changed = adapt(output=self.root / "changed", **self.options)
        self.assertNotEqual(changed["candidate_mae"], report["candidate_mae"])
        for key in ("stream_id", "candidate_weights_sha256", "replay_indices"):
            self.assertEqual(changed[key], report[key])
            self.assertEqual(strict[key], report[key])

    def test_rejects_mixed_sessions_duplicates_overlap_and_invalid_sensor_times(self):
        for invalid in (
            dict(self.validation, session=self.train["session"]),
            dict(self.validation, id=self.train["id"]),
            dict(self.validation, release="0" * 64),
            dict(
                self.train,
                split="validation",
                id=self.validation["id"],
                review_id=self.validation["review_id"],
                session=self.validation["session"],
            ),
            dict(self.validation, stamps=np.zeros(2, np.int64)),
            dict(self.validation, camera_stamps=self.validation["camera_stamps"] + 201),
            dict(self.validation, action=self.validation["action"] * np.nan),
        ):
            with self.assertRaises(ValueError):
                adapt(output=self.output, **dict(self.options, clips=[self.train, invalid]))
        self.options["clips"].append(dict(clip(self.release, 4, 1), session=self.train["session"]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            adapt(output=self.output, **self.options)
        self.assertFalse(self.output.exists())

    def test_failed_evaluation_never_publishes_a_candidate(self):
        with patch("robodatakit.feedback_train._evaluate", side_effect=ValueError("invalid prediction")):
            with self.assertRaisesRegex(ValueError, "invalid prediction"):
                adapt(output=self.output, **self.options)
        self.assertFalse(self.output.exists())
        for invalid in (
            dict(replay=False),
            dict(seed=-1),
            dict(min_improvement=-0.1),
            dict(release=dict(self.release, id="a" * 64)),
            dict(clips=[self.train]),
        ):
            with self.assertRaises(ValueError):
                adapt(output=self.output, **dict(self.options, **invalid))

    def test_next_iteration_inherits_session_boundaries_even_after_resampling(self):
        first = adapt(output=self.output, **self.options)
        source, stream = self.output / "run", self.output / "stream"
        release = export_release(source, stream=stream, store=self.store)
        self.assertEqual(release["checkpoint_sha256"], first["candidate_checkpoint"])
        options = dict(
            source=source,
            stream=stream,
            release=release,
            replay=1,
            epochs=1,
            output=self.root / "second",
            clips=[clip(release, 3, 2), clip(release, 4, 1, "validation")],
        )
        train = options["clips"][0]
        original = train["session"]
        train["session"] = self.validation["session"]
        with self.assertRaisesRegex(ValueError, "cannot cross"):
            adapt(**options)
        train["session"] = original
        second = adapt(**options)
        self.assertEqual(second["parent_weights_sha256"], first["candidate_weights_sha256"])
        self.assertEqual(second["parent_stream_id"], first["stream_id"])

    def test_diffusion_uses_paired_noise_and_valid_coordinates(self):
        from robodatakit.stream_train import train_stream

        source = self.root / "diffusion"
        stream = self.root / "state-only"
        pack_stream(self.root / "collection", stream)
        train_stream(stream, source, device="cpu", model="diffusion")
        release = export_release(source, stream=stream, store=self.store)
        clips = [clip(release, 1, 2), clip(release, 2, 5, "validation")]
        settings = dict(source=source, stream=stream, release=release, clips=clips, epochs=1)
        # With no optimizer update the two predictors must agree exactly, including diffusion noise.
        with patch("torch.optim.AdamW.step", return_value=None):
            result = adapt(output=self.output, **settings)
        self.assertEqual(result["sessions"][0]["coordinates"], 28)
        self.assertEqual(result["candidate_mae"], result["parent_mae"])
        self.assertFalse(result["accepted"])
