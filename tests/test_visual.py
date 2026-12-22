"""End-to-end checks on small, independent in-memory camera histories."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if not (find_spec("torch") and find_spec("PIL")):
    raise unittest.SkipTest("requires vision extras")

import torch
from robodatakit.training_data import Windows, fit_stats
from robodatakit.vision_corpus import Corpus, read_corpus, write_corpus
from robodatakit.vision_features import anchor_features, prepare_features
from robodatakit.visual import run_visual, load_visual_policy, evaluate_visual, settings


def dataset():
    rng = np.random.default_rng(12)

    def episode(n):
        q = rng.normal(size=(n, 2)).astype(np.float32)
        return dict(q=q, u=q * 0.25)

    def pixels(n):
        return rng.integers(0, 256, size=(n, 2, 32, 32, 3), dtype=np.uint8)

    return Corpus(
        dict(
            kind="lerobot",
            fps=30,
            states=["a", "b"],
            actions=["a", "b"],
            cameras=["up", "side"],
            size=32,
            scale=[2, 2],
            train_ids=[1, 8],
            validation_ids=[4, 12],
        ),
        [episode(4), episode(6)],
        [episode(3), episode(4)],
        pixels(10),
        pixels(7),
    )


class VisionPipeline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.scratch = Path(tmp.name)
        self.ds = self.scratch / "input"
        self.data = dataset()
        write_corpus(self.data, self.ds)
        self.plan = dict(
            title="</script><bad>",
            common=dict(steps=4, batch_size=4, history=2, horizon=4, anchor=True, warmup=2, width=12),
            cases=[dict(model="act", fusion="attention"), dict(model="diffusion")],
        )

    def test_snapshot_validation_and_boundaries(self):
        data = read_corpus(self.ds)
        self.assertEqual(data.digest, self.data.digest)
        self.assertTrue(np.array_equal(data.images, self.data.images))
        w = Windows(data.train, fit_stats(data.train), 2, 3)
        y = torch.arange(10)[:, None, None].float()
        anchored = anchor_features(y, w, True)
        self.assertEqual(anchored[:, 0, 1].tolist(), [0] * 4 + [4] * 6)
        with self.assertRaises(FileExistsError):
            write_corpus(data, self.ds)
        data.meta["validation_ids"] = [1, 7]
        with self.assertRaisesRegex(ValueError, "shared"):
            write_corpus(data, self.scratch / "bad")
        data.meta["validation_ids"] = [7, 3]
        data.images = data.images[:-1]
        with self.assertRaisesRegex(ValueError, "misaligned"):
            data.validate()
        with np.load(self.ds / "dataset.npz", allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}
        arrays["train_images"][0, 0, 0, 0, 0] ^= 1
        np.savez(self.ds / "dataset.npz", **arrays)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            read_corpus(self.ds)

    def test_validation_and_unused_view_cannot_change_training_features(self):
        d = self.data
        w = Windows(d.train, fit_stats(d.train), 2, 2)
        cfg = settings(dict(encoder="vit_tiny", warmup=3, views=[0]), d.meta)
        _, norm, train, val, trace = prepare_features(cfg, d, w)
        d.images[:, 1] = 0
        d.val_images.fill(0)
        _, norm2, other, changed, trace2 = prepare_features(cfg, d, w)
        self.assertTrue(torch.equal(train, other))
        self.assertTrue(torch.equal(norm["mean"], norm2["mean"]))
        self.assertTrue(torch.equal(norm["std"], norm2["std"]))
        self.assertEqual(trace, trace2)
        self.assertFalse(torch.equal(val, changed))

    def test_checkpoint_metrics_history_and_reset(self):
        out = self.scratch / "train"
        initial = torch.random.get_rng_state()
        r = run_visual(self.ds, out, self.plan)
        self.assertTrue(torch.equal(initial, torch.random.get_rng_state()))
        html = (out / "report.html").read_text()
        self.assertNotIn("</script><bad>", html)
        self.assertNotIn("___VISION_JSON___", html)
        self.assertEqual(r, json.loads((out / "report.json").read_text()))
        self.assertEqual(len(r["runs"][0]["offline"]["images"]), 3)
        self.assertIsNone(r["runs"][1]["offline"]["images"])
        for i, row in enumerate(r["runs"]):
            self.assertEqual(row["metrics"]["valid_by_offset"], [7, 5, 3, 1])
            self.assertIsNone(row["rollout"])
            ck = out / (row["name"] + ".pt")
            re = evaluate_visual(self.ds, self.scratch / f"eval{i}", ck)["runs"][0]
            self.assertEqual(re["metrics"], row["metrics"])
            self.assertEqual(re["offline"]["predicted"], row["offline"]["predicted"])
            policy = load_visual_policy(self.ds, ck)

            def infer():
                return np.stack(
                    [
                        policy(q, rgb)
                        for q, rgb in zip(self.data.validation[0]["q"], self.data.val_images)
                    ]
                )

            first = infer()
            policy.reset()
            np.testing.assert_array_equal(first, infer())
            if i == 0:
                np.testing.assert_allclose(first, row["offline"]["predicted"], atol=1e-5)
            with self.assertRaisesRegex(ValueError, "RGB"):
                policy(self.data.validation[0]["q"][0], self.data.val_images[0, :1])
        self.data.val_images[0, 0, 0, 0, 0] ^= 1
        write_corpus(self.data, self.scratch / "changed")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load_visual_policy(self.scratch / "changed", ck)

    def test_inadmissible_plans(self):
        for opts in (
            dict(views=[1, 1]),
            dict(views=[0, 2]),
            dict(batch_size=True),
            dict(encoder="rnn"),
            dict(warmup=-2),
            dict(lr=0),
            dict(unused=1),
            dict(width=7),
            dict(encoder="resnet18"),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                settings(opts, self.data.meta)
        with self.assertRaisesRegex(ValueError, "offline"):
            run_visual(self.ds, self.scratch / "other", dict(self.plan, trials=1))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run_visual(self.ds, self.scratch / "other", dict(self.plan, cases=[{}, {}]))
        with self.assertRaisesRegex(ValueError, "outside"):
            run_visual(self.ds, self.ds / "bad", self.plan)
        with self.assertRaisesRegex(ValueError, "local"):
            run_visual(
                self.ds,
                self.scratch / "other",
                dict(self.plan, cases=[dict(encoder="resnet18", warmup=0)]),
            )
