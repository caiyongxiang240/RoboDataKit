"""Enforce episode, parameter and simulator boundaries in language-conditioned training."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if not find_spec("torch"):
    raise unittest.SkipTest("Install the vla extra for adapter tests")

import torch

from robodatakit.vision_corpus import Corpus, write_corpus, read_corpus
from robodatakit.vla import fingerprint, grasp_trials, load_policy, replay, train
from robodatakit.vla_cli import _unique
from robodatakit.vla_data import Windows, decode, labels, schema
from robodatakit.vla_lora import inject


def corpus():
    def episode(x):
        q = np.array([[i + x, 4] for i in range(3)], dtype=np.float32)
        return dict(q=q, u=q.copy())

    meta = dict(
        kind="lerobot",
        size=8,
        cameras=["wrist", "front"],
        states=["x", "y"],
        actions=["a", "b"],
        scale=[2, 1],
        train_ids=[23, 49],
        validation_ids=[71],
        fps=10,
    )
    frames = np.zeros((9, 2, 8, 8, 3), dtype=np.uint8)
    frames[:, 0] = np.arange(9)[:, None, None, None]
    frames[:, 1] = 255
    return Corpus(meta, [episode(0), episode(10)], [episode(100)], frames[:6], frames[6:])


PROMPTS = {"23": "lift", "49": "lower", "71": "hold"}


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "corpus"
        self.adapter = Path(tmp.name) / "run"
        write_corpus(corpus(), self.data)
        self.corpus = read_corpus(self.data)

    def fit(self, output=None, **kw):
        return train(
            self.data,
            output or self.adapter,
            backend="reference",
            prompts=PROMPTS,
            steps=8,
            rank=1,
            alpha=1.0,
            horizon=2,
            lr=0.01,
            **kw,
        )

    def test_complete_chunks_follow_source_ids_views_and_train_statistics(self):
        spec = schema(self.corpus, ["front", "wrist"], 2)
        self.assertEqual(spec["action_bounds"], [[0, 4], [12, 4]])
        data = Windows(self.corpus, spec, PROMPTS, "train")
        self.assertEqual(len(data.rows), 4)
        batch, raw = data.batch([1, 2], "cpu", training=True)
        self.assertEqual(batch["instruction"], ["lift", "lower"])
        self.assertEqual(batch["images"][:, :, 0, 0, 0].tolist(), [[255, 1], [255, 3]])
        self.assertEqual(raw[:, :, 0].tolist(), [[1, 2], [10, 11]])
        self.assertTrue((batch["action"][:, :, 1] == 0).all())
        np.testing.assert_allclose(decode(batch["action"], spec, 2), raw, atol=1e-6)
        held, raw = Windows(self.corpus, spec, PROMPTS, "validation").batch([0], "cpu")
        self.assertNotIn("action", held)
        self.assertEqual(held["state"].tolist(), [[1.0, 0.0]])
        self.assertEqual(raw[0, 0, 0], 100)
        with self.assertRaisesRegex(ValueError, "shorter"):
            Windows(self.corpus, schema(self.corpus, None, 4), PROMPTS, "train")

    def test_reject_invalid_schemas_and_prompts(self):
        for cameras in ([], ["front", "front"], ["missing"]):
            with self.assertRaises(ValueError):
                schema(self.corpus, cameras, 1)
        for prompts in ({"23": "lift"}, dict(PROMPTS, extra="x"), dict(PROMPTS, **{"49": "  "}), ""):
            with self.assertRaises(ValueError):
                labels(self.corpus.meta, prompts)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"23":"lift","23":"lower"}', object_pairs_hook=_unique)
        for result in (torch.ones(1, 1, 2), torch.full((1, 2, 2), float("nan"))):
            with self.assertRaisesRegex(ValueError, "finite predictions"):
                decode(result, schema(self.corpus, None, 2), 1)

    def test_freeze_base_and_preserve_initial_projection(self):
        model = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.Linear(4, 2))
        original = {k: p.detach().clone() for k, p in model.named_parameters()}
        x = torch.randn(3, 5)
        before = model(x).detach()
        params = inject(model, ("0",), 2, 4)
        self.assertEqual(set(params), {"0.down", "0.up"})
        self.assertTrue(torch.equal(model(x), before))
        trainer = torch.optim.SGD(params.values(), lr=0.01)
        model(x).sum().backward()
        trainer.step()
        self.assertFalse(torch.equal(model(x), before))
        for name, value in original.items():
            self.assertTrue(torch.equal(model.state_dict()[name], value))
            self.assertFalse(model.get_parameter(name).requires_grad)
        with self.assertRaisesRegex(ValueError, "distinct"):
            inject(model, ("1", "1"), 1, 1)

    def test_reproducible_factors_and_schema_boundaries(self):
        report = self.fit(validation_limit=1)
        other = self.fit(self.adapter.with_name("repeat"), validation_limit=1)
        self.assertEqual(report, other)
        self.assertEqual(report["before"]["windows"], 1)
        self.assertEqual(report["after"]["available"], 2)
        policy = load_policy(self.adapter)
        self.assertEqual(replay(policy, self.data), replay(load_policy(self.adapter), self.data))
        self.assertEqual(replay(policy, self.data)["episode_id"], 71)
        with self.assertRaisesRegex(ValueError, "MuJoCo"):
            grasp_trials(policy, "hold")
        with self.assertRaisesRegex(ValueError, "validation episode"):
            replay(policy, self.data, frame=3)
        with self.assertRaises(FileExistsError):
            self.fit()
        modified = self.data.with_name("different")
        self.corpus.val_images[0, 0, 0, 0] = 9
        write_corpus(self.corpus, modified)
        with self.assertRaisesRegex(ValueError, "validation corpus"):
            replay(policy, modified)
        self.assertFalse(set(policy.report) & {"source", "trust_remote_code"})
        with np.load(self.adapter / "adapter.npz", allow_pickle=False) as arrays:
            self.assertEqual(set(arrays.files), {"readout.down", "readout.up"})
        report["schema"]["cameras"].reverse()
        (self.adapter / "adapter.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "changed"):
            load_policy(self.adapter)

    def test_weights_and_processor_bytes_are_bound(self):
        self.fit()
        np.savez(self.adapter / "adapter.npz", bad=np.ones(1))
        with self.assertRaisesRegex(ValueError, "changed"):
            load_policy(self.adapter)
        weights = self.adapter / "model.safetensors"
        weights.write_bytes(b"first")
        path = self.adapter / "vlm"
        path.mkdir()
        tokens = path / "tokenizer.json"
        tokens.write_text("one")
        digest = fingerprint("smolvla", self.adapter)
        tokens.write_text("two")
        self.assertNotEqual(digest, fingerprint("smolvla", self.adapter))
        tokens.write_text("one")
        weights.write_bytes(b"other")
        self.assertNotEqual(digest, fingerprint("smolvla", self.adapter))

    def test_paired_replay_and_output_protection(self):
        from argparse import Namespace
        from unittest.mock import patch
        from robodatakit.vla_cli import dispatch

        self.fit()
        policy = load_policy(self.adapter)
        with patch.object(policy.backend, "predict", side_effect=lambda _: torch.rand(1, 2, 2)):
            a = replay(policy, self.data)
            b = replay(policy, self.data, instruction="change only the text")
            self.assertEqual(a["chunk"], b["chunk"])
        with self.assertRaisesRegex(ValueError, "outside the base"):
            dispatch(Namespace(command="vla-grasp", source=self.data, output=self.data / "result.json"))

    def test_mismatched_simulator_is_rejected_before_training(self):
        self.corpus.meta.update(kind="grasp", scene="different")
        with self.assertRaisesRegex(ValueError, "scene"):
            schema(self.corpus, None, 1)
