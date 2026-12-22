"""The probe tests are offline and require no pretrained model files."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Probes require PyTorch")

import torch
from examples import probe_backbones as probe


class ProbeBackbones(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((15, 2, 16, 16, 3), dtype=np.uint8)
        self.frames[:, 0, :, :, 0] = 255
        self.frames[:, 1, :, :, 1] = 255
        self.frames[::4, 1] = self.frames[::4, 0]
        self.corpus = SimpleNamespace(
            val_images=self.frames, digest="fixture", meta=dict(size=16, cameras=["a", "b"])
        )

    def test_checksum_rejection_precedes_loading(self):
        with TemporaryDirectory() as tmp, patch.object(probe, "build_encoder") as builder:
            truncated = Path(tmp) / "resnet18-f37072fd.pth"
            truncated.write_bytes(b"wrong content")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                probe.probe(self.corpus, truncated, truncated)
            builder.assert_not_called()

    def test_shared_frame_indices_and_matching_view_pairs(self):
        class Color(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("expected eval mode and no gradient tracking")
                return torch.nn.functional.pad(x[:, :, 0, 0].float(), (0, self.dim - 3))

        def builder(name, **kwargs):
            self.assertFalse(kwargs["rgb_skip"])
            return Color(probe.WEIGHTS[name][1])

        with (
            patch.object(probe, "build_encoder", side_effect=builder),
            patch.object(probe, "verify_weights", return_value="fixture"),
        ):
            report = probe.probe(self.corpus, "a", "b")
        self.assertEqual(report["frame_indices"], list(range(0, 15, 2)))
        self.assertEqual(report["encoder_input_shape"], [16, 3, 16, 16])
        self.assertEqual([r["output_dim"] for r in report["models"]], [512, 768])
        for row in report["models"]:
            self.assertEqual(row["cosine"], [1, 0] * 4)
            self.assertAlmostEqual(row["mean_cosine"], 0.5)
        json.dumps(report, allow_nan=False)

    def test_view_and_length_checks(self):
        self.corpus.val_images = self.frames[:7]
        with self.assertRaisesRegex(ValueError, "eight"):
            probe.probe(self.corpus, None, None)
        self.corpus.val_images = self.frames[:, :1]
        self.corpus.meta["cameras"] = ["single"]
        with self.assertRaisesRegex(ValueError, "two cameras"):
            probe.probe(self.corpus, None, None)
