"""Check exported policies against the training implementation on identical raw inputs."""

from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from robodatakit.deploy_onnx import TorchRunner


@unittest.skipUnless(
    all(find_spec(pkg) for pkg in ("torch", "onnx", "onnxruntime")),
    "install the deployment dependencies to exercise ONNX inference",
)
class PolicyExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # With both extras on macOS, importing ONNX first can stall the later
        # TensorFlow dataset iterator. Keep this ordering confined to the test process.
        if sys.platform == "darwin" and find_spec("tensorflow") and find_spec("tensorflow_datasets"):
            from importlib import import_module

            import_module("tensorflow")

    def _case(self, model, rgb_shape):
        import torch

        from robodatakit.stream_train import StreamPolicy

        schema = dict(
            state_dim=3,
            history=4,
            action_dim=2,
            horizon=3,
            cameras=["top", "wrist"] if rgb_shape else [],
            rgb_shape=rgb_shape,
        )
        stats = dict(
            q_mean=[3.0, 0.5, -1.0], q_std=[0.5, 2.0, 3.0], u_mean=[0.5, -2.0], u_std=[2.0, 0.3]
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            policy = StreamPolicy(schema, model).eval()
        runner = TorchRunner(
            dict(schema=schema, config=dict(model=model), stats=stats, model=policy.state_dict())
        )
        return runner, policy, stats

    def test_policy_parity(self):
        import onnx
        import onnxruntime as ort
        import torch

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        for model in ("mlp", "transformer", "act", "diffusion"):
            for shape in ([], [2, 3, 33, 36]):
                with self.subTest(model=model, shape=shape), TemporaryDirectory() as folder:
                    runner, policy, stats = self._case(model, shape)
                    path = Path(folder, "policy.onnx")
                    runner.export(path)
                    graph = onnx.load(path).graph
                    self.assertFalse(any(n.op_type.startswith("Random") for n in graph.node))
                    if shape:
                        self.assertEqual([n.op_type for n in graph.node if "rgb" in n.input], ["Cast"])
                    self.assertEqual(list(Path(folder).iterdir()), [path])
                    session = ort.InferenceSession(
                        str(path), options, providers=["CPUExecutionProvider"]
                    )
                    self.assertEqual(session.get_outputs()[0].shape, [1, 3, 2])
                    for seed in (1, 2):
                        rng = np.random.default_rng(seed)
                        inputs = {"state": rng.normal(size=(1, 4, 3)).astype(np.float32)}
                        rgb = None
                        if shape:
                            inputs["rgb"] = rng.integers(0, 256, size=(1, *shape), dtype=np.uint8)
                            rgb = torch.from_numpy(inputs["rgb"])
                        state = (
                            torch.from_numpy(inputs["state"]) - torch.tensor(stats["q_mean"])
                        ) / torch.tensor(stats["q_std"])
                        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
                            torch.random.default_generator.manual_seed(seed)
                            if model == "diffusion":
                                inputs["noise"] = torch.randn(1, 3, 2).numpy()
                                torch.random.default_generator.manual_seed(seed)
                            predicted = policy.predict(state, rgb)
                            expected = (
                                predicted * torch.tensor(stats["u_std"]) + torch.tensor(stats["u_mean"])
                            ).numpy()
                        self.assertEqual([i.name for i in session.get_inputs()], list(inputs))
                        for field in session.get_inputs():
                            self.assertEqual(field.shape, list(inputs[field.name].shape))
                        np.testing.assert_allclose(runner.predict(inputs), expected, atol=1e-6)
                        actual = session.run(["action"], inputs)[0]
                        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    def test_invalid_checkpoint_and_inputs(self):
        runner, policy, stats = self._case("diffusion", [])
        checkpoint = dict(
            schema=runner.schema, config=dict(model="diffusion"), stats=stats, model=policy.state_dict()
        )
        with self.assertRaisesRegex(ValueError, "invalid scale"):
            TorchRunner(dict(checkpoint, stats=dict(stats, q_std=[1.0, 0.0, 1.0])))
        next(iter(checkpoint["model"].values())).fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            TorchRunner(checkpoint)
        state = np.zeros((1, 4, 3), np.float32)
        with self.assertRaisesRegex(ValueError, "expected inputs"):
            runner.predict(dict(state=state))
        for noise in (
            np.zeros((2, 3, 2), np.float32),
            np.zeros((1, 3, 2), np.float64),
            np.full((1, 3, 2), np.inf, np.float32),
        ):
            with self.assertRaisesRegex(ValueError, "noise"):
                runner.predict(dict(state=state, noise=noise))

    def test_failed_export_restores_attention(self):
        import torch

        runner, _, _ = self._case("act", [])
        enabled = torch.backends.mha.get_fastpath_enabled()
        with (
            TemporaryDirectory() as folder,
            patch("torch.onnx.export", side_effect=RuntimeError("trace failed")),
        ):
            path = Path(folder, "policy.onnx")
            with self.assertRaisesRegex(RuntimeError, "trace failed"):
                runner.export(path)
            self.assertEqual(torch.backends.mha.get_fastpath_enabled(), enabled)
            self.assertFalse(path.exists())
