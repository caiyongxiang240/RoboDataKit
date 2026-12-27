"""Exercise publication, independent loading, parity gates and paired timing."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples.make_batch_demo import make_batch_demo
from robodatakit.batch import run_batch
from robodatakit.batch_store import atomic_json, digest
from robodatakit.cli import main
from robodatakit.deploy_benchmark import benchmark
from robodatakit.deploy_export import export_release, read_source, verify_release
from robodatakit.deployment import difference, load_release, probe
from robodatakit.stream_pack import pack_stream


class PolicyGates(unittest.TestCase):
    def test_absolute_and_relative_limits_apply_to_each_output_coordinate(self):
        expected = np.zeros((1, 4, 2), np.float32)
        expected[0, 0, 0] = 10
        spec = expected.dtype, expected.shape
        actual = expected.copy()
        actual[0, 0, 0] += 0.0009
        actual[0, 3, 1] = 0.000009
        difference(expected, actual, spec, "fp32", 0)
        actual[0, 3, 1] = 0.000011
        with self.assertRaisesRegex(ValueError, "decision 7, step 3, channel 1"):
            difference(expected, actual, spec, "fp32", 7)
        difference(expected, actual, spec, "fp16", 0)
        for invalid in (actual[0], actual.astype(np.float64), actual * np.nan):
            with self.assertRaises(ValueError):
                difference(expected, invalid, spec, "fp16", 0)

    def test_paths_and_unknown_backends_never_select_a_release(self):
        for version, backend in (("../secret", "onnx"), ("latest", "onnx"), ("0" * 64, "other")):
            with self.assertRaises(ValueError):
                load_release("unused", version, backend=backend)


@unittest.skipUnless(
    all(
        find_spec(k)
        for k in ("torch", "onnx", "onnxruntime", "webdataset", "av", "h5py", "PIL", "pandas")
    ),
    "Requires the deployment and conversion extras",
)
class PolicyRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from robodatakit.stream_train import train_stream

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        plan = make_batch_demo(cls.root / "input", count=2, frames=5)
        run_batch(plan, cls.root / "collection")
        cls.stream = cls.root / "stream"
        pack_stream(cls.root / "collection", cls.stream, shard_size=4, images=True)
        cls.source = cls.root / "training"
        train_stream(
            cls.stream, cls.source, batch_size=3, device="cpu", tracking=dict(experiment="reach")
        )
        cls.store = cls.root / "releases"
        cls.options = dict(source=cls.source, stream=cls.stream, samples=7)
        cls.manifest = export_release(store=cls.store, **cls.options)
        cls.version = cls.manifest["id"]

    def test_export_is_repeatable_and_cli_can_replay_a_longer_prefix(self):
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(
                main(
                    [
                        "deploy-export",
                        str(self.source),
                        "--store",
                        str(self.store),
                        "--stream",
                        str(self.stream),
                        "--samples",
                        "7",
                    ]
                ),
                0,
            )
        self.assertEqual(out.getvalue().strip(), self.version)
        self.assertEqual(self.manifest["backends"]["onnx"]["verification"]["decisions"], 7)
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(
                main(
                    [
                        "deploy-verify",
                        str(self.store),
                        "--version",
                        self.version,
                        "--source",
                        str(self.source),
                        "--stream",
                        str(self.stream),
                    ]
                ),
                0,
            )
        self.assertEqual(json.loads(out.getvalue())["verification"]["decisions"], 10)

    def test_tampering_is_rejected_before_executable_loading(self):
        for name in ("policy.onnx", "manifest.json"):
            store = self.root / name
            shutil.copytree(self.store, store)
            file = store / self.version / name
            if name == "manifest.json":
                atomic_json(file, dict(self.manifest, model="act"))
            else:
                file.write_bytes(file.read_bytes() + b"changed")
            with patch("robodatakit.deployment.OnnxRunner") as runner:
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    load_release(store, self.version)
                runner.assert_not_called()
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                export_release(store=store, **self.options)

    def test_schema_and_known_answer_checked_even_for_rehashed_manifest(self):
        for k, changes in enumerate(
            (
                dict(schema=dict(self.manifest["schema"], history=100)),
                dict(probe_action=(np.array(self.manifest["probe_action"]) + 1).tolist()),
            )
        ):
            manifest = dict(self.manifest, **changes)
            del manifest["id"]
            version = digest(manifest)
            folder = self.root / f"repacked-{k}" / version
            shutil.copytree(self.store / self.version, folder)
            atomic_json(folder / "manifest.json", dict(manifest, id=version))
            with self.assertRaisesRegex(ValueError, "schema|startup"):
                load_release(folder.parent, version)

    def test_no_fallback_and_no_partial_publication(self):
        with self.assertRaisesRegex(ValueError, "no tensorrt"):
            load_release(self.store, self.version, backend="tensorrt")
        store = self.root / "failed"
        with patch(
            "robodatakit.deploy_tensorrt.build_engine", side_effect=RuntimeError("compilation failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "compilation failed"):
                export_release(store=store, tensorrt="fp16", **self.options)
        with patch("robodatakit.deploy_export.compare", side_effect=ValueError("incorrect action")):
            with self.assertRaisesRegex(ValueError, "incorrect action"):
                export_release(store=store, **self.options)
        self.assertEqual(list(store.iterdir()), [])

    def test_legacy_run_retains_weights_but_has_a_distinct_identity(self):
        folder = self.root / "legacy"
        folder.mkdir()
        for file in ("latest.pt", "report.json"):
            shutil.copyfile(self.source / file, folder / file)
        _, identity = read_source(folder)
        self.assertIsNone(identity["run_id"])
        self.assertEqual(identity["weights_sha256"], self.manifest["weights_sha256"])
        with self.assertRaisesRegex(ValueError, "source differs"):
            verify_release(self.store, self.version, source=folder, stream=self.stream)
        (folder / "tracking.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            read_source(folder)
        with self.assertRaisesRegex(ValueError, "NUMBER"):
            read_source("models:/Reach/latest", self.root)

    @unittest.skipUnless(find_spec("mlflow"), "Requires local MLflow")
    def test_registered_policy_must_match_its_run_and_packaged_weights(self):
        from mlflow import MlflowClient
        import torch

        from robodatakit.stream_train import train_stream

        root = self.root / "registry"
        train_stream(
            self.stream,
            self.root / "tracked",
            batch_size=3,
            device="cpu",
            tracking=dict(experiment="reach", mlflow=str(root), model_name="Reach"),
        )
        source = "models:/Reach/1"
        _, identity = read_source(source, root)
        uri = f"sqlite:///{root / 'mlflow.db'}"
        client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        tag = "robodatakit.stream_id"
        client.set_model_version_tag("Reach", "1", tag, "0" * 64)
        with self.assertRaisesRegex(ValueError, "MLflow stream_id"):
            read_source(source, root)
        client.set_model_version_tag("Reach", "1", tag, identity["stream_id"])
        policy = next((root / "artifacts").rglob("policy.pt"))
        data = torch.load(policy, weights_only=True)
        next(iter(data["weights"].values())).zero_()
        torch.save(data, policy)
        with self.assertRaisesRegex(ValueError, "registered policy differs"):
            read_source(source, root)

    def test_inputs_are_checked_before_execution(self):
        release = load_release(self.store, self.version)
        sample = probe(self.manifest)
        for invalid in (
            dict(sample, state=np.full_like(sample["state"], np.inf)),
            dict(sample, extra=0),
            dict(sample, rgb=sample["rgb"].astype(np.float32)),
        ):
            with self.assertRaises(ValueError):
                release.predict(invalid)

    def test_benchmark_pairs_decisions_rotates_order_and_restores_threads(self):
        import torch

        original = torch.get_num_threads()
        report = benchmark(self.store, self.version, **self.options, warmup=1, iterations=9)
        self.assertEqual(torch.get_num_threads(), original)
        self.assertEqual(set(report["summary"]), {"pytorch", "onnx_unoptimized", "onnx"})
        self.assertEqual(len(report["trials"]), 27)
        for i in range(9):
            rows = report["trials"][i * 3 : i * 3 + 3]
            self.assertEqual({r["decision"] for r in rows}, {report["decisions"][i % 7]})
            self.assertEqual(rows[0]["backend"], list(report["summary"])[i % 3])
        for key, summary in report["summary"].items():
            times = [r["elapsed_ns"] for r in report["trials"] if r["backend"] == key]
            self.assertAlmostEqual(summary["p50_ms"], float(np.median(times)) / 1e6)
            self.assertAlmostEqual(summary["requests_per_second"], 9e9 / sum(times))
        with (
            patch("robodatakit.deploy_export.compare", side_effect=ValueError("parity failed")),
            patch("robodatakit.deploy_benchmark._measure") as timer,
        ):
            with self.assertRaisesRegex(ValueError, "parity failed"):
                benchmark(self.store, self.version, **self.options)
            timer.assert_not_called()
        self.assertEqual(torch.get_num_threads(), original)
