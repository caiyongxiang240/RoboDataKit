"""Check WebDataset members against the original robot decisions and camera pixels."""

import hashlib
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples.make_batch_demo import make_batch_demo
from examples.make_demo import make_demo
from robodatakit import batch_store
from robodatakit.batch import run_batch
from robodatakit.stream_pack import pack_stream


@unittest.skipUnless(
    all(find_spec(p) for p in ("webdataset", "torch", "h5py", "pandas", "av", "PIL")),
    "Requires WebDataset, PyTorch and conversion dependencies",
)
class StreamPack(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store, self.folder = self.root / "store", self.root / "stream"

    def _decode(self, manifest):
        from webdataset.tariterators import group_by_keys, tar_file_expander

        for row in manifest["shards"]:
            path = self.folder / "shards" / (row["sha256"] + ".tar")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])
            self.assertEqual(path.stat().st_size, row["bytes"])
            with path.open("rb") as stream:
                files = tar_file_expander([dict(url=str(path), stream=stream)])
                for sample in group_by_keys(files):
                    arrays = {
                        key: np.load(BytesIO(value), allow_pickle=False)
                        for key, value in sample.items()
                        if key.endswith(".npy")
                    }
                    yield sample["__key__"], json.loads(sample["json"]), arrays

    def test_lerobot_pixels_masks_moments_and_deterministic_repack(self):
        import h5py

        plan = make_batch_demo(self.root / "input", count=2, frames=3)
        version = run_batch(plan, self.store)["version"]
        packed = pack_stream(self.store, self.folder, shard_size=4, images=True)
        self.assertEqual(packed["version"], version)
        self.assertEqual(packed["samples"], 6)
        self.assertEqual([(s["start"], s["count"]) for s in packed["shards"]], [(0, 4), (4, 2)])
        self.assertEqual(packed["schema"]["rgb_shape"], [2, 3, 48, 64])
        disk = json.loads((self.folder / "manifest.json").read_text())
        self.assertEqual(disk, packed)
        self.assertEqual(disk.pop("id"), batch_store.digest(disk))
        again = pack_stream(self.store, self.root / "again", shard_size=4, images=True)
        self.assertEqual(again, packed)
        decisions = list(self._decode(packed))
        states, commands = [], []
        for episode in range(2):
            label = f"arm-{episode:06d}"
            with h5py.File(plan.parent / (label + ".h5")) as f:
                states.append(f["q"][:])
                commands.append(f["u"][:])
                for t in range(3):
                    i = 3 * episode + t
                    key, info, data = decisions[i]
                    self.assertEqual(key, f"{i:012d}")
                    self.assertEqual(
                        info,
                        dict(
                            recording=label,
                            episode=0,
                            step=t,
                            source_episode=episode,
                            source_frame=t,
                            task="Move to the target",
                            time=f["time"][t],
                            state_time=f["time"][t],
                            camera_times=[f["side_time"][2 * t], f["top_time"][2 * t]],
                        ),
                    )
                    expected = np.stack([f[view][2 * t] for view in ("side", "top")])
                    np.testing.assert_array_equal(data["rgb.npy"], expected.transpose(0, 3, 1, 2))
                    np.testing.assert_array_equal(data["state.npy"], states[-1][[max(t - 1, 0), t]])
                    np.testing.assert_array_equal(data["valid.npy"], np.arange(4) < 3 - t)
                    np.testing.assert_array_equal(data["action.npy"][: 3 - t], commands[-1][t:])
                    np.testing.assert_array_equal(data["action.npy"][3 - t :], 0)
                    for field, dtype in (
                        ("state", "f4"),
                        ("action", "f4"),
                        ("valid", "?"),
                        ("rgb", "u1"),
                    ):
                        self.assertEqual(data[field + ".npy"].dtype, np.dtype(dtype))
        for name, arrays in (("q", states), ("u", commands)):
            values = np.concatenate(arrays).astype(np.float64)
            np.testing.assert_allclose(packed["stats"][name + "_mean"], values.mean(0), atol=1e-12)
            np.testing.assert_allclose(packed["stats"][name + "_std"], values.std(0))

    def test_native_hdf5_excludes_other_splits_and_scales_constant_axis(self):
        robot = self.root / "input/robot"
        make_demo(robot)
        info = robot / "meta/info.json"
        splits = {"validation": "0:1", "train": "1:2", "test": "2:3"}
        info.write_text(json.dumps(dict(json.loads(info.read_text()), splits=splits)))
        plan = robot.parent / "plan.json"
        plan.write_text(json.dumps(dict(to="hdf5", recordings=[dict(id="robot", source="robot")])))
        run_batch(plan, self.store)
        packed = pack_stream(self.store, self.folder, history=4, horizon=1)
        self.assertEqual(packed["samples"], 6)
        np.testing.assert_allclose(packed["stats"]["q_mean"], [0.25, 0.1])
        self.assertEqual(packed["stats"]["u_std"][1], 1.0)
        for _, meta, data in self._decode(packed):
            self.assertEqual(meta["episode"], 1)
            self.assertEqual(meta["camera_times"], [])
            self.assertNotIn("rgb.npy", data)
            self.assertEqual(data["state.npy"].shape, (4, 2))
            self.assertEqual(data["action.npy"].shape, (1, 2))
        with self.assertRaises(FileExistsError):
            pack_stream(self.store, self.folder)
        with self.assertRaisesRegex(ValueError, "camera"):
            pack_stream(self.store, self.root / "rgb", images=True)
        info.write_text(json.dumps(dict(json.loads(info.read_text()), splits={"test": "0:3"})))
        run_batch(plan, self.store)
        with self.assertRaisesRegex(ValueError, "no training decisions"):
            pack_stream(self.store, self.root / "empty")
        self.assertFalse((self.root / "empty").exists())

    def test_future_state_is_rejected_even_without_images(self):
        import h5py

        plan = make_batch_demo(self.root / "input", count=1, frames=3)
        plan.write_text(json.dumps(dict(json.loads(plan.read_text()), alignment="nearest")))
        mapping = plan.parent / "arm-000000.json"
        mapping.write_text(
            json.dumps(dict(json.loads(mapping.read_text()), state_timestamp="/state_time"))
        )
        with h5py.File(mapping.with_suffix(".h5"), "a") as f:
            f["state_time"] = f["time"][:] + 0.01
        run_batch(plan, self.store)
        with self.assertRaisesRegex(ValueError, "state at step 0"):
            pack_stream(self.store, self.folder)
        self.assertFalse(self.folder.exists())

    def test_future_images_fail_before_publication_and_older_version_is_readable(self):
        plan = make_batch_demo(self.root / "input", count=1, frames=3)
        previous = run_batch(plan, self.store)["version"]
        plan.write_text(json.dumps(dict(json.loads(plan.read_text()), alignment="nearest")))
        run_batch(plan, self.store)
        with self.assertRaisesRegex(ValueError, "decision time"):
            pack_stream(self.store, self.folder, images=True)
        self.assertFalse(self.folder.exists())
        packed = pack_stream(self.store, self.folder, version=previous, images=True)
        self.assertEqual(packed["version"], previous)

    def test_incompatible_or_corrupt_later_recording_leaves_no_shards(self):
        plan = make_batch_demo(self.root / "input", count=2, frames=3)
        mapping = plan.parent / "arm-000001.json"
        config = json.loads(mapping.read_text())
        config["state_names"].reverse()
        mapping.write_text(json.dumps(config))
        run_batch(plan, self.store)
        with self.assertRaisesRegex(ValueError, "schema"):
            pack_stream(self.store, self.folder, shard_size=1)
        self.assertFalse(self.folder.exists())
        artifact = batch_store.load_version(self.store)["recordings"][1]["artifact"]
        payload = batch_store.payload(self.store, artifact["sha256"], "lerobot")
        (payload / "meta/info.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "verification"):
            pack_stream(self.store, self.folder)
        self.assertFalse(self.folder.exists())

    @unittest.skipUnless(find_spec("moto") and find_spec("boto3"), "Requires Boto3 and Moto")
    def test_remote_collection_reproduces_local_shards(self):
        import boto3
        from moto import mock_aws

        from robodatakit.s3_store import S3Store

        plan = make_batch_demo(self.root / "input", count=2, frames=3)
        run_batch(plan, self.store)
        local = pack_stream(self.store, self.folder, images=True)
        manifest = batch_store.load_version(self.store)
        version = manifest.pop("version")
        uri = "s3://robot-fixtures/demo"
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(AWS_DEFAULT_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true")
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(boto3, "DEFAULT_SESSION", None),
            mock_aws(),
        ):
            remote = S3Store(uri)
            remote.client.create_bucket(Bucket=remote.bucket)
            for row in manifest["recordings"]:
                artifact = row["artifact"]
                remote.upload(batch_store.payload(self.store, artifact["sha256"], "lerobot"), artifact)
            remote.put_once(f"versions/{version}.json", manifest)
            remote.put_json("CURRENT", version)
            remote.client.close()
            self.assertEqual(pack_stream(uri, self.root / "remote", images=True), local)
