"""Check stream identity, S3 publication order and shared disk cache behavior."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from robodatakit.batch_store import atomic_json, digest
from robodatakit.s3_store import S3Store
from robodatakit.stream_store import open_shard, publish_stream, read_manifest


def sign(data):
    return dict(data, id=digest({k: v for k, v in data.items() if k != "id"}))


def dataset(root, parts=(b"first", b"other", b"third")):
    folder = root / "shards"
    folder.mkdir()
    shards = []
    for index, part in enumerate(parts):
        key = hashlib.sha256(part).hexdigest()
        shards.append(dict(start=index, count=1, bytes=len(part), sha256=key))
        (folder / (key + ".tar")).write_bytes(part)
    data = sign(
        dict(
            format="robodatakit.stream/1",
            version="a" * 64,
            samples=len(parts),
            shard_size=1,
            shards=shards,
            schema={},
            stats={},
        )
    )
    atomic_json(root / "manifest.json", data)
    return data


class LocalShards(unittest.TestCase):
    def test_manifest_identity_and_ranges(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = dataset(root)
            self.assertEqual(read_manifest(root, data["id"]), data)
            with self.assertRaises(ValueError):
                read_manifest(root, "b" * 64)
            first, second, third = data["shards"]
            for invalid in (
                dict(data, version="c" * 64),
                sign(dict(data, samples=9)),
                sign(dict(data, shard_size=False)),
                sign(dict(data, shards=[first, dict(second, start=2), third])),
                sign(dict(data, shards=[first, dict(first, start=1), third])),
                sign(dict(data, shards=[first, second, dict(third, count=0)])),
                sign(dict(data, shards=[first, second, dict(third, bytes=-5)])),
            ):
                atomic_json(root / "manifest.json", invalid)
                with self.assertRaises(ValueError):
                    read_manifest(root)
        with self.assertRaisesRegex(ValueError, "explicit"):
            read_manifest("s3://robot-fixtures/training")

    def test_verify_local_bytes_before_exposure_and_reject_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = dataset(root)["shards"][0]
            path = root / "shards" / (shard["sha256"] + ".tar")
            with open_shard(root, shard) as (stream, status):
                self.assertEqual((stream.read(), status), (b"first", "local"))
            for bad in (dict(shard, sha256="../outside"), dict(shard, bytes=1), dict(shard, bytes=6)):
                with self.assertRaises(ValueError), open_shard(root, bad):
                    self.fail()
            path.write_bytes(b"wrong")
            with self.assertRaises(ValueError), open_shard(root, shard):
                self.fail()
            path.unlink()
            (root / "other").write_bytes(b"first")
            path.symlink_to(root / "other")
            with self.assertRaises(ValueError), open_shard(root, shard):
                self.fail()


@unittest.skipUnless(find_spec("boto3") and find_spec("moto"), "Requires Boto3 and Moto")
class RemoteShards(unittest.TestCase):
    def setUp(self):
        import boto3
        from moto import mock_aws

        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(AWS_DEFAULT_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true")
        for scope in (
            patch.dict(os.environ, env, clear=True),
            patch.object(boto3, "DEFAULT_SESSION", None),
            mock_aws(),
        ):
            scope.start()
            self.addCleanup(scope.stop)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cache = self.root / "cache"
        self.remote = S3Store("s3://robot-fixtures/training")
        self.addCleanup(self.remote.client.close)
        self.remote.client.create_bucket(Bucket=self.remote.bucket)
        self.uri = self.remote.uri

    def load(self, shard, capacity=10):
        with open_shard(self.uri, shard, cache=self.cache, cache_bytes=capacity) as (file, status):
            return file.read(), status

    def test_verify_before_publishing_and_repair_broken_objects(self):
        data = dataset(self.root)
        first = data["shards"][0]
        name = "shards/" + first["sha256"] + ".tar"
        path = self.root / name
        path.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            publish_stream(self.root, self.uri)
        with self.assertRaises(FileNotFoundError):
            read_manifest(self.uri, data["id"])
        path.write_bytes(b"first")
        self.assertEqual(publish_stream(self.root, self.uri), data["id"])
        self.assertEqual(read_manifest(self.uri, data["id"]), data)
        self.remote.put_json(name, "overwritten")
        with self.assertRaises(ValueError):
            self.load(first)
        self.assertEqual(list(self.cache.rglob("*.tar")), [])
        self.assertEqual(publish_stream(self.root, self.uri), data["id"])
        self.assertEqual(self.load(first, 4), (b"first", "bypass"))
        self.assertEqual(self.load(first, 0), (b"first", "bypass"))
        self.assertEqual(list(self.cache.rglob("*.tar")), [])

    def test_multipart_raw_tar_and_interrupted_download(self):
        part = b"z" * (9 << 20)
        shard = dataset(self.root, (part,))["shards"][0]
        publish_stream(self.root, self.uri)
        key = self.remote._key("shards/" + shard["sha256"] + ".tar")
        head = self.remote.client.head_object(Bucket=self.remote.bucket, Key=key)
        self.assertEqual(head["ContentLength"], len(part))
        self.assertTrue(head["ETag"].strip('"').endswith("-2"))
        folder = self.cache / ".robodatakit-stream-v1"
        folder.mkdir(parents=True)
        partial = folder / (shard["sha256"][:2] + ".partial")
        partial.write_bytes(b"unfinished")
        with open_shard(self.uri, shard, cache=self.cache, cache_bytes=len(part)) as (file, status):
            self.assertEqual(status, "miss")
            self.assertEqual(file.read(5), part[:5])
            self.assertFalse(partial.exists())

    def test_hit_rehash_and_least_recently_used_eviction(self):
        a, b, c = dataset(self.root)["shards"]
        publish_stream(self.root, self.uri)
        self.assertEqual(self.load(a), (b"first", "miss"))
        path = next(self.cache.rglob("*.tar"))
        unrelated = path.parent / "user.tar"
        unrelated.write_bytes(b"keep")
        self.assertEqual(self.load(b), (b"other", "miss"))
        # Give the second entry an older access time without waiting for the system clock.
        os.utime(path.with_name(b["sha256"] + ".tar"), (1, 1))
        self.assertEqual(self.load(a), (b"first", "hit"))
        self.assertEqual(self.load(c), (b"third", "miss"))
        self.assertTrue(path.exists())
        self.assertFalse(path.with_name(b["sha256"] + ".tar").exists())
        path.write_bytes(b"wrong")
        self.assertEqual(self.load(a), (b"first", "miss"))
        with open_shard(self.uri, a, cache=self.cache, cache_bytes=5) as (file, status):
            self.assertEqual(status, "hit")
            self.assertEqual(self.load(c, 5), (b"third", "miss"))
            self.assertFalse(path.exists())
            self.assertEqual(file.read(), b"first")
        self.assertEqual(unrelated.read_bytes(), b"keep")

    def test_concurrent_readers_share_a_single_download(self):
        shard = dataset(self.root)["shards"][0]
        publish_stream(self.root, self.uri)
        original = S3Store._get
        with patch.object(S3Store, "_get", autospec=True, side_effect=original) as get:
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(self.load, [shard] * 6))
            get.assert_called_once()
        self.assertEqual(results.count((b"first", "miss")), 1)
        self.assertEqual(results.count((b"first", "hit")), 5)

    def test_refuse_cache_symlinks(self):
        shard = dataset(self.root)["shards"][0]
        publish_stream(self.root, self.uri)
        self.cache.symlink_to(self.root / "shards")
        with self.assertRaises(ValueError):
            self.load(shard)
        self.cache.unlink()
        self.load(shard)
        path = next(self.cache.rglob("*.tar"))
        path.unlink()
        path.symlink_to(self.root / "manifest.json")
        with self.assertRaises(ValueError):
            self.load(shard)
        self.assertEqual(read_manifest(self.root)["samples"], 3)
