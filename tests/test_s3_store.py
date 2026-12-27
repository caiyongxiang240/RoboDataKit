"""Exercise S3 object integrity and optimistic concurrency without AWS credentials."""

from importlib.util import find_spec
from io import BytesIO
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from robodatakit.batch_store import fingerprint
from robodatakit.s3_store import S3Store, transient


class StoreURI(unittest.TestCase):
    def test_reject_invalid_uri_before_connecting(self):
        for uri in (
            42,
            "https://bucket/data",
            "s3://127.0.0.1/data",
            "s3://bucket",
            "s3://bucket/",
            "s3://bucket//other",
            "s3://bucket/data/../other",
            "s3://bucket/data?query=1",
            "s3://bucket/data#key",
            "s3://user:pass@bucket/data",
        ):
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                S3Store(uri)


@unittest.skipUnless(find_spec("moto") and find_spec("boto3"), "Requires Boto3 and Moto")
class S3Transfer(unittest.TestCase):
    def setUp(self):
        import boto3
        from moto import mock_aws

        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(AWS_DEFAULT_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true")
        for ctx in (
            patch.dict(os.environ, env, clear=True),
            patch.object(boto3, "DEFAULT_SESSION", None),
            mock_aws(),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.store = S3Store("s3://robot-fixtures/team/run/")
        self.addCleanup(self.store.client.close)
        self.store.client.create_bucket(Bucket=self.store.bucket)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_conditional_publication_and_idempotent_retry(self):
        store = self.store
        with self.assertRaises(FileNotFoundError):
            store.get_json("CURRENT")
        store.put_once("versions/a.json", {"version": "a"})
        store.put_once("versions/a.json", {"version": "a"})
        with self.assertRaises(ValueError):
            store.put_once("versions/a.json", {"version": "b"})
        store.compare_and_set("CURRENT", "a", None)
        selected, initial_tag = store.read_json("CURRENT")
        self.assertEqual(selected, "a")
        with self.assertRaises(ValueError):
            store.compare_and_set("CURRENT", "b", None)
        store.compare_and_set("CURRENT", "b", initial_tag)
        store.compare_and_set("CURRENT", "b", initial_tag)
        with self.assertRaises(ValueError):
            store.compare_and_set("CURRENT", "c", initial_tag)
        self.assertEqual(store.get_json("CURRENT"), "b")
        self.assertEqual(store.get_json("versions/a.json"), {"version": "a"})
        with self.assertRaises(ValueError):
            store.get_json("../other/CURRENT")

    def test_nested_files_and_single_file_round_trip(self):
        folder = self.root / "capture"
        (folder / "video").mkdir(parents=True)
        camera = folder / "video" / "side.mp4"
        camera.write_bytes(b"123")
        (folder / "metadata.json").write_bytes(b"{}")
        for source in (folder, camera):
            expected = fingerprint(source)
            self.store.upload(source, expected)
            with patch.object(self.store.client, "upload_fileobj") as put:
                self.store.upload(source, expected)
                put.assert_not_called()
            copy = self.root / "export" / source.name
            self.store.download(expected, copy)
            self.assertEqual(fingerprint(copy), expected)
            self.assertEqual(source.is_dir(), copy.is_dir())
            with self.assertRaises(FileExistsError):
                self.store.download(expected, copy)
        camera.write_bytes(b"456")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.store.upload(camera, expected)
        self.store.verify(expected)

    def test_multipart_transfer_uses_the_same_content_digest(self):
        recording = self.root / "episode.h5"
        with recording.open("wb") as file:
            file.truncate(9 << 20)
        expected = fingerprint(recording)
        client = self.store.client
        with patch.object(client, "upload_part", wraps=client.upload_part) as upload_part:
            self.store.upload(recording, expected)
            self.assertGreater(upload_part.call_count, 1)
        self.store.verify(expected)

    def replace(self, expected, payload):
        self.store.client.put_object(
            Bucket=self.store.bucket, Key="team/run/blobs/" + expected["sha256"], Body=payload
        )

    def test_damaged_blob_is_replaced_after_validation(self):
        path = self.root / "source"
        path.write_bytes(b"original")
        expected = fingerprint(path)
        with self.assertRaises(FileNotFoundError):
            self.store.verify(expected)
        self.replace(expected, b"not a zip archive")
        with self.assertRaises(ValueError):
            self.store.verify(expected)
        self.store.upload(path, expected)
        self.store.verify(expected)
        corrupt = BytesIO()
        with ZipFile(corrupt, "w") as archive:
            archive.writestr("data", b"tampered")
        self.replace(expected, corrupt.getvalue())
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.store.verify(expected)
        self.store.upload(path, expected)
        self.store.verify(expected)

    def test_reject_unsafe_members_before_materialization(self):
        source = self.root / "source"
        source.write_bytes(b"xyz")
        expected = fingerprint(source)
        link = ZipInfo("data/link")
        link.external_attr = stat.S_IFLNK << 16
        for name in ("data/../../escaped", "data/../bad", "/file", "data/..\\bad", link):
            payload = BytesIO()
            with ZipFile(payload, "w") as archive:
                archive.writestr(name, b"xyz")
            self.replace(expected, payload.getvalue())
            with self.assertRaises(ValueError):
                self.store.download(expected, self.root / "copy")
            self.assertEqual(list(self.root.iterdir()), [source])

    def test_transient_s3_errors(self):
        from botocore.exceptions import ClientError, ReadTimeoutError

        self.assertTrue(transient(ReadTimeoutError(endpoint_url="s3")))
        for code, status, retry in (
            ("SlowDown", 503, True),
            ("Throttling", 400, True),
            ("AccessDenied", 403, False),
            ("NoSuchKey", 404, False),
            ("PreconditionFailed", 412, False),
        ):
            response = dict(Error={"Code": code}, ResponseMetadata={"HTTPStatusCode": status})
            self.assertEqual(transient(ClientError(response, "GetObject")), retry)
