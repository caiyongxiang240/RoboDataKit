"""Content-addressed S3 transfers and conditional publication of dataset metadata."""

from contextlib import closing
import json
from pathlib import Path
import re
from shutil import copyfileobj
import stat
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import BadZipFile, ZIP_STORED, ZipFile, ZipInfo

from .batch_store import SHA, _encode, _files, fingerprint


def transient(exc):
    """Identify retryable S3 transport failures without retrying invalid data or permissions."""
    try:
        from botocore import exceptions as errors
    except ImportError:
        return False

    if isinstance(exc, errors.ClientError):
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = exc.response.get("Error", {}).get("Code")
        return status in (408, 429, 500, 502, 503, 504) or code in (
            "RequestTimeout",
            "SlowDown",
            "Throttling",
            "ThrottlingException",
        )
    return isinstance(
        exc,
        (
            errors.ConnectTimeoutError,
            errors.EndpointConnectionError,
            errors.ConnectionClosedError,
            errors.ReadTimeoutError,
            errors.IncompleteReadError,
            errors.ResponseStreamingError,
        ),
    )


def _relative(name):
    if (
        not isinstance(name, str)
        or any(c in name for c in ("\\", "\x00", ":"))
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise ValueError("expected a relative path without traversal or empty components")
    return name


def _blob(expected):
    if (
        not isinstance(expected, dict)
        or not isinstance(expected.get("sha256"), str)
        or not SHA.fullmatch(expected["sha256"])
        or type(expected.get("bytes")) is not int
        or expected["bytes"] < 0
    ):
        raise ValueError("invalid S3 object fingerprint")
    return "blobs/" + expected["sha256"]


def _pack(path, stream):
    # Fixed timestamps and a common root make the archive independent of the machine and source name.
    with ZipFile(stream, "w") as archive:
        for file in _files(path):
            name = "data" if file == path else "data/" + _relative(file.relative_to(path).as_posix())
            with file.open("rb") as src, archive.open(ZipInfo(name), "w", force_zip64=True) as dest:
                copyfileobj(src, dest, 1 << 20)


def _unpack(stream, root, expected):
    """Reconstruct regular files under a private directory, then check the original tree digest."""
    target = root / "data"
    remaining = expected["bytes"]
    try:
        with ZipFile(stream) as archive:
            if not archive.infolist():
                target.mkdir()
            for member in archive.infolist():
                name = _relative(member.orig_filename)
                remaining -= member.file_size
                if (
                    not (name == "data" or name.startswith("data/"))
                    or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG)
                    or member.compress_type != ZIP_STORED
                    or member.compress_size != member.file_size
                    or member.flag_bits & 1
                    or remaining < 0
                ):
                    raise ValueError("invalid S3 archive member")
                output = root / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, output.open("xb") as dest:
                    copyfileobj(src, dest, 1 << 20)
    except (
        BadZipFile,
        NotImplementedError,
        FileExistsError,
        NotADirectoryError,
        IsADirectoryError,
    ) as exc:
        raise ValueError("invalid S3 archive") from exc
    if remaining or fingerprint(target) != expected:
        raise ValueError("S3 object fingerprint mismatch")
    return target


class S3Store:
    """Use one bucket prefix. Each process obtains its own client through the AWS credential chain."""

    def __init__(self, uri, *, attempts=3):
        pattern = r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/([^?#\s]+?)/?"
        match = re.fullmatch(pattern, uri) if isinstance(uri, str) else None
        if not match or ".." in match[1] or re.fullmatch(r"\d+(?:\.\d+){3}", match[1]):
            raise ValueError("use s3://bucket/nonempty-prefix without credentials or query parameters")
        self.bucket, self.prefix = match[1], _relative(match[2])
        self.uri = f"s3://{self.bucket}/{self.prefix}"

        import boto3
        from botocore.config import Config

        self.client = boto3.client(
            "s3", config=Config(retries={"mode": "standard", "total_max_attempts": attempts})
        )

    def _key(self, key):
        return self.prefix + "/" + _relative(key)

    def _get(self, key):
        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._key(key))
        except self.client.exceptions.NoSuchKey as exc:
            raise FileNotFoundError(key) from exc

    def read_json(self, key, *, tolerate_damage=False):
        """Read the value and its opaque entity tag in the same request."""
        result = self._get(key)
        with closing(result["Body"]) as body:
            try:
                value = json.loads(body.read())
            except (UnicodeDecodeError, json.JSONDecodeError):
                if not tolerate_damage:
                    raise
                value = None
            return value, result["ETag"]

    def get_json(self, key):
        return self.read_json(key)[0]

    def put_json(self, key, value, **conditions):
        self.client.put_object(
            Bucket=self.bucket,
            Key=self._key(key),
            Body=_encode(value),
            ContentType="application/json",
            **conditions,
        )

    def put_once(self, key, value):
        """Create immutable metadata, or confirm that another writer stored the identical value."""
        self.compare_and_set(key, value, None)

    def compare_and_set(self, key, value, etag):
        """Update a pointer only if the previous value still matches the observed entity tag."""
        from botocore.exceptions import ClientError

        condition = {"IfNoneMatch": "*"} if etag is None else {"IfMatch": etag}
        try:
            self.put_json(key, value, **condition)
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] not in (409, 412):
                raise
            # A timed-out write may already have committed.
            if _encode(self.get_json(key)) != _encode(value):
                raise ValueError(f"conflicting S3 write to {key}") from exc

    def upload(self, path, expected):
        """Reuse an intact object or supply a verified replacement in a single managed transfer."""
        from boto3.s3.transfer import TransferConfig

        key = _blob(expected)
        path = Path(path)
        with TemporaryFile() as stream:
            _pack(path, stream)
            with TemporaryDirectory() as tmp:
                _unpack(stream, Path(tmp), expected)
            try:
                self.verify(expected)
                return
            except (FileNotFoundError, ValueError):
                pass
            stream.seek(0)
            config = TransferConfig(
                multipart_threshold=8 << 20,
                multipart_chunksize=8 << 20,
                use_threads=False,
                preferred_transfer_client="classic",
            )
            self.client.upload_fileobj(stream, self.bucket, self._key(key), Config=config)

    def download(self, expected, path):
        """Expose a verified file or directory at a fresh local path."""
        key = _blob(expected)
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp, TemporaryFile() as stream:
            with closing(self._get(key)["Body"]) as body:
                copyfileobj(body, stream, 1 << 20)
            _unpack(stream, Path(tmp), expected).rename(path)

    def verify(self, expected):
        with TemporaryDirectory() as tmp:
            self.download(expected, Path(tmp) / "verified")
