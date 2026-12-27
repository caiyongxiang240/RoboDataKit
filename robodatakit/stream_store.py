"""Pin WebDataset manifests and verify each raw TAR before exposing any of its samples."""

from contextlib import ExitStack, closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryFile

from .batch_store import SHA, digest
from .s3_store import S3Store


def validate_cache(cache):
    if cache is not None and "://" in str(cache):
        raise ValueError("choose a local directory for the shard cache")


def _identity(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("expected a full SHA-256 digest")
    return value


def _name(shard):
    if not isinstance(shard, dict) or type(shard.get("bytes")) is not int or shard["bytes"] < 1:
        raise ValueError("expected a positive shard size in bytes")
    return _identity(shard.get("sha256")) + ".tar"


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path.name}")
    return path


def read_manifest(root, stream_id=None):
    """Validate the ordered sample ranges and bind the caller to a single stream."""
    if stream_id is not None:
        _identity(stream_id)
    if str(root).startswith("s3://"):
        if stream_id is None:
            raise ValueError("an S3 stream requires an explicit stream ID")
        store = S3Store(root)
        with closing(store.client):
            data = store.get_json(f"manifests/{stream_id}.json")
    else:
        data = json.loads(_file(Path(root) / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != "robodatakit.stream/1":
        raise ValueError("invalid stream manifest format")
    observed = digest({k: v for k, v in data.items() if k != "id"})
    if observed != data.get("id") or (stream_id is not None and observed != stream_id):
        raise ValueError("stream manifest digest mismatch")
    _identity(data.get("version"))
    for key in ("samples", "shard_size"):
        if type(data.get(key)) is not int or data[key] < 1:
            raise ValueError(f"expected a positive integer for {key}")
    if not isinstance(data.get("shards"), list):
        raise ValueError("expected a list of shards")
    start, seen = 0, set()
    for shard in data["shards"]:
        name = _name(shard)
        count = shard.get("count")
        if name in seen or type(shard.get("start")) is not int or shard["start"] != start:
            raise ValueError("expected distinct shards with consecutive sample ranges")
        if type(count) is not int or not 1 <= count <= data["shard_size"]:
            raise ValueError("invalid shard sample count")
        start += count
        seen.add(name)
    if start != data["samples"]:
        raise ValueError("shard counts disagree with the manifest")
    return data


def _check(source, shard, destination=None):
    checksum = hashlib.sha256()
    length = 0
    for block in iter(lambda: source.read(1 << 20), b""):
        length += len(block)
        if length > shard["bytes"]:
            raise ValueError("shard exceeds the declared size")
        checksum.update(block)
        if destination is not None:
            destination.write(block)
    if length != shard["bytes"] or checksum.hexdigest() != shard["sha256"]:
        raise ValueError("shard size or digest mismatch")


def _download(store, shard, destination=None):
    result = store._get("shards/" + _name(shard))
    with closing(result["Body"]) as body:
        _check(body, shard, destination)


def publish_stream(root, store):
    """Upload verified TARs and publish the immutable manifest last."""
    from boto3.s3.transfer import TransferConfig

    if str(root).startswith("s3://"):
        raise ValueError("publish from a local stream directory")
    manifest = read_manifest(root)
    remote = S3Store(store)
    config = TransferConfig(
        multipart_threshold=8 << 20,
        multipart_chunksize=8 << 20,
        use_threads=False,
        preferred_transfer_client="classic",
    )
    with closing(remote.client):
        for shard in manifest["shards"]:
            with open_shard(root, shard) as (source, _):
                try:
                    _download(remote, shard)
                except (FileNotFoundError, ValueError):
                    key = remote._key("shards/" + _name(shard))
                    remote.client.upload_fileobj(source, remote.bucket, key, Config=config)
                    _download(remote, shard)
        remote.put_once(f"manifests/{manifest['id']}.json", manifest)
    return manifest["id"]


@contextmanager
def _lock(folder, key):
    import fcntl

    path = folder / (key + ".lock")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("invalid stream cache lock")
    with path.open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _evict(folder, budget, keep=None):
    """Hold the index lock only while inspecting or changing committed entries."""
    entries = []
    for path in folder.glob("*.tar"):
        if path != keep and SHA.fullmatch(path.stem):
            info = _file(path).stat()
            entries.append((info.st_mtime_ns, path, info.st_size))
    used = sum(size for _, _, size in entries)
    for _, path, size in sorted(entries):
        if used <= budget:
            break
        path.unlink()
        used -= size


def _fetch(root, shard, stream):
    store = S3Store(root)
    with closing(store.client):
        _download(store, shard, stream)
    stream.seek(0)


def _cached(root, shard, folder, budget, stack):
    name = _name(shard)
    path = folder / name
    # A fixed number of striped locks bounds the number of sidecar files.
    with _lock(folder, name[:2]):
        with _lock(folder, "index"):
            if path.is_symlink():
                raise ValueError("invalid stream cache entry")
            if path.exists():
                source = stack.enter_context(_file(path).open("rb"))
                os.utime(path, None)
                _evict(folder, budget - shard["bytes"], keep=path)
            else:
                source = None
        if source is not None:
            try:
                _check(source, shard)
            except ValueError:
                source.close()
                with _lock(folder, "index"):
                    path.unlink(missing_ok=True)
            else:
                source.seek(0)
                return source, "hit"
        # A killed writer leaves at most one partial file per stripe. The next
        # writer owns the same lock, so it can safely discard an unfinished transfer.
        staging = folder / (name[:2] + ".partial")
        if staging.exists() or staging.is_symlink():
            _file(staging).unlink()
        with staging.open("x+b") as tmp:
            try:
                _fetch(root, shard, tmp)
                os.fsync(tmp.fileno())
                with _lock(folder, "index"):
                    _evict(folder, budget - shard["bytes"])
                    staging.replace(path)
                    return stack.enter_context(path.open("rb")), "miss"
            finally:
                staging.unlink(missing_ok=True)


@contextmanager
def open_shard(root, shard, *, cache=None, cache_bytes=0):
    """Yield a seekable, verified stream and its cache outcome. Never hold locks across a yield."""
    validate_cache(cache)
    name = _name(shard)
    if type(cache_bytes) is not int or cache_bytes < 0:
        raise ValueError("expected a nonnegative cache capacity in bytes")
    if not str(root).startswith("s3://"):
        folder = Path(root) / "shards"
        if folder.is_symlink():
            raise ValueError("invalid local shard directory")
        with _file(folder / name).open("rb") as stream:
            _check(stream, shard)
            stream.seek(0)
            yield stream, "local"
    elif cache is None or cache_bytes < shard["bytes"]:
        with TemporaryFile() as stream:
            _fetch(root, shard, stream)
            yield stream, "bypass"
    else:
        folder = Path(cache) / ".robodatakit-stream-v1"
        if folder.is_symlink() or folder.parent.is_symlink():
            raise ValueError("invalid stream cache directory")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # POSIX keeps an open descriptor readable if another worker evicts its path.
        with ExitStack() as stack:
            yield _cached(root, shard, folder, cache_bytes, stack)
