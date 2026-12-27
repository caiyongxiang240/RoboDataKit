"""Content-addressed conversion artifacts and immutable dataset manifests."""

from contextlib import contextmanager
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
from tempfile import NamedTemporaryFile

VERSION = "robodatakit.collection/1"
SHA = re.compile("[0-9a-f]{64}")


def _encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, obj):
    """Flush a complete sibling file, then replace the previous directory entry."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
        try:
            tmp.write(_encode(obj) + b"\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def _files(path):
    if path.is_symlink():
        raise ValueError(f"unsupported symbolic link in recording or output: {path.name}")
    if path.is_file():
        yield path
    elif path.is_dir():
        for child in sorted(path.iterdir()):
            yield from _files(child)
    else:
        raise ValueError(f"missing or unsupported input: {path.name}")


def fingerprint(path):
    """Bind each relative file name, byte count and content digest in a stable order."""
    h = hashlib.sha256()
    size = 0
    for file in _files(path):
        part = hashlib.sha256()
        length = 0
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                part.update(block)
                length += len(block)
        h.update(_encode([file.relative_to(path).as_posix(), length, part.hexdigest()]) + b"\n")
        size += length
    return {"sha256": h.hexdigest(), "bytes": size}


def recipe(options):
    # Fingerprint the conversion implementation and the shared data readers/writers.
    modules = {}
    for p in sorted(Path(__file__).parent.glob("*.py")):
        if p.stem.startswith(("conver", "clean", "batch", "audit", "replay", "trajectory")):
            modules[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    runtime = {
        "python": platform.python_version(),
        "system": platform.system(),
        "cpu": platform.machine(),
    }
    for package in (
        "av",
        "numpy",
        "h5py",
        "pandas",
        "pyarrow",
        "rosbags",
        "tensorflow",
        "tensorflow-datasets",
    ):
        try:
            runtime[package] = version(package)
        except PackageNotFoundError:
            runtime[package] = None
    return dict(options=options, implementation=digest(modules), runtime=runtime)


@contextmanager
def writer(store):
    """One coordinator per local store. The OS releases the lock if the process exits."""
    import fcntl

    store.mkdir(exist_ok=True, parents=True)
    marker = store / ".robodatakit-store"
    if not marker.exists() and any(store.iterdir()):
        raise ValueError("choose an empty directory or an existing RoboDataKit store")
    if marker.is_symlink():
        raise ValueError("invalid store lock")
    with marker.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another writer owns this store") from exc
        for name in ("objects", "cache", "versions", "runs", "staging"):
            folder = store / name
            if folder.is_symlink():
                raise ValueError("invalid store layout")
            folder.mkdir(exist_ok=True)
        yield


def payload(store, checksum, target):
    if not isinstance(checksum, str) or not SHA.fullmatch(checksum):
        raise ValueError("invalid artifact digest")
    return store / "objects" / checksum / ("data.h5" if target == "hdf5" else "data")


def intact(path, expected):
    try:
        return (
            not path.parent.parent.is_symlink()
            and not path.parent.is_symlink()
            and fingerprint(path) == expected
        )
    except (ValueError, FileNotFoundError, NotADirectoryError):
        return False


def cached(store, key, target):
    try:
        receipt = _read(store / "cache" / (key + ".json"))
        value = receipt["value"]
        if digest(value) != receipt["digest"] or value["key"] != key:
            return None
        artifact = value["artifact"]
        if intact(payload(store, artifact["sha256"], target), artifact):
            return value
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return None
    return None


def commit_object(store, folder, key, target, result):
    """Only a fully verified conversion can enter the cache."""
    from uuid import uuid4

    name = "data.h5" if target == "hdf5" else "data"
    artifact = fingerprint(folder / name)
    dest = payload(store, artifact["sha256"], target)
    if (dest.parent.exists() or dest.parent.is_symlink()) and not intact(dest, artifact):
        dest.parent.rename(store / "staging" / ("damaged-" + uuid4().hex))
    if not dest.parent.exists():
        try:
            folder.rename(dest.parent)
        except OSError:
            # Different sources can independently produce the same verified bytes.
            if not intact(dest, artifact):
                raise
    value = dict(
        key=key,
        artifact=artifact,
        episodes=result["episodes"],
        frames=result["frames"],
        images=result["images_checked"],
    )
    atomic_json(store / "cache" / (key + ".json"), dict(value=value, digest=digest(value)))
    return value


def publish(store, recipe, rows):
    manifest = dict(format=VERSION, recipe=recipe, recordings=rows)
    identity = digest(manifest)
    path = store / "versions" / (identity + ".json")
    if path.exists():
        if _read(path) != manifest:
            raise ValueError("existing version manifest has changed")
    else:
        atomic_json(path, manifest)
    atomic_json(store / "CURRENT", identity)
    return identity


def load_version(store, identity=None, *, verify=False):
    """Read a pinned snapshot independently of the input directory and the mutable cache."""
    store = Path(store)
    if identity is None:
        identity = _read(store / "CURRENT")
    if not isinstance(identity, str) or not SHA.fullmatch(identity):
        raise ValueError("expected a full dataset version ID")
    path = store / "versions" / (identity + ".json")
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("invalid version path")
    data = _read(path)
    if digest(data) != identity or data["format"] != VERSION:
        raise ValueError("version manifest mismatch")
    if verify:
        target = data["recipe"]["options"]["to"]
        for row in data["recordings"]:
            artifact = row["artifact"]
            if not intact(payload(store, artifact["sha256"], target), artifact):
                raise ValueError(f"artifact mismatch for {row['id']}")
    return dict(data, version=identity)


def diff_versions(store, before, after):
    a, b = (load_version(store, s) for s in (before, after))
    x, y = ({r["id"]: r for r in v["recordings"]} for v in (a, b))
    shared = x.keys() & y.keys()
    return dict(
        recipe_changed=a["recipe"] != b["recipe"],
        added=sorted(y.keys() - x.keys()),
        removed=sorted(x.keys() - y.keys()),
        changed=sorted(k for k in shared if x[k] != y[k]),
        unchanged=sum(x[k] == y[k] for k in shared),
    )


def select_version(store, identity):
    """Move only the current pointer after verifying every artifact in the requested version."""
    store = Path(store).resolve(strict=True)
    if not (store / ".robodatakit-store").is_file():
        raise ValueError("expected an existing store")
    with writer(store):
        load_version(store, identity, verify=True)
        atomic_json(store / "CURRENT", identity)
