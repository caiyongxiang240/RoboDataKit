"""Convert demonstrations through one action-indexed model and verify the reopened output."""

import json
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .conversion_model import EPS, align, validate
from .reports import report_paths

COMMANDS = ("convert", "verify-conversion")


def _read(path, mapping=None):
    if path.is_dir():
        if mapping is not None:
            raise ValueError("only external HDF5 inputs accept a mapping")
        from .convert_lerobot import read_lerobot

        return read_lerobot(path)
    from .convert_hdf5 import read_hdf5

    if isinstance(mapping, (str, Path)):
        mapping = json.loads(Path(mapping).read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise ValueError("expected a JSON object for the mapping")
    return read_hdf5(path, mapping)


def _equal_array(a, b, label, *, clock=False):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{label}: shape or dtype changed")
    diff = np.abs(a - b) > EPS if clock else a != b
    if diff.any():
        frame = np.flatnonzero(diff.reshape(len(a), -1).any(axis=1))[0]
        raise ValueError(f"{label}: mismatch at frame {frame}")


def _compare(expected, actual, report):
    """The source is aligned. The output must match as stored, without another selection."""
    validate(actual)
    if expected.meta != actual.meta or len(expected.episodes) != len(actual.episodes):
        raise ValueError("dataset metadata or episode count changed")
    checked = 0
    for i, (a, b) in enumerate(zip(expected.episodes, actual.episodes)):
        label = f"episode {i}"
        if a.source_episode != b.source_episode or a.cameras.keys() != b.cameras.keys():
            raise ValueError(f"{label}: source episode or cameras changed")
        for key in ("source_frame", "task_index", "action", "state", "time", "state_time"):
            _equal_array(
                getattr(a, key), getattr(b, key), f"{label} {key}", clock=key in ("time", "state_time")
            )
        for key, cam in a.cameras.items():
            target = b.cameras[key]
            if cam.shape != target.shape:
                raise ValueError(f"{label} {key}: changed image dimensions")
            pairs = zip_longest(cam.frames(), target.frames())
            for j, (left, right) in enumerate(pairs):
                name = f"{label} {key} frame {j}"
                if left is None or right is None:
                    raise ValueError(f"{name}: image count mismatch")
                if not np.isfinite(right[0]) or abs(left[0] - right[0]) > EPS:
                    raise ValueError(f"{name}: camera timestamp mismatch")
                if left[1].dtype != right[1].dtype or not np.array_equal(left[1], right[1]):
                    raise ValueError(f"{name}: RGB mismatch")
                checked += 1
    return dict(report, verified=True, images_checked=checked)


def verify_conversion(source, target, *, mapping=None, alignment="causal", max_skew_ms=None):
    """Rebuild the expected observations from the source and compare a separate export."""
    source, target = Path(source).resolve(strict=True), Path(target).resolve(strict=True)
    if source.samefile(target):
        raise ValueError("choose distinct source and target paths")
    if target.is_dir():
        from .convert_lerobot import META

        if not (target / META).is_file():
            raise ValueError("expected a LeRobot conversion with its acquisition metadata")
    expected, report = align(_read(source, mapping), alignment, max_skew_ms)
    return _compare(expected, _read(target), report)


def _new_output(source, path):
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"output already exists: {path}")
    path = path.resolve()
    if path.is_relative_to(source) or not path.parent.is_dir():
        raise ValueError("choose a new output outside the source in an existing directory")
    return path


def convert(source, output, *, to, mapping=None, alignment="causal", max_skew_ms=None):
    """Write under the destination parent and publish only after read-back verification."""
    source = Path(source).resolve(strict=True)
    output = _new_output(source, Path(output))
    if to != ("hdf5" if source.is_dir() else "lerobot"):
        raise ValueError("convert expects HDF5 to LeRobot or LeRobot to HDF5")
    data, report = align(_read(source, mapping), alignment, max_skew_ms)
    with TemporaryDirectory(prefix=".robodatakit-convert-", dir=output.parent) as folder:
        payload = Path(folder) / "payload"
        if to == "lerobot":
            from .convert_lerobot import write_lerobot

            payload.mkdir()
            write_lerobot(payload, data)
        else:
            from .convert_hdf5 import write_hdf5

            write_hdf5(payload, data)
        result = _compare(data, _read(payload), report)
        payload.rename(_new_output(source, output))
    return result


def register(commands):
    p = commands.add_parser("convert", help="Convert between HDF5 and LeRobot v3 and verify the result")
    p.add_argument("--to", choices=("hdf5", "lerobot"), required=True)
    p.add_argument("--output", type=Path, required=True, help="New HDF5 file or LeRobot directory")
    v = commands.add_parser(
        "verify-conversion", help="Reopen a conversion and check every selected sample"
    )
    for parser in (p, v):
        parser.add_argument("source", type=Path, help="HDF5 file or LeRobot directory")
        parser.add_argument("--mapping", type=Path, help="Field mapping JSON for external HDF5")
        parser.add_argument("--alignment", choices=("causal", "nearest"), default="causal")
        parser.add_argument(
            "--max-skew-ms", type=float, help="Maximum offset in ms (default: half a control period)"
        )
        parser.add_argument("--report", type=Path, help="New JSON report outside both datasets")
    v.add_argument("target", type=Path, help="Existing HDF5 file or LeRobot directory")


def dispatch(args):
    writing = args.command == "convert"
    target = args.output if writing else args.target
    if args.report is not None:
        for path in (args.source, target):
            report_paths(path, args.report, None)
    opts = dict(mapping=args.mapping, alignment=args.alignment, max_skew_ms=args.max_skew_ms)
    if writing:
        report = convert(args.source, target, to=args.to, **opts)
    else:
        report = verify_conversion(args.source, target, **opts)
    if args.report is not None:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    print(
        f"VERIFIED  episodes={report['episodes']}  frames={report['frames']}  "
        f"images={report['images_checked']}  alignment={report['alignment']}"
    )
    return 0
