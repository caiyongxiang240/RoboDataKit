"""Convert demonstrations through one action-indexed model and verify the reopened output."""

import json
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .conversion_events import compare_events
from .conversion_model import EPS, MissingSample, align, validate
from .reports import report_paths

COMMANDS = ("convert", "verify-conversion")
FORMATS = ("lerobot", "hdf5", "rlds", "rosbag2")


def _format(path):
    if path.is_file():
        return "rosbag2" if path.suffix.lower() in (".mcap", ".db3") else "hdf5"
    markers = {"meta/info.json": "lerobot", "metadata.yaml": "rosbag2", "dataset_info.json": "rlds"}
    found = [fmt for marker, fmt in markers.items() if (path / marker).is_file()]
    if len(found) != 1:
        raise ValueError(
            "expected one LeRobot root, prepared TFDS version directory or rosbag2 directory"
        )
    return found[0]


def _read(path, mapping=None, diagnostics=None):
    if isinstance(mapping, (str, Path)):
        mapping = json.loads(Path(mapping).read_text(encoding="utf-8"))
        if not isinstance(mapping, dict):
            raise ValueError("expected a JSON object for the mapping")
    fmt = _format(path)
    if fmt == "lerobot":
        if mapping is not None:
            raise ValueError("LeRobot inputs use their own metadata")
        from .convert_lerobot import read_lerobot

        return read_lerobot(path)
    if fmt == "rosbag2":
        from .convert_rosbag import read_rosbag

        return read_rosbag(path, mapping=mapping, diagnostics=diagnostics)
    if fmt == "rlds":
        from .convert_rlds import read_rlds

        return read_rlds(path, mapping=mapping, diagnostics=diagnostics)
    from .convert_hdf5 import read_hdf5

    return read_hdf5(path, mapping)


def _write(path, fmt, data):
    if fmt == "lerobot":
        from .convert_lerobot import write_lerobot as writer

        path.mkdir()
    elif fmt == "hdf5":
        from .convert_hdf5 import write_hdf5 as writer
    elif fmt == "rosbag2":
        from .convert_rosbag import write_rosbag as writer
    else:
        from .convert_rlds import write_rlds as writer
    writer(path, data)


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
    checked = finals = 0
    for i, (a, b) in enumerate(zip(expected.episodes, actual.episodes)):
        label = f"episode {i}"
        if a.source_episode != b.source_episode or a.cameras.keys() != b.cameras.keys():
            raise ValueError(f"{label}: source episode or cameras changed")
        for key in ("source_frame", "task_index", "action", "state", "time", "state_time"):
            _equal_array(
                getattr(a, key), getattr(b, key), f"{label} {key}", clock=key in ("time", "state_time")
            )
        compare_events(a.events, b.events, label)
        if "final" in a.events:
            finals += len(a.cameras)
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
    return dict(report, verified=True, images_checked=checked, final_images_checked=finals)


def _new_output(source, path):
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"output already exists: {path}")
    path = path.resolve()
    if path.is_relative_to(source) or not path.parent.is_dir():
        raise ValueError("choose a new output outside the source in an existing directory")
    return path


def _run(source, target, to, mapping, alignment, max_skew_ms, diagnostics):
    source = Path(source).resolve(strict=True)
    if to is not None:
        target = _new_output(source, Path(target))
    src = _format(source)
    diagnostics.update(source_format=src, unmapped_topics=[], unmapped_fields=[], missing_samples=[])
    if to is None:
        target = Path(target).resolve(strict=True)
        if source.samefile(target):
            raise ValueError("choose distinct source and target paths")
        dst = _format(target)
        if dst == "lerobot":
            from .convert_lerobot import META

            if not (target / META).is_file():
                raise ValueError("expected a LeRobot conversion with its acquisition metadata")
    else:
        dst = to
        if dst not in FORMATS or dst == src:
            raise ValueError("choose a different supported destination format")
        if dst == "hdf5" and target.suffix.lower() in (".db3", ".mcap"):
            raise ValueError("choose an HDF5 file name outside the ROS storage extensions")
    diagnostics["target_format"] = dst
    data, report = align(_read(source, mapping, diagnostics), alignment, max_skew_ms)
    report.update(diagnostics)
    if dst == "rlds":
        report["placeholder_final_episodes"] = [
            i for i, ep in enumerate(data.episodes) if "final" not in ep.events
        ]
    if dst == "rosbag2":
        report["synthetic_record_clock_episodes"] = [
            i for i, ep in enumerate(data.episodes) if "messages" not in ep.events
        ]
    if to is None:
        return _compare(data, _read(target), report)
    with TemporaryDirectory(prefix=".robodatakit-convert-", dir=target.parent) as folder:
        payload = Path(folder) / target.name
        _write(payload, dst, data)
        result = _compare(data, _read(payload), report)
        payload.rename(_new_output(source, target))
    return result


def verify_conversion(source, target, *, mapping=None, alignment="causal", max_skew_ms=None):
    """Reconstruct expected observations from the source. Never realign the target."""
    return _run(source, target, None, mapping, alignment, max_skew_ms, {})


def convert(source, output, *, to, mapping=None, alignment="causal", max_skew_ms=None):
    """Publish a new export only after independently decoding its stored records."""
    if to not in FORMATS:
        raise ValueError("unknown output format")
    return _run(source, output, to, mapping, alignment, max_skew_ms, {})


def register(commands):
    p = commands.add_parser(
        "convert", help="Convert demonstrations and verify every selected observation"
    )
    p.add_argument("--to", choices=FORMATS, required=True)
    p.add_argument("--output", type=Path, required=True, help="New HDF5 file or output directory")
    v = commands.add_parser(
        "verify-conversion", help="Reopen a conversion and check every selected sample"
    )
    for parser in (p, v):
        parser.add_argument(
            "source",
            type=Path,
            help="HDF5 file, LeRobot root, TFDS version directory or rosbag2 recording",
        )
        parser.add_argument(
            "--mapping", type=Path, help="JSON field mapping for external HDF5, RLDS or rosbag2"
        )
        parser.add_argument("--alignment", choices=("causal", "nearest"), default="causal")
        parser.add_argument(
            "--max-skew-ms", type=float, help="Maximum offset in ms (default: half a control period)"
        )
        parser.add_argument("--report", type=Path, help="New JSON report outside both datasets")
    v.add_argument(
        "target",
        type=Path,
        help="Existing HDF5 file, LeRobot root, TFDS version directory or rosbag2 recording",
    )


def _report(path, report):
    if path is not None:
        with path.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")


def dispatch(args):
    writing = args.command == "convert"
    target = args.output if writing else args.target
    if args.report is not None:
        for path in (args.source, target):
            report_paths(path, args.report, None)
    diagnostics = {}
    try:
        report = _run(
            args.source,
            target,
            args.to if writing else None,
            args.mapping,
            args.alignment,
            args.max_skew_ms,
            diagnostics,
        )
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, OverflowError) as exc:
        if isinstance(exc, MissingSample):
            diagnostics["missing_samples"] = [exc.issue]
        _report(args.report, dict(diagnostics, verified=False, error=str(exc)))
        raise
    _report(args.report, report)
    for key in ("unmapped_topics", "unmapped_fields"):
        if report.get(key):
            print(f"{key}={json.dumps(report[key], ensure_ascii=False)}")
    for key in ("placeholder_final_episodes", "synthetic_record_clock_episodes"):
        if report.get(key):
            print(f"{key}={len(report[key])}")
    print(
        f"VERIFIED  episodes={report['episodes']}  frames={report['frames']}  "
        f"images={report['images_checked']}  alignment={report['alignment']}"
    )
    return 0
