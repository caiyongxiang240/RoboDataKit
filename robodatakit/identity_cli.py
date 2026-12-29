"""Run a tracker on local footage, score assigned IDs and replay target selection."""

from __future__ import annotations

import json
from pathlib import Path

from .audit import finite

COMMANDS = ("identity-track", "identity-score", "identity-study", "identity-verify")


def register(commands):
    track = commands.add_parser("identity-track", help="Track people in a constant-rate local video")
    track.add_argument("video", type=Path)
    track.add_argument("--weights", type=Path, required=True, help="Local v2.6 SSDLite checkpoint")
    track.add_argument("--labels", type=Path, help="Optional list of annotations per frame")
    track.add_argument("--method", choices=("motion", "appearance"), default="appearance")
    score = commands.add_parser(
        "identity-score", help="Locate switches and interruptions in annotated tracks"
    )
    score.add_argument("frames", type=Path)
    for cmd in (track, score):
        cmd.add_argument("--hz", type=float, required=True, help="Original frame rate")
        cmd.add_argument("--score-threshold", type=float, default=0.2)
    score.add_argument("--iou-threshold", type=float, default=0.5)
    lab = commands.add_parser(
        "identity-study", help="Compare three target selectors on paired crossings"
    )
    lab.add_argument("--delays-ms", nargs="+", type=int, default=[0, 32])
    for cmd in (track, score, lab):
        cmd.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("identity-verify", help="Recompute a compressed crossing trace")
    replay.add_argument("trace", type=Path)


def _images(path, hz):
    import av

    with path.open("rb") as stream, av.open(stream) as source:
        if len(source.streams.video) != 1:
            raise ValueError("expected one video stream")
        start = None
        for i, frame in enumerate(source.decode(video=0)):
            if frame.time is None:
                raise ValueError("expected video timestamps")
            if start is None:
                start = frame.time
            if abs((frame.time - start) * hz - i) > 0.1:
                raise ValueError("frame timestamps differ from the requested rate")
            yield frame.to_ndarray(format="rgb24")


def _track(args):
    from .identity_camera import track_sequence
    from .perception_camera import SSDLite
    from .perception_metrics import _objects

    model = SSDLite(args.weights)
    frames = [
        dict(sequence=args.video.stem, frame=i, predictions=result[args.method])
        for i, result in enumerate(
            track_sequence(
                model, _images(args.video, args.hz), hz=args.hz, score_threshold=args.score_threshold
            )
        )
    ]
    if not frames:
        raise ValueError("expected at least one video frame")
    if args.labels is not None:
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        if not isinstance(labels, list) or len(labels) != len(frames):
            raise ValueError("expected one annotation list per decoded image")
        for row, truth in zip(frames, labels):
            _objects(truth, predictions=False)
            row["truth"] = truth
    return frames


def dispatch(args):
    from .identity_camera import evaluate_tracks
    from .identity_study import study, verify

    if args.command == "identity-verify":
        result = verify(args.trace)
    elif args.command == "identity-study":
        result = study(args.output, delays=args.delays_ms)["methods"]
    else:
        if not finite(args.hz) or args.hz <= 0:
            raise ValueError("expected a positive frame rate")
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"output already exists: {args.output}")
        if args.command == "identity-track":
            record = _track(args)
            result = dict(
                method=args.method,
                frames=len(record),
                detections=sum(len(r["predictions"]) for r in record),
            )
        else:
            frames = json.loads(args.frames.read_text(encoding="utf-8"))
            record = evaluate_tracks(
                frames,
                hz=args.hz,
                score_threshold=args.score_threshold,
                iou_threshold=args.iou_threshold,
            )
            result = record["summary"]
        content = json.dumps(record, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
