"""Score saved detections, run a local camera model or reproduce a paired simulation."""

import json
from pathlib import Path

COMMANDS = ("perception-score", "perception-camera", "perception-study")


def register(commands):
    score = commands.add_parser("perception-score", help="Match predictions to annotated frames")
    score.add_argument("frames", type=Path, help="JSON array of frames with truth and predictions")
    camera = commands.add_parser(
        "perception-camera", help="Evaluate a local SSDLite model on a labeled video"
    )
    camera.add_argument("video", type=Path)
    camera.add_argument(
        "--labels", type=Path, required=True, help="One JSON list of people per decoded image"
    )
    camera.add_argument(
        "--weights", type=Path, required=True, help="Local SSDLite320 COCO_V1 checkpoint"
    )
    lab = commands.add_parser(
        "perception-study", help="Fit an RGB detector and compare matched closed-loop runs"
    )
    lab.add_argument("dataset", type=Path, help="Verified v2.5 trajectory export")
    lab.add_argument(
        "--calibration", type=Path, help="Camera benchmark with measured timing and miss transitions"
    )
    lab.add_argument("--delays-ms", type=int, nargs="+", help="Inference delays including zero")
    lab.add_argument(
        "--seeds", type=int, nargs="+", default=[26, 27, 28, 29], help="Paired miss process seeds"
    )
    for command in (score, camera, lab):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--score-threshold", type=float, default=0.5)
        command.add_argument("--iou-threshold", type=float, default=0.5)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _video(path):
    import av

    with path.open("rb") as stream, av.open(stream) as src:
        if len(src.streams.video) != 1:
            raise ValueError("expected one camera stream")
        for frame in src.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def dispatch(args):
    from .perception_metrics import evaluate_frames

    options = dict(score_threshold=args.score_threshold, iou_threshold=args.iou_threshold)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"output already exists: {args.output}")
    if args.command == "perception-study":
        from .perception_study import study

        summary = study(
            args.dataset,
            args.output,
            delays=args.delays_ms,
            seeds=args.seeds,
            calibration=_read(args.calibration) if args.calibration else None,
            **options,
        )
    else:
        details = {}
        if args.command == "perception-camera":
            from .perception_camera import SSDLite, WEIGHTS_SHA256, detect_sequence

            labels = _read(args.labels)
            if not isinstance(labels, list):
                raise ValueError("expected a JSON array of per-frame labels")
            frames, timing = detect_sequence(
                SSDLite(args.weights), _video(args.video), labels, sequence=args.video.stem
            )
            details = dict(timing=timing, weights_sha256=WEIGHTS_SHA256, observations=frames)
        else:
            frames = _read(args.frames)
        scores = evaluate_frames(frames, **options)
        summary = scores["summary"]
        content = json.dumps(dict(**options, **scores, **details), indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0
