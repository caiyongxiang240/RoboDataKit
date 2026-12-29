"""Compare identity assignments on the two recordings from the v2.6 camera study."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from robodatakit.identity_camera import HORIZON_S, METHODS, evaluate_tracks, track_sequence
from robodatakit.perception_camera import SSDLite, WEIGHTS_SHA256

if __package__:
    from .camera_lab import DATA, images, parse_boxes
else:
    from camera_lab import DATA, images, parse_boxes


REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "camera-detection.json"


def _paired_returns(events):
    def eligible(rows):
        return {
            (e["id"], e["previous_frame"], e["frame"]): e["correct"]
            for e in rows["returns"]
            if e["eligible"]
        }

    motion, appearance = (eligible(events[m]) for m in METHODS)
    if motion.keys() != appearance.keys():
        raise ValueError("the two methods must share the same detection gaps")
    return dict(
        both=sum(motion[k] and appearance[k] for k in motion),
        motion_only=sum(motion[k] and not appearance[k] for k in motion),
        appearance_only=sum(appearance[k] and not motion[k] for k in motion),
        neither=sum(not motion[k] and not appearance[k] for k in motion),
    )


def _measure(
    directory, detector, sequence, expected, hz, threshold, iou, include_events=False, *, hota=False
):
    views = images(directory / f"{sequence}-raw.mp4")
    predictions = list(track_sequence(detector, views, score_threshold=threshold, hz=hz))
    if len(predictions) != expected["frames"]:
        raise ValueError(f"unexpected frame count for {sequence}")

    # Only the evaluator opens the annotations. Both trackers have already finished.
    with ZipFile(directory / "MOT15Labels.zip") as archive:
        text = archive.read(f"MOT15Labels/train/{sequence}/gt/gt.txt").decode()
    truth = parse_boxes(text, len(predictions), 640, 480)
    results, events, metrics = {}, {}, {}
    for method in METHODS:
        frames = [
            dict(sequence=sequence, frame=i, truth=truth[i], predictions=row[method])
            for i, row in enumerate(predictions)
        ]
        scores = evaluate_tracks(frames, score_threshold=threshold, iou_threshold=iou, hz=hz)
        if hota:
            from robodatakit.reid_hota import evaluate_hota

            metrics[method] = evaluate_hota(frames, score_threshold=threshold)
        summary = scores["summary"]
        if any(summary[key] != expected[key] for key in ("tp", "fp", "fn")):
            raise ValueError(f"{sequence} detection counts differ from the v2.6 reference")
        results[method] = summary
        events[method] = dict(switches=scores["switches"], returns=scores["returns"])
    report = dict(sequence=sequence, methods=results, paired_returns=_paired_returns(events))
    if hota:
        report["hota"] = metrics
    if include_events:
        report["events"] = events
    return report


def run(directory, weights, *, include_events=False, hota=False):
    import torch

    raw = REFERENCE.read_bytes()
    source = json.loads(raw)
    for name, checksum in DATA.items():
        if sha256((directory / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{name} differs from the MOT15 reference")
    torch.set_num_threads(1)
    detector = SSDLite(weights)
    hz = source["calibration"]["hz"]
    threshold, iou = source["score_threshold"], source["iou_threshold"]
    report = dict(
        format="robodatakit.camera-tracking/1",
        detection_reference=REFERENCE.name,
        reference_sha256=sha256(raw).hexdigest(),
        weights_sha256=WEIGHTS_SHA256,
        hz=hz,
        horizon_s=HORIZON_S,
        score_threshold=threshold,
        iou_threshold=iou,
    )
    if hota:
        report["input_sha256"] = dict(DATA)
    for split in ("calibration", "evaluation"):
        record = source[split]
        report[split] = _measure(
            directory,
            detector,
            record["sequence"],
            record["summary"],
            hz,
            threshold,
            iou,
            include_events,
            hota=hota,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory with MOT15Labels.zip and the two videos")
    parser.add_argument("--weights", type=Path, required=True, help="Local SSDLite320 checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    parser.add_argument(
        "--include-events", action="store_true", help="Include individual identity switches and returns"
    )
    parser.add_argument(
        "--hota",
        action="store_true",
        help="Measure Higher Order Tracking Accuracy over 19 overlap thresholds",
    )
    args = parser.parse_args()
    report = run(args.directory, args.weights, include_events=args.include_events, hota=args.hota)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["evaluation"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
