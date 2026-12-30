"""Fit detection errors on TUD-Campus and test the frozen model on TUD-Stadtmitte."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from robodatakit.fidelity_detector import Detector, IOU, SCORE, _residual, fit
from robodatakit.perception_camera import SSDLite, WEIGHTS_SHA256, detect_sequence
from robodatakit.perception_metrics import evaluate_frames

if __package__:
    from .camera_lab import DATA, images, parse_boxes
else:
    from camera_lab import DATA, images, parse_boxes

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "camera-detection.json"
WIDTH, HEIGHT = 640, 480
SEEDS = tuple(range(32))


def resample(frames):
    """At 15 Hz take the most recent complete 25 Hz exposure. Preserve empty frames."""
    return [dict(frames[i * 25 // 15], frame=i) for i in range((len(frames) * 15 + 24) // 25)]


def _recording(directory, detector, record):
    name = record["sequence"]
    counts = record["summary"]
    with ZipFile(directory / "MOT15Labels.zip") as archive:
        text = archive.read(f"MOT15Labels/train/{name}/gt/gt.txt").decode()
    truth = parse_boxes(text, counts["frames"], WIDTH, HEIGHT)
    frames, _ = detect_sequence(detector, images(directory / f"{name}-raw.mp4"), truth, sequence=name)
    result = evaluate_frames(frames, score_threshold=SCORE, iou_threshold=IOU)["summary"]
    if any(result[k] != counts[k] for k in ("tp", "fp", "fn")):
        raise ValueError(f"unexpected detection counts on {name}")
    return resample(frames)


def _samples(frames):
    """Measure a miss pair only when the annotation spans both consecutive frames."""
    report = evaluate_frames(frames, score_threshold=SCORE, iou_threshold=IOU)
    missed, extra, overlap, horizontal, vertical, repeat, age = [], [], [], [], [], [], []
    previous = {}
    for frame, row in zip(frames, report["frames"]):
        extra.append(row["fp"])
        for m in row["matches"]:
            box = frame["truth"][m["truth"]]["box"]
            proposal = frame["predictions"][m["prediction"]]
            dx, dy, *_ = _residual(box, proposal)
            horizontal.append(abs(dx) * 100)
            vertical.append(abs(dy) * 100)
            overlap.append(m["iou"])
        current = {}
        for i, t in enumerate(frame["truth"]):
            key = t["id"]
            miss = i in row["unmatched_truth"]
            missed.append(100 * miss)
            if key in previous:
                repeat.append(100 * int(miss and previous[key] > 0))
            current[key] = previous.get(key, 0) + 1 if miss else 0
            age.append(current[key])
        previous = current
    return {
        ("Missed people", "%"): missed,
        ("Extra boxes", "boxes/frame"): extra,
        ("Consecutive misses", "%"): repeat,
        ("Current miss streak", "frames"): age,
        ("Horizontal error", "% width"): horizontal,
        ("Vertical error", "% height"): vertical,
        ("Box overlap", "IoU"): overlap,
    }


def wasserstein(a, b):
    """Integrate the absolute difference between two one-dimensional empirical CDFs."""
    x, y = np.sort(a), np.sort(b)
    if not x.size or not y.size:
        raise ValueError("each empirical distribution requires observations")
    grid = np.unique(np.concatenate((x, y)))
    delta = (
        np.searchsorted(x, grid[:-1], side="right") / x.size
        - np.searchsorted(y, grid[:-1], side="right") / y.size
    )
    return float(np.sum(np.diff(grid) * np.abs(delta)))


def compare(frames, model, *, seeds=SEEDS):
    """Replay held-out geometry through the same proposal sampler as the moving camera."""
    if not frames:
        raise ValueError("expected a nonempty evaluation recording")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("use distinct simulation seeds")
    if any(f["sequence"] != frames[0]["sequence"] or f["frame"] != i for i, f in enumerate(frames)):
        raise ValueError("expected consecutive frames from one evaluation recording")
    real = _samples(frames)
    if not all(real.values()):
        raise ValueError("evaluation needs matched boxes and adjacent annotations")
    simulated = {"ideal": {}, "independent": {}, "simulated": {}}
    for name, group in simulated.items():
        for seed in seeds[:1] if name == "ideal" else seeds:
            detector = Detector(model, seed, independent=name == "independent")
            generated = []
            for f in frames:
                # Strip annotation identifiers and order. The held-out track labels enter
                # only the evaluator. This recording has no privileged enrollment frame.
                boxes = sorted(tuple(t["box"]) for t in f["truth"])
                if name == "ideal":
                    predictions = [dict(box=b, score=1.0) for b in boxes]
                else:
                    predictions, _ = detector._sample(f["frame"], boxes, WIDTH, HEIGHT)
                generated.append(dict(f, predictions=predictions))
            for key, values in _samples(generated).items():
                group.setdefault(key, []).extend(values)
    rows = []
    distances = []
    for key, values in real.items():
        row = dict(metric=key[0], unit=key[1], observed=round(float(np.mean(values)), 6))
        distance = dict(metric=key[0], unit=key[1])
        for name, group in simulated.items():
            row[name] = round(float(np.mean(group[key])), 6)
            distance[name] = round(wasserstein(values, group[key]), 6)
        rows.append(row)
        distances.append(distance)
    return dict(
        sequence=frames[0]["sequence"],
        frames=len(frames),
        seeds=list(seeds),
        boxes=sum(len(f["truth"]) for f in frames),
        rows=rows,
        distances=distances,
    )


def run(directory, weights):
    import torch

    source = REFERENCE.read_bytes()
    reference = json.loads(source)
    for name, expected in DATA.items():
        if sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the camera reference")
    calibration = reference["calibration"]
    evaluation = reference["evaluation"]
    if (calibration["sequence"], evaluation["sequence"]) != ("TUD-Campus", "TUD-Stadtmitte"):
        raise ValueError("unexpected detector calibration and evaluation split")
    torch.set_num_threads(1)
    detector = SSDLite(weights)
    model, counts = fit(_recording(directory, detector, calibration))
    validation = compare(_recording(directory, detector, evaluation), model)
    return dict(
        format="robodatakit.fidelity.camera/1",
        source=REFERENCE.name,
        reference_sha256=sha256(source).hexdigest(),
        input_sha256=dict(DATA),
        weights_sha256=WEIGHTS_SHA256,
        source_hz=25,
        score_threshold=SCORE,
        iou_threshold=IOU,
        calibration=dict(sequence=calibration["sequence"], **counts),
        model=model,
        evaluation=validation,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory with MOT15Labels.zip and both recordings"
    )
    parser.add_argument("--weights", type=Path, required=True, help="SSDLite320 checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New detector report")
    args = parser.parse_args()
    result = run(args.directory, args.weights)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["evaluation"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
