"""Calibrate on TUD-Campus and score the frozen detector on TUD-Stadtmitte from MOT15."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from zipfile import ZipFile

from robodatakit.perception_camera import (
    SSDLite,
    WEIGHTS,
    WEIGHTS_SHA256,
    calibration_counts,
    choose_threshold,
    detect_sequence,
)
from robodatakit.perception_metrics import evaluate_frames

BASE = "https://motchallenge.net/"
DATA = {
    "MOT15Labels.zip": "b48ee31a720a3dae558df4303b82924bd862067138bc5376e1c86aadb82f782a",
    "TUD-Campus-raw.mp4": "95590324a7fcd27c6a5babf7e69f763be5709f788ac1a32c986a4431aee14eae",
    "TUD-Stadtmitte-raw.mp4": "057efff329eb73f3434649f9b21b37d0d3ca7de8f194524140161e2d13a6ae33",
}


def parse_boxes(text, count, width, height):
    """Convert MOT15 one-based top-left coordinates to clipped, zero-based image edges."""
    truth = [[] for _ in range(count)]
    for line in text.splitlines():
        frame, identity, left, top, w, h, marked, _, _, _ = line.split(",")
        i, x, y, w, h = int(frame) - 1, float(left) - 1, float(top) - 1, float(w), float(h)
        if not 0 <= i < count or marked != "1" or not all(map(isfinite, (x, y, w, h))):
            raise ValueError("invalid frame or unscored MOT15 annotation")
        box = [max(0, x), max(0, y), min(width, x + w), min(height, y + h)]
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("annotation lies outside the image")
        truth[i].append(dict(id=int(identity), box=box))
    return truth


def images(path):
    import av

    with av.open(str(path)) as src:
        for i, frame in enumerate(src.decode(video=0)):
            if (
                (frame.width, frame.height) != (640, 480)
                or frame.pts is None
                or frame.pts * frame.time_base * 25 != i
            ):
                raise ValueError("expected consecutive 640 × 480 frames at 25 Hz")
            yield frame.to_ndarray(format="rgb24")


def run(root, weights):
    import av
    import torch
    import torchvision

    sources = {}
    for name, checksum in DATA.items():
        if sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{name} differs from the MOT15 reference")
        folder = "data/" if name.endswith(".zip") else "sequenceVideos/"
        sources[name] = dict(url=BASE + folder + name, sha256=checksum)
    torch.set_num_threads(1)
    detector = SSDLite(weights)

    def observe(name, count):
        with ZipFile(root / "MOT15Labels.zip") as archive:
            text = archive.read(f"MOT15Labels/train/{name}/gt/gt.txt").decode()
        truth = parse_boxes(text, count, 640, 480)
        return detect_sequence(detector, images(root / f"{name}-raw.mp4"), truth, sequence=name)

    calibration, timing = observe("TUD-Campus", 71)
    threshold, grid = choose_threshold(calibration)
    counts = calibration_counts(calibration, threshold)
    held, held_timing = observe("TUD-Stadtmitte", 179)
    measured = evaluate_frames(held, score_threshold=threshold)["summary"]
    return dict(
        format="robodatakit.camera/1",
        source=BASE + "data/MOT15/",
        credits=[
            "TUD-Campus, Andriluka et al., CVPR 2008",
            "TUD-Stadtmitte, Andriluka et al., CVPR 2010",
        ],
        data_terms="CC BY-NC-SA 3.0. Original source conditions may also apply.",
        inputs=sources,
        detector=dict(name="SSDLite320 MobileNetV3 Large COCO_V1", url=WEIGHTS, sha256=WEIGHTS_SHA256),
        runtime=dict(
            system=platform.system(),
            architecture=platform.machine(),
            python=platform.python_version(),
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            av=av.__version__,
            cpu_threads=torch.get_num_threads(),
        ),
        iou_threshold=0.5,
        score_threshold=threshold,
        calibration=dict(
            sequence="TUD-Campus", hz=25, frames=len(calibration), grid=grid, timing=timing, **counts
        ),
        evaluation=dict(sequence="TUD-Stadtmitte", summary=measured, timing=held_timing),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="Local directory containing the two raw MP4 files and MOT15Labels.zip",
    )
    parser.add_argument(
        "--weights", type=Path, required=True, help="Local TorchVision SSDLite COCO_V1 checkpoint"
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    args = parser.parse_args()
    report = run(args.directory, args.weights)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["evaluation"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
