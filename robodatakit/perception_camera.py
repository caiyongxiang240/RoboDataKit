"""Run a local person detector on RGB frames before joining independent box annotations."""

from hashlib import sha256
from io import BytesIO
from itertools import zip_longest
from math import ceil
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .perception_metrics import evaluate_frames

WEIGHTS = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def _check_rgb(rgb):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape) == 0
    ):
        raise ValueError("expected a nonempty H × W × 3 uint8 RGB image")


class SSDLite:
    """Load one pinned TorchVision COCO checkpoint locally and infer on the CPU."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != WEIGHTS_SHA256:
            raise ValueError("expected TorchVision SSDLite320 MobileNetV3 Large COCO_V1 weights")
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.person = weights.meta["categories"].index("person")
        self.model = ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=len(weights.meta["categories"])
        )
        self.model.load_state_dict(torch.load(BytesIO(raw), map_location="cpu", weights_only=True))
        self.model.eval()

    def __call__(self, rgb):
        import torch

        _check_rgb(rgb)
        with torch.inference_mode():
            image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
            result = self.model([image])[0]
            keep = result["labels"] == self.person
            boxes = result["boxes"][keep].tolist()
            scores = result["scores"][keep].tolist()
        return [dict(box=b, score=s) for b, s in zip(boxes, scores) if b[0] < b[2] and b[1] < b[3]]


def detect_sequence(detector, images, annotations, *, sequence, warmup=5):
    """Time RGB inference, then attach box labels by position, including fully empty frames."""
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    rows, samples = [], []
    for i, (image, truth) in enumerate(zip_longest(images, annotations)):
        if image is None or not isinstance(truth, list):
            raise ValueError("expected one annotation list per RGB frame")
        _check_rgb(image)
        if i == 0:
            for _ in range(warmup):
                detector(image)
        start = perf_counter_ns()
        predictions = detector(image)
        samples.append((perf_counter_ns() - start) / 1e6)
        rows.append(dict(sequence=sequence, frame=i, truth=truth, predictions=predictions))
    if not rows:
        raise ValueError("expected at least one annotated frame")
    samples.sort()
    return rows, dict(
        warmup=warmup,
        samples=len(samples),
        p50_ms=samples[ceil(0.5 * len(samples)) - 1],
        p95_ms=samples[ceil(0.95 * len(samples)) - 1],
    )


def choose_threshold(calibration):
    """Maximize box F1 over nine fixed cutoffs. Resolve ties toward higher confidence."""
    points = []
    for i in range(1, 10):
        threshold = i / 10
        result = evaluate_frames(calibration, score_threshold=threshold)["summary"]
        tp, fp, fn = (result[key] for key in ("tp", "fp", "fn"))
        if tp + fn == 0:
            raise ValueError("calibration requires annotated people")
        points.append(dict(threshold=threshold, tp=tp, fp=fp, fn=fn, f1=2 * tp / (2 * tp + fp + fn)))
    return max(points, key=lambda p: (p["f1"], p["threshold"]))["threshold"], points


def calibration_counts(calibration, threshold):
    """Count consecutive outcomes only while the same annotated person remains present."""
    report = evaluate_frames(calibration, score_threshold=threshold)
    outcomes = {}
    for source, result in zip(calibration, report["frames"]):
        missing = set(result["unmatched_truth"])
        for index, target in enumerate(source["truth"]):
            key = (source["sequence"], target["id"], source["frame"])
            outcomes[key] = "miss" if index in missing else "hit"
    transitions = dict(hit_hit=0, hit_miss=0, miss_hit=0, miss_miss=0)
    for (sequence, identity, frame), current in outcomes.items():
        previous = outcomes.get((sequence, identity, frame - 1))
        if previous is not None:
            transitions[f"{previous}_{current}"] += 1
    return dict(summary=report["summary"], transitions=transitions)
