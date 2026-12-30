"""Run SSDLite on each camera exposure during a paired search with measured body motion."""

import argparse
from math import ceil
from pathlib import Path
from time import perf_counter_ns

from robodatakit import active_policy, fidelity_camera as camera, reid_analysis, reid_engine, reid_plan
from robodatakit.batch_store import digest
from robodatakit.fidelity_detector import SCORE, measure_box
from robodatakit.identity_scene import HEIGHT, WIDTH
from robodatakit.mining_runs import write
from robodatakit.perception_camera import SSDLite, WEIGHTS_SHA256

if __package__:
    from .fidelity_motion import MIX, window
else:
    from fidelity_motion import MIX, window


DESIGN = Path(__file__).with_name("reid.json")
CASES = (("crossing", "similar"), ("edge", "equal"))
CROP = (0.10, 0.20, 0.90, 0.52)


def torso(proposal):
    """Approximate the garment with a constant fraction of the predicted person box."""
    x, y, r, b = proposal["box"]
    w, h = r - x, b - y
    left = max(0, round(x + CROP[0] * w))
    top = max(0, round(y + CROP[1] * h))
    right = min(WIDTH, round(x + CROP[2] * w))
    bottom = min(HEIGHT, round(y + CROP[3] * h))
    if left < right and top < bottom:
        return dict(box=[left, top, right, bottom], score=proposal["score"])
    return None


class Live:
    """Share the reference box at enrollment and run fresh inference on all subsequent frames."""

    def __init__(self, network):
        self.network = network
        self.samples = []

    def step(self, index, enrollment, rgb, depth):
        if index == 0:
            return enrollment, dict(inputs=len(enrollment), invalid=0)
        start = perf_counter_ns()
        predictions = self.network(rgb)
        self.samples.append((perf_counter_ns() - start) / 1e6)
        candidates = [p for p in predictions if p["score"] >= SCORE]
        detections = []
        for p in candidates:
            box = torso(p)
            measurement = measure_box(box, rgb, depth) if box is not None else None
            if measurement is not None:
                detections.append(measurement)
        return sorted(detections, key=lambda p: p["box"]), dict(
            inputs=len(candidates), invalid=len(candidates) - len(detections)
        )


def _summary(run):
    scores = reid_analysis.measure(run)
    frames = run["frames"][1:]
    return dict(
        geometry=run["case"]["geometry"],
        future=run["future"],
        outcome=run["outcome"],
        clean=scores["clean"],
        wrong_intervals=scores["wrong_intervals"],
        queries=len(frames),
        proposals=sum(f["sensor"]["inputs"] for f in frames),
        detections=sum(len(f["candidates"]) for f in frames),
        accepted=sum(f["chosen"] is not None for f in frames),
        correct=sum(f["correct"] for f in frames),
        visible_after_hide=scores["visible"],
        detected_after_hide=scores["detected"],
        recovered_at=None
        if scores["recovery_frames"] is None
        else reid_plan.CLEAR + scores["recovery_frames"],
        accepted_after_hide=scores["accepted"],
        correct_after_hide=scores["correct"],
        approach_start=next(
            (
                i
                for i, f in enumerate(run["frames"])
                if i >= reid_plan.CLEAR and f["action"] == "approach"
            ),
            None,
        ),
        approach_intervals=sum(f["action"] == "approach" for f in run["frames"][reid_plan.CLEAR : -1]),
        recovery_frames=scores["recovery_frames"],
        switches=scores["identity_switches"],
        decisions=digest([[f["image"], f["chosen"], f["action"], f["turn"]] for f in frames]),
    )


def compare(angles, network):
    plan = reid_plan.load(DESIGN)
    design = plan["design"]
    setting = next(
        s
        for s in reid_plan.settings(design)
        if s["policy"] == "History" and s["arm"] == "Observe" and s["threshold"] == design["threshold"]
    )
    cases = [
        pair
        for pair in reid_plan.pairs(plan)
        if pair[0][0]["session"] == "foyer-a"
        and (pair[0][0]["geometry"], pair[0][0]["appearance"]) in CASES
    ]
    if len(cases) != 2:
        raise ValueError("expected the two released v3.5 pairs")
    samples = []
    rows = {}
    for method in ("Garment", "SSDLite"):
        rows[method] = []
        for pair in cases:
            trials = []
            for case, future in pair:
                detector = Live(network) if method == "SSDLite" else None
                optics = camera.Optics(case, future, angles)
                rig = camera.Camera(optics, {}, "Rigid", seed=0, detector=detector)
                _, policy = active_policy.build("History", plan["active"]["benchmark"]["policies"], 29)
                run = camera.simulate(rig, setting, policy)
                optics.expose.cache_clear()
                trials.append(run)
                rows[method].append(_summary(run))
                if detector is not None:
                    samples.extend(detector.samples)
            reid_engine.compare(*trials)
    return dict(
        protocol=digest(plan), setting=setting, checkpoint=29, session="foyer-a", results=rows
    ), samples


def run(path, weights):
    import torch

    angles, source = window(path, MIX, 0)
    torch.set_num_threads(1)
    network = SSDLite(weights)
    report, times = compare(angles, network)
    times.sort()
    timing = dict(
        samples=len(times),
        cpu_threads=1,
        p50_ms=times[ceil(len(times) * 0.5) - 1],
        p95_ms=times[ceil(len(times) * 0.95) - 1],
    )
    return dict(
        format="robodatakit.fidelity.live/1",
        source=source,
        weights_sha256=WEIGHTS_SHA256,
        score_threshold=SCORE,
        crop=list(CROP),
        **report,
    ), timing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, help="Path to EIL_Mix.txt")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", type=Path, help="Optional local inference timing report")
    args = parser.parse_args()
    result, profile = run(args.motion, args.weights)
    write(args.output, result)
    if args.timing:
        write(args.timing, profile)
