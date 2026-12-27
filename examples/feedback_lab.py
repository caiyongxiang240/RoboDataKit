"""Follow a lighting change from a two-camera observation to a reviewed policy update."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
from urllib.request import build_opener, ProxyHandler

import numpy as np

from robodatakit.feedback import iterate, load_monitor
from robodatakit.feedback_capture import read_capture, review
from robodatakit.feedback_drift import build_profile
from robodatakit.feedback_metrics import Metrics


def observation(i, phase, *, bright=True):
    """Generate fresh sessions of the reaching task with a brighter side camera."""
    angle = i * np.pi / 3 + phase
    state = np.asarray([np.sin(angle), np.cos(angle)], dtype=np.float32)
    views = {}
    for axis, name in enumerate(("top", "side")):
        x = 27 + round(20 * float(state[axis]))
        frame = np.full((48, 64, 3), [18, 34, 54], dtype=np.uint8)
        frame[18:30, x : x + 8] = [63, 211, 180] if axis else [240, 96, 74]
        if name == "side" and bright:
            frame += 32
        views["observation.images." + name] = frame
    return state, views


def run_session(monitor, session):
    for i in range(13):
        state, views = observation(i, 0.4 + session * 0.1)
        stamp = (session + 1) * 10**10 + i * 100_000_000
        times = {name: stamp - 30_000_000 for name in views}
        prediction = monitor.observe(stamp, state, views, camera_stamps=times)
        if (prediction is None) != (i == 0):
            raise RuntimeError("expected exactly one history warmup per session")


def collect(store, version, root, metrics):
    inbox = root / "inbox"
    records = []
    for i, split in enumerate(("train", "train", "train", "validation", "validation", "reject")):
        with closing(
            load_monitor(
                store,
                version,
                root / "profile.json",
                inbox,
                session=f"new-reach-{i}",
                metrics=metrics,
                window=6,
                threshold=1.5,
                persistence=2,
                before=6,
                after=5,
            )
        ) as monitor:
            run_session(monitor, i)
            session = monitor.session
        captures = [
            p.parent.name
            for p in inbox.glob("*/event.json")
            if json.loads(p.read_text())["session"] == session
        ]
        (capture,) = captures
        event, data = read_capture(inbox, capture)
        if "brightness_0" not in event["drift"] or event["frames"] != 12 or event["trigger"] != 6:
            raise RuntimeError("expected one sustained side camera shift at the seventh prediction")
        decision = dict(capture=capture, reviewer="synthetic-reference", decision="reject")
        if split != "reject":
            # The generator supplies the commands independently of the policy's predictions.
            targets = data["state"][:, -1] + np.asarray([0.05, -0.01], dtype=np.float32)
            decision.update(
                decision="approve", split=split, stamps=data["stamps"].tolist(), action=targets.tolist()
            )
        receipt = review(inbox, decision)
        records.append(
            dict(
                capture=capture,
                session=session,
                review=receipt["id"],
                split=split,
                frames=event["frames"],
                trigger=event["trigger"],
                side_psi=event["scores"]["brightness_0"],
                top_psi=event["scores"]["brightness_1"],
            )
        )
    return records


def pilot(store, parent, child, root, metrics):
    profile = root / "profile.json"
    with closing(
        load_monitor(store, parent, profile, root / "pilot", session="pilot", metrics=metrics)
    ) as monitor:

        def pair():
            if monitor.observe(100_000_000, *observation(0, 1.2)) is not None:
                raise RuntimeError("history crossed an activation boundary")
            return monitor.observe(200_000_000, *observation(1, 1.2))

        original = pair()
        monitor.switch(child, root / "candidate/profile.json", expected_version=parent)
        candidate = pair()
        monitor.switch(parent, profile, expected_version=child)
        restored = pair()
        if (
            candidate["version"] != child
            or candidate["action"] == original["action"]
            or original != restored
            or restored["version"] != parent
        ):
            raise RuntimeError("release activation or rollback failed")
        return [original["version"], candidate["version"], restored["version"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.deployment / "results.json").read_text(encoding="utf-8"))["releases"][1]
    parent = source["id"]
    store = root / "releases"
    shutil.copytree(args.deployment / "releases" / parent, store / parent)
    stream = args.experiment / "train"
    profile = build_profile(store, parent, stream=stream, output=root / "profile.json")
    metrics = Metrics()
    server, thread = metrics.start(port=0)
    try:
        captures = collect(store, parent, root, metrics)
        opener = build_opener(ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{server.server_port}/metrics", timeout=5) as response:
            scrape = response.read()
        if b'robodatakit_drift_psi{channel="brightness_0"}' not in scrape:
            raise RuntimeError("missing side camera drift measurement")
        (root / "metrics.prom").write_bytes(scrape)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    result = iterate(
        store,
        parent,
        source=source["registry"]["uri"],
        stream=stream,
        mlflow=args.experiment / "mlflow",
        inbox=root / "inbox",
        output=root / "candidate",
        min_improvement=0.01,
    )
    if not result["accepted"]:
        raise RuntimeError("the candidate did not clear the validation margin")
    versions = pilot(store, parent, result["candidate"], root, metrics)
    adaptation = json.loads((root / "candidate/adaptation.json").read_text(encoding="utf-8"))
    counts = {
        name: metrics.registry.get_sample_value("robodatakit_" + name + "_total")
        for name in ("predictions", "release_changes")
    }
    counts["captures"] = metrics.registry.get_sample_value(
        "robodatakit_captures_total", {"reason": "drift"}
    )
    if counts != {"predictions": 75, "release_changes": 2, "captures": 6}:
        raise RuntimeError(f"unexpected measurements {counts}")
    summary = dict(
        format="robodatakit.feedback-lab/1",
        profile=profile["id"],
        reference_samples=profile["samples"],
        incidents=captures,
        metrics=counts,
        sessions=adaptation["sessions"],
        iteration=result,
        replay=len(adaptation["replay_indices"]),
        activations=versions,
        rollback_exact=True,
    )
    (root / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Verified six incidents, five reviewed corrections and one rejected clip.")
    print(
        f"Session mean absolute error changed from {result['parent_mae']:.6f} to {result['candidate_mae']:.6f} radians."
    )
    print("Verified the exported candidate and restored the original predictions.")


if __name__ == "__main__":
    main()
