"""Rebuild a four-route subset of the asynchronous study and a separate visual control."""

import argparse
from itertools import product
import json
from pathlib import Path

from robodatakit.clean_tables import save_json
from robodatakit.failure_study import PATTERNS
from robodatakit.scenario import Scenario
from robodatakit.scenario_async import run_latency
from robodatakit.scenario_faults import inject_outages
from robodatakit.scenario_timing import Timing
from robodatakit.trajectory_dataset import build_trajectories
from robodatakit.trajectory_render import gesture_probe

HERE = Path(__file__).parent
ROUTES = [(2.8, -1.4), (3.2, 0.7), (3.2, -2.0), (3.6, 1.4)]
PROFILES = ("Baseline", "Inference 100 ms", "Command 100 ms", "Mixed pipeline")


def make_plan(root):
    study = json.loads((HERE / "failure_plan.json").read_text(encoding="utf-8"))
    profiles = json.loads((HERE / "latency_profiles.json").read_text(encoding="utf-8"))
    profiles = {"Baseline": {}, **profiles}
    routes = list(product(study["distances_m"], study["lateral_m"]))
    center = study["focus"][2]
    burst = [center + offset for offset in PATTERNS["burst"]]
    sources = []
    (root / "traces").mkdir()
    for route, control, outage in product(ROUTES, ("fixed", "pursuit"), (False, True)):
        base = Scenario(distance=route[0], lateral=route[1])
        scene = inject_outages(base, burst if outage else [], study["sensor"])
        name = f"s{routes.index(route) + 1:02d}" + (f"-f{center}" if outage else "")
        suffix = "burst" if outage else "clean"
        for profile in PROFILES:
            timing = Timing(**profiles[profile])
            trace = run_latency(scene, timing, controller=control)
            number = list(profiles).index(profile)
            path = f"traces/p{number:02d}-{name}-{control}-{suffix}.json"
            (root / path).write_text(
                json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
            )
            sources.append(dict(trace=path))
    save_json(root / "plan.json", dict(sources=sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    root.mkdir()
    make_plan(root)
    # Reserve the 3.6 m path. Neither training distance reaches its starting position.
    summary = build_trajectories(root / "plan.json", root / "dataset", seed=24)
    if summary["matching_validation_histories"]:
        raise ValueError("the held-out route shares observation histories with training")
    # A replay digest binds the local floating-point trace. Compare portable counts across hosts.
    version = summary.pop("version")
    summary["gesture"] = gesture_probe(root / "gesture")
    save_json(root / "summary.json", summary)
    print(json.dumps(dict(version=version, **summary), indent=2))


if __name__ == "__main__":
    main()
