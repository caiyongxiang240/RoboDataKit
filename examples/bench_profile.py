"""Measure CPU stages on fixed camera paths and then run the complete policy in the loop."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns

import numpy as np
import PIL

from robodatakit.batch_store import _encode, digest
from robodatakit.bench_engine import evaluate, execute, simulate, unpack
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.bench_sensor import Sensor
from robodatakit.identity_policy import Follower
from robodatakit.identity_scene import detect_people
from robodatakit.memory_replay import _landmarks, _resize
from robodatakit.mining_runs import publish, write
from robodatakit.mining_scene import restore
from robodatakit.scenario import SENSOR_HZ, SensorSample, Tracker, detect
from robodatakit.scenario_sensor import draw_view


def _measure(operation, repeats, duration, before=None):
    """Warm each operation once. Keep result checks outside the timing interval."""
    if before:
        before()
    operation()
    samples = []
    for i in range(repeats):
        if before:
            before()
        start = perf_counter_ns()
        result = operation()
        samples.append((perf_counter_ns() - start) / 1e9)
        if i + 1 != repeats:
            del result
    return result, dict(
        wall_s=samples, median_s=median(samples), realtime_factor=duration / median(samples)
    )


def _tracking(rig, packets):
    """Prepare detections once. Measure a fresh tracker on each pass."""
    if rig.crossing is not None:
        boxes = [detect_people(p.color, p.depth) for p in packets]
        reference = boxes[0][0 if rig.crossing.side == 1 else -1]["box"]

        def track():
            tracker = Follower(rig.follower.method)
            observations = []
            for i, row in enumerate(boxes):
                box = reference if i == 0 else None
                selection, _ = tracker.step(i / SENSOR_HZ, row, reference_box=box)
                observations.append(selection.observation)
            return observations

        return track

    inputs = []
    for p in packets:
        sample = SensorSample(p.index / SENSOR_HZ, p.color["pixels"], p.color["pan"], p.depth["depth"])
        visible, distance, bearing = detect(rig.rig.camera, sample)
        inputs.append((sample.time, sample.pixels, visible, sample.depth, distance, bearing))

    def track():
        tracker = Tracker(rig.tracker.miss_limit)
        return [tracker.observe(*args) for args in inputs]

    return track


class _TimedPolicy:
    def __init__(self, spec):
        self.model = restore(spec)
        self.samples = []

    def reset(self):
        self.model.reset()

    def predict(self, *args):
        start = perf_counter_ns()
        proposal = self.model.predict(*args)
        self.samples.append((perf_counter_ns() - start) / 1000)
        return proposal


def profile(job, repeats, recovery_s):
    """Measure distinct workloads. Fixed-path stages need synchronous cameras at 15 Hz."""
    rig = Sensor(job["world"], job.get("sensor", {}))
    run = execute(job)
    frames = run["frames"]
    duration = (len(frames) - 1) / SENSOR_HZ
    if duration <= 0:
        raise ValueError("the profile requires at least two frames")
    timings = {}

    def measure(name, operation, before=None):
        result, timings[name] = _measure(operation, repeats, duration, before)
        return result

    packets = measure("capture", lambda: [rig.capture(i, f["pose"]) for i, f in enumerate(frames)])
    observations = measure("track", _tracking(rig, packets))
    # Bypass the projection cache to measure drawing even when the robot remains stationary.
    views = measure(
        "render_policy_view",
        lambda: [_resize(p.color if rig.crossing else draw_view(p.color["pixels"])) for p in packets],
    )
    for frame, obs, view in zip(frames, observations, views):
        if (
            frame["state"] != obs.state().tolist()
            or frame["view_sha256"] != sha256(view.tobytes()).hexdigest()
        ):
            raise RuntimeError("fixed-pose replay differs from the live policy inputs")

    raw = simulate(job)
    trace = unpack(raw)
    encoded = measure("encode", lambda: gzip.compress(_encode(trace), compresslevel=2, mtime=0))
    if encoded != raw:
        raise RuntimeError("encoding differs from the trace format")
    if (
        measure("execute", lambda: execute(job)) != run
        or measure("simulate", lambda: simulate(job)) != raw
    ):
        raise RuntimeError("live prediction changed a repeated rollout")

    if rig.crossing is None:
        cold = measure("simulate_cold_images", lambda: simulate(job), _landmarks.cache_clear)
        if cold != raw:
            raise RuntimeError("the projection cache changed the simulation")

    # Instrument a separate pass so the timer cannot change either end-to-end measurement.
    policy = _TimedPolicy(job["policy"])
    execute(job, policy=policy)
    policy.samples.clear()
    for _ in range(repeats):
        if execute(job, policy=policy) != run:
            raise RuntimeError("instrumentation changed the rollout")
    p50, p95 = np.percentile(policy.samples, [50, 95])
    motion = job.get("sensor", {}).get("gait_csv")
    return dict(
        case=job["id"],
        job=digest(job),
        seed=job["policy"]["seed"],
        policy=job["policy"]["mode"],
        world=job["world"]["kind"],
        gait_sha256=sha256(motion.encode()).hexdigest() if motion else None,
        motion_id=rig.motion_id,
        color_size=[160, 120] if rig.crossing else [640, 480],
        depth_size=[160, 120] if rig.crossing else [40, 30],
        policy_size=[48, 48],
        simulated_s=duration,
        score=evaluate(run, recovery_s),
        final_gap_m=frames[-1]["gap_m"],
        bytes=len(raw),
        timings=timings,
        inference=dict(calls=len(policy.samples), p50_us=float(p50), p95_us=float(p95)),
    )


def _compare_motion(single, recording):
    """Locate the earliest differences over the common time interval of the paired runs."""
    left = execute(single)["frames"]
    right = execute(recording)["frames"]
    first = {
        field: next((i for i, (a, b) in enumerate(zip(left, right)) if a[field] != b[field]), None)
        for field in ("view_sha256", "state", "proposal", "action", "control", "pose")
    }
    return dict(common_frames=min(len(left), len(right)), first_difference=first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Benchmark manifest")
    parser.add_argument("--output", type=Path, required=True, help="New directory for profile.json")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gait", type=Path, help="Repeat the single-person case with this motion CSV")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("choose a positive repetition count")
    if args.output.exists():
        parser.error("choose a new output path")

    plan = load_plan(args.plan)
    jobs = jobs_for(plan, splits=("development",), arms=("baseline",))
    examples = {}
    for job in jobs:
        if (
            not job.get("timing")
            and "gait_csv" not in job.get("sensor", {})
            and job["policy"]["mode"] in ("current", "history")
        ):
            examples.setdefault(job["world"]["kind"], job)
    if set(examples) != {"single", "crossing"}:
        parser.error(
            "provide single and crossing development cases with default timing and a CPU classifier"
        )
    if args.gait:
        single = examples["single"]
        sensor = dict(single.get("sensor", {}), gait_csv=args.gait.read_bytes().decode("utf-8"))
        examples["recording"] = dict(single, sensor=sensor)

    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    environment = dict(
        platform=platform.system(),
        architecture=platform.machine(),
        processor=cpu,
        logical_cpus=os.cpu_count(),
        python=platform.python_version(),
        numpy=np.__version__,
        pillow=PIL.__version__,
        thread_limits={
            k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    report = dict(
        format="robodatakit.benchmark.profile/1",
        plan=digest(plan),
        environment=environment,
        warmup=1,
        repeats=args.repeats,
        clock="perf_counter_ns",
        recovery_s=plan["recovery_s"],
    )
    with publish(args.output) as root:
        report["profiles"] = {
            key: profile(job, args.repeats, plan["recovery_s"]) for key, job in examples.items()
        }
        if args.gait:
            report["gait_comparison"] = _compare_motion(examples["single"], examples["recording"])
        write(root / "profile.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
