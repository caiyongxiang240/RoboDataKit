"""Fit only on training scenes, evaluate fixed views, then intervene in a live sensor loop."""

from __future__ import annotations

import base64
from collections import defaultdict
from dataclasses import asdict, replace
import gzip
from io import BytesIO
import json
from math import ceil, radians
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from .audit import finite, natural
from .batch_store import digest
from .clean_tables import save_json
from .perception_metrics import evaluate_frames
from .perception_pixels import fit_pixels
from .perception_replay import Case, fixed_views, predictions, run_visual
from .scenario_sensor import motion_id
from .trajectory_dataset import SIDECAR, open_trajectories


def _record(folder, i, source):
    trace = json.loads(gzip.decompress((folder / f"{i:06d}.json.gz").read_bytes()))
    if digest(trace) != source["source_id"]:
        raise ValueError("source changed after verification")
    motion = None
    if trace["motion_sha256"] is not None:
        motion = np.load(folder / f"{i:06d}.npy", allow_pickle=False)
        if motion_id(motion) != trace["motion_sha256"]:
            raise ValueError("gait changed after verification")
    return Case.from_trace(trace, motion), trace


def _encode(image):
    from PIL import Image

    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG", compress_level=2)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _prepare(root, score_threshold, iou_threshold):
    data = open_trajectories(root)
    folder = root / SIDECAR
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.pop("version")
    if digest(manifest) != version or version != data.summary["version"]:
        raise ValueError("dataset changed after verification")
    sources = manifest["sources"]
    camera = data.dataset.meta["calibration"]["observation.images.front"]["per_episode"][0]
    cases = {}
    fitting = []

    def views(split):
        for i, (ep, source) in enumerate(zip(data.dataset.episodes, sources)):
            if source["split"] != split:
                continue
            case, trace = _record(folder, i, source)
            if any(
                trace["camera"][k] != camera[k] for k in ("fx", "fy", "cx", "cy", "offset", "k1", "k2")
            ):
                raise ValueError("use a common RGB calibration for pixel training and evaluation")
            if split == "train":
                fitting.append(i)
            else:
                # A sweep replaces the inference budget. Collapse otherwise identical schedules.
                base = replace(case, timing=replace(case.timing, inference_ms=0))
                key = digest(
                    dict(
                        scene=trace["scenario"],
                        controller=case.controller,
                        tuning=trace["tuning"],
                        motion=trace["motion_sha256"],
                        camera=trace["camera"],
                        timing=asdict(base.timing),
                    )
                )
                if key not in cases:
                    cases[key] = (base, [])
                cases[key][1].append(i)
            for idx, image, packet, truth in fixed_views(case, trace, ep):
                yield i, idx, image, packet, truth, case

    detector = fit_pixels(
        ((image, truth) for _, _, image, _, truth, _ in views("train")),
        fx=camera["fx"] / 4,
        cx=camera["cx"] / 4,
        offset_m=camera["offset"],
    )
    rows = []
    for i, idx, image, packet, truth, case in views("validation"):
        rows.append(
            dict(
                sequence=f"episode-{i:03d}",
                frame=idx,
                capture_s=packet["capture"] / case.timing.hz,
                truth=truth,
                predictions=predictions(detector, image, case.camera, packet["pan"]),
                image=_encode(image),
            )
        )
    if not rows:
        raise ValueError("no delivered validation images")
    fixed = evaluate_frames(rows, score_threshold=score_threshold, iou_threshold=iou_threshold)
    report = dict(
        format="robodatakit.perception/1",
        version=version,
        fit_episodes=fitting,
        score_threshold=score_threshold,
        iou_threshold=iou_threshold,
        detector=detector.to_dict(),
        fixed=fixed,
        views=rows,
    )
    return detector, report, list(cases.values())


def miss_parameters(camera):
    """Use only calibration labels to estimate a two-state process at the source video rate."""
    if camera["format"] != "robodatakit.camera/1":
        raise ValueError("expected a camera benchmark")
    source = camera["calibration"]
    if source["sequence"] == camera["evaluation"]["sequence"]:
        raise ValueError("use independent calibration and evaluation sequences")
    counts = source["transitions"]
    if any(
        type(counts[k]) is not int or counts[k] < 0
        for k in ("hit_hit", "hit_miss", "miss_hit", "miss_miss")
    ):
        raise ValueError("expected nonnegative transition counts")
    hit = counts["hit_hit"] + counts["hit_miss"]
    miss = counts["miss_hit"] + counts["miss_miss"]
    selected = next((r for r in source["grid"] if r["threshold"] == camera["score_threshold"]), None)
    if (
        not hit
        or not miss
        or not selected
        or not natural(selected["tp"])
        or not natural(selected["fn"])
        or hit > selected["tp"]
        or miss > selected["fn"]
    ):
        raise ValueError("need both transition states and the selected calibration threshold")
    hz = source["hz"]
    delay = source["timing"]["p95_ms"]
    if not natural(hz) or not 1 <= hz <= 1000 or not finite(delay) or delay <= 0:
        raise ValueError("expected a calibration rate and a positive measured latency")
    return dict(
        sequence=source["sequence"],
        hz=hz,
        initial=selected["fn"] / (selected["tp"] + selected["fn"]),
        after_hit=counts["hit_miss"] / hit,
        after_miss=counts["miss_miss"] / miss,
        p95_ms=ceil(delay),
    )


def miss_schedule(case, model, seed):
    """Sample in physical time, independent of the number of inference calls or actions."""
    rng = Random(seed)
    clock = case.timing
    missed = False
    tick = -1
    drop = []
    for index in range(clock.horizon(case.scene.duration) // (clock.hz // clock.rgb_hz) + 1):
        while tick < index * model["hz"] // clock.rgb_hz:
            chance = model["initial"] if tick < 0 else model["after_miss" if missed else "after_hit"]
            missed = rng.random() < chance
            tick += 1
        if missed:
            drop.append(index)
    return drop


def _save_run(root, name, run):
    path = f"runs/{name}.json.gz"
    raw = json.dumps(run, allow_nan=False, separators=(",", ":")).encode()
    (root / path).write_bytes(gzip.compress(raw, mtime=0, compresslevel=3))
    return path


def _conditions(rows):
    groups = defaultdict(list)
    zero = {
        (row["case"], row["method"], row["seed"]): row["verified"]
        for row in rows
        if row["inference_ms"] == 0
    }
    pixels = {
        (row["case"], row["inference_ms"]): row["verified"] for row in rows if row["method"] == "pixels"
    }
    for row in rows:
        row["change_from_zero"] = int(row["verified"]) - int(
            zero[row["case"], row["method"], row["seed"]]
        )
        row["change_from_pixels"] = int(row["verified"]) - int(pixels[row["case"], row["inference_ms"]])
        groups[row["method"], row["inference_ms"]].append(row)
    return [
        dict(
            method=m,
            inference_ms=d,
            trials=len(items),
            with_loss=sum(r["losses"] > 0 for r in items),
            gains=sum(r["change_from_zero"] > 0 for r in items),
            regressions=sum(r["change_from_zero"] < 0 for r in items),
            gains_over_pixels=sum(r["change_from_pixels"] > 0 for r in items),
            regressions_from_pixels=sum(r["change_from_pixels"] < 0 for r in items),
            **{
                k: sum(r[k] for r in items)
                for k in ("verified", "false_stop", "losses", "within_one_second", "unresolved", "busy")
            },
        )
        for (m, d), items in groups.items()
    ]


def _bias_checks(root, case, detector, threshold, case_id):
    """Hold the path fixed at initialization and edit one estimate at a time."""

    def turn(index, boxes):
        return [dict(box, bearing_rad=box["bearing_rad"] + radians(5)) for box in boxes]

    def distance(index, boxes):
        return [dict(box, range_m=box["range_m"] + 0.15) for box in boxes]

    def distractor(index, boxes):
        if index >= 6:
            return boxes
        return [dict(box=[5, 12, 40, 110], score=1.0, range_m=0.95, bearing_rad=0.48), *boxes]

    checks = []
    for name, edit in (
        ("bearing_plus_5_deg", turn),
        ("range_plus_15_cm", distance),
        ("six_false_boxes", distractor),
    ):
        run = run_visual(case, detector, delay_ms=0, threshold=threshold, edit=edit)
        run.update(intervention=name, case=case_id)
        result = run["summary"]
        checks.append(
            dict(
                case=case_id,
                intervention=name,
                verified=result["verified"],
                false_stop=result["false_stop"],
                final_gap_m=round(result["final_gap_m"], 4),
                path=_save_run(root, name, run),
            )
        )
    return checks


def _probe(root, case, detector, threshold, baseline, case_id):
    """Suppress exactly one RGB proposal either at startup or after one second of tracking."""
    result = []
    for packet in (0, case.timing.rgb_hz):
        chosen = next((d for d in baseline["decisions"] if d["rgb"] == packet and d["detected"]), None)
        if not chosen:
            continue
        run = run_visual(case, detector, delay_ms=0, threshold=threshold, drop=[packet])
        run.update(case=case_id, intervention="single_miss")
        other = next(d for d in run["decisions"] if d["start"] == chosen["start"])
        difference = next(
            (
                a["start"]
                for a, b in zip(baseline["decisions"], run["decisions"])
                if a["action"] != b["action"]
            ),
            None,
        )
        result.append(
            dict(
                case=case_id,
                packet=packet,
                baseline=chosen["action"],
                intervention=other["action"],
                first_action_change=difference,
                verified=run["summary"]["verified"],
                original_verified=baseline["summary"]["verified"],
                path=_save_run(root, f"probe-{packet}", run),
            )
        )
    return result


def _run(root, cases, detector, report, delays, model, seeds):
    (root / "runs").mkdir()
    rows = []
    probes = []
    bias_checks = []
    threshold = report["score_threshold"]
    for i, (case, sources) in enumerate(cases):
        methods = [("geometry", None, None, ()), ("pixels", detector, None, ())]
        if model:
            methods.extend(
                ("surrogate", detector, seed, miss_schedule(case, model, seed)) for seed in seeds
            )
        for delay in delays:
            for method, engine, seed, drop in methods:
                run = run_visual(case, engine, delay_ms=delay, threshold=threshold, drop=drop)
                run.update(method=method, case=i, sources=sources, seed=seed)
                name = f"case-{i:03d}-{method}-{delay}ms" + ("" if seed is None else f"-{seed}")
                path = _save_run(root, name, run)
                rows.append(
                    dict(
                        case=i,
                        sources=sources,
                        controller=case.controller,
                        method=method,
                        seed=seed,
                        inference_ms=delay,
                        path=path,
                        **run["summary"],
                    )
                )
                if (
                    not probes
                    and method == "pixels"
                    and delay == 0
                    and not case.scene.outages
                    and case.controller == "pursuit"
                    and not case.timing.rgb_delay_ms
                    and not case.timing.command_ms
                ):
                    probes = _probe(root, case, detector, threshold, run, i)
                    if probes:
                        bias_checks = _bias_checks(root, case, detector, threshold, i)
    report.update(
        runs=rows, probes=probes, bias_checks=bias_checks, conditions=_conditions(rows), miss_model=model
    )


def _portable(values):
    """Round pooled statistics for comparison across platforms. Preserve full precision in the report."""
    return {
        k: _portable(v) if isinstance(v, dict) else round(v, 6) if isinstance(v, float) else v
        for k, v in values.items()
    }


def study(
    root,
    output,
    *,
    delays=None,
    calibration=None,
    score_threshold=0.5,
    iou_threshold=0.5,
    seeds=(26, 27, 28, 29),
):
    """Publish fixed-view metrics, fresh rollouts and a self-contained visual report."""
    root = Path(root).resolve(strict=True)
    output = Path(output)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(root):
        raise ValueError("choose a new output directory outside the dataset")
    model = miss_parameters(calibration) if calibration is not None else None
    if delays is None:
        delays = sorted({0, 100, model["p95_ms"]} if model else {0, 100})
    if (
        not delays
        or any(type(d) is not int or d < 0 for d in delays)
        or 0 not in delays
        or len(set(delays)) != len(delays)
    ):
        raise ValueError("choose distinct nonnegative integer delays including zero")
    if model and (
        not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("choose distinct nonnegative integer seeds")
    evaluate_frames([], score_threshold=score_threshold, iou_threshold=iou_threshold)
    detector, report, cases = _prepare(root, score_threshold, iou_threshold)
    with TemporaryDirectory(dir=output.parent, prefix=".robodatakit-") as temp:
        stage = Path(temp) / "study"
        stage.mkdir()
        _run(stage, cases, detector, report, delays, model, seeds)
        from .perception_report import write_perception_report

        write_perception_report(report, stage / "report.html")
        save_json(stage / "report.json", report)
        summary = dict(
            fixed=_portable(report["fixed"]["summary"]),
            conditions=report["conditions"],
            probes=report["probes"],
            bias_checks=report["bias_checks"],
        )
        save_json(stage / "summary.json", summary)
        stage.rename(output)
    return summary
