"""Publish a paired study of observation history, steering and inference delay."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import memory_recording
from .memory_analysis import aggregate, contrast, freeze, interventions, results
from .memory_cpu import fit
from .memory_experiment import CLOCKS, evaluate, profile
from .memory_replay import CONTROLLERS, SCENES, Rule
from .memory_trace import FORMAT, save
from .reports import write_standalone
from .scenario import SENSOR_HZ
from .vision_corpus import read_corpus

SEEDS = (28, 29, 30)


def _groups(corpus, seeds, adapter, source, device, recording):
    def group(policy, method):
        calibration = profile(policy, corpus)
        return dict(method=method, policy=policy.report, calibration=calibration), evaluate(
            policy, method, corpus, calibration=calibration
        )

    yield group(Rule(), "rule")
    for seed in seeds:
        current = fit(corpus, mode="current", seed=seed)
        history = fit(corpus, mode="history", seed=seed)
        for key in ("initial_sha256", "batches_sha256", "corpus", "trainable", "steps"):
            if current.report[key] != history.report[key]:
                raise ValueError(f"unpaired classifier inputs for {key}")
        yield group(current, "current")
        yield group(history, "history")
    if recording is not None:
        yield from memory_recording.recorded_groups(recording, corpus)
    elif adapter is not None:
        import torch
        from .memory_smol import load_policy

        native = load_policy(adapter, source, corpus_digest=corpus.digest, device=device)
        info, runs = group(native, "smolvla")
        info.update(torch=str(torch.__version__), threads=torch.get_num_threads())
        yield info, runs
        masked = native.with_mode("current")
        yield (
            dict(method="smolvla_masked", policy=masked.report),
            evaluate(
                masked, "smolvla_masked", corpus, clocks=("equal",), calibration=info["calibration"]
            ),
        )


def _preview(run):
    fields = ("t", "action", "proposal", "tracked", "correct", "gap_m", "age_ms")
    return dict(
        method=run["method"],
        latency_ms=run["latency_ms"],
        outcome=run["outcome"],
        frames=[{k: f[k] for k in fields} for f in run["frames"]],
    )


def _cases(previews, seeds):
    scenes = ("extended",) + tuple(s for s in SCENES if s != "extended")
    for scene, control, clock, seed in product(scenes, CONTROLLERS, CLOCKS, seeds):
        group = previews[scene, control, clock]
        runs = [group["rule", None], group["current", seed], group["history", seed]]
        runs.extend(r for (name, _), r in group.items() if name == "smolvla")
        yield dict(scene=scene, controller=control, clock=clock, seed=seed, runs=runs)


def _paired(method, base, live):
    """Match one changed policy input at fixed scene, steering and clock."""
    for key, run in live.items():
        yield dict(factor=method, **contrast(base[key], run))


def _publish(root, corpus, seeds, groups):
    (root / "runs").mkdir()
    previews = {}
    recording = dict(format=memory_recording.FORMAT)
    recorded = False
    profiles, counts, rows, pairs, frozen = [], [], [], [], []
    baseline = {}
    for info, runs in groups:
        profiles.append(info)
        method = info["method"]
        policy = info["policy"]
        seed = policy["seed"]
        if method == "smolvla":
            recorded = info.get("recorded", False)
            recording["profile"] = {k: v for k, v in info.items() if k != "recorded"}
        live = {}
        block = []
        for run in runs:
            if method.startswith("smolvla"):
                recording.setdefault(method, []).append(memory_recording.capture(run))
            row = save(root, run)
            rows.append(row)
            block.append(row)
            key = (run["scene"], run["controller"], run["clock"])
            live[key] = run
            if method != "smolvla_masked":
                previews.setdefault(key, {})[method, seed] = _preview(run)
        if method in ("current", "smolvla"):
            baseline = live
        if method in ("history", "smolvla_masked"):
            factor = "history" if method == "history" else "mask_age"
            pairs.extend(_paired(factor, baseline, live))
            baseline = {}
        equal = {(s, c): live[s, c, "equal"] for s, c in product(SCENES, CONTROLLERS)}
        for (s, c, clock), run in live.items():
            if clock != "equal":
                pairs.append(dict(factor=clock, **contrast(equal[s, c], run)))
        for factor, src, dst in interventions(equal):
            replay = freeze(src, dst)
            frozen.append(save(root, replay))
            pairs.append(
                dict(
                    factor=factor,
                    live=contrast(src, dst),
                    held=contrast(src, replay),
                    feedback=contrast(replay, dst),
                )
            )
        for clock in dict.fromkeys(r["clock"] for r in block):
            sample = [r for r in block if r["clock"] == clock]
            counts.append(
                dict(
                    method=method,
                    seed=seed,
                    clock=clock,
                    **aggregate(sample),
                    fixed=sum(
                        r["verified"]
                        for r in sample
                        if r["controller"] == "fixed" and r["scene"] != "departure"
                    ),
                    pursuit=sum(
                        r["verified"]
                        for r in sample
                        if r["controller"] == "pursuit" and r["scene"] != "departure"
                    ),
                )
            )
    totals = results(rows, profiles)
    # A portable regression fixture excludes host timings, adapter outputs and measured delays.
    summary = dict(
        seeds=list(seeds),
        validation=[
            dict(
                method=p["method"],
                seed=p["policy"]["seed"],
                correct=p["policy"].get("validation_correct"),
                examples=p["policy"].get("validation_examples"),
                prompt_changes=p["calibration"]["changed"],
            )
            for p in profiles
            if not p["method"].startswith("smolvla")
        ],
        counts=[r for r in counts if r["clock"] != "measured" and not r["method"].startswith("smolvla")],
        frozen={
            key: sum(r["outcome"] == key and not r["method"].startswith("smolvla") for r in frozen)
            for key in ("verified", "timeout", "censored", "wrong_person", "false_stop")
        },
    )
    report = dict(
        format=FORMAT,
        hz=SENSOR_HZ,
        corpus=corpus.digest,
        profiles=profiles,
        totals=totals,
        counts=counts,
        runs=rows,
        frozen=frozen,
        contrasts=pairs,
    )
    for name, record in (("summary", summary), ("report", report)):
        (root / f"{name}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if "profile" in recording:
        (root / "smolvla.json").write_text(
            json.dumps(recording, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    write_standalone(
        dict(hz=SENSOR_HZ, cases=list(_cases(previews, seeds)), summary=totals, recorded=recorded),
        Path(__file__).parent,
        None,
        root / "report.html",
        "memory.html",
        "___MEMORY_JSON___",
    )
    return dict(live=len(rows), frozen=len(frozen), equal=totals)


def study(dataset, output, *, seeds=SEEDS, adapter=None, source=None, device="cpu", recording=None):
    """Keep incomplete results private until the last comparison has finished."""
    dest = Path(output)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(f"output already exists: {dest}")
    if adapter is not None and recording is not None:
        raise ValueError("choose recorded proposals or a live adapter")
    if (adapter is None) != (source is None) or (device != "cpu" and adapter is None):
        raise ValueError("supply both --adapter and --source to evaluate SmolVLA")
    if (
        not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("choose distinct nonnegative 63-bit training seeds")
    if device not in ("cpu", "mps"):
        raise ValueError("choose cpu or mps")
    corpus = read_corpus(dataset)
    with TemporaryDirectory(dir=dest.parent, prefix=".robodatakit-") as temp:
        folder = Path(temp) / "study"
        folder.mkdir()
        result = _publish(
            folder, corpus, seeds, _groups(corpus, seeds, adapter, source, device, recording)
        )
        folder.rename(dest)
    return result
