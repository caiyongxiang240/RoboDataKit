"""Compare paired trajectories, test isolated interventions and summarize reserved paths."""

from __future__ import annotations

from copy import deepcopy
import json

from .batch_store import _encode, digest
from .bench_engine import execute
from .bench_plan import ARMS, SPLITS
from .bench_score import evaluate
from .bench_store import SCORE_REVISION
from .memory_replay import WINDOW
from .mining_review import locate

SUMMARY = "robodatakit.benchmark.summary/1"


def difference(a, b):
    """Compare public inputs before looking at the controller and resulting motion."""
    fields = dict(
        observation=("view_sha256", "state"),
        proposal=("proposal",),
        action=("action",),
        control=("control",),
        pose=("pose",),
    )
    return {
        label: next(
            (
                i
                for i, (left, right) in enumerate(zip(a["frames"], b["frames"]))
                if any(left[k] != right[k] for k in keys)
            ),
            None,
        )
        for label, keys in fields.items()
    }


def interventions(run, score):
    """Generate new trajectories one change at a time, never on the reserved partition."""
    job = run["job"]
    if job["split"] == "test" or not score["failed"]:
        return []
    arm = job["arm"]
    trials = []

    def check(change, other, override=None):
        trial = execute(other, override=override)
        stats = evaluate(trial)
        # JSON normalizes tuples and arrays in stored trajectories.

        delta = difference(run, json.loads(_encode(trial)))
        trials.append(
            dict(
                arm=arm,
                change=change,
                outcome=stats["outcome"],
                restored=not stats["failed"],
                frame=override[0]
                if override
                else min((i for i in delta.values() if i is not None), default=None),
                difference=delta,
                wrong_commands=stats["wrong_commands"],
                key=digest(trial),
            )
        )

    if job["split"] == "development":
        i = locate(run, score)
    else:
        i = score["first_search"]
    if i is not None and not score["departure"] and run["frames"][i]["proposal"] != "wait":
        check("wait_once", job, (i, "wait"))
    if job["controller"] == "fixed":
        check("use_pursuit", dict(job, controller="pursuit"))
    if job.get("sensor", {}).get("selector", "appearance") != "appearance":
        check("use_appearance", dict(job, sensor=dict(job["sensor"], selector="appearance")))
    world = job["world"]
    if world.get("scene", {}).get("outages"):
        no_loss = deepcopy(job)
        no_loss["world"]["scene"]["outages"] = []
        check("restore_packets", no_loss)
    for field in ("inference_ms", "command_ms"):
        if job.get("timing", {}).get(field):
            check(
                "remove_" + field.removesuffix("_ms") + "_delay",
                dict(job, timing={**job["timing"], field: 0}),
            )
    return trials


def pair_info(runs, scores, *, diagnose=True):
    a, b = runs
    job = a["job"]
    timing = job.get("timing", {})
    probes = []
    if diagnose:
        for run, score in zip(runs, scores):
            probes.extend(interventions(run, score))
    return dict(
        id=job["id"],
        session=job["session"],
        split=job["split"],
        scene=a["scene"],
        controller=job["controller"],
        delay_ms=timing.get("inference_ms", 0) + timing.get("command_ms", 0),
        seed=job["policy"]["seed"],
        difference=difference(a, b),
        interventions=probes,
    )


def tally(scores):
    positive = [s for s in scores if not s["departure"]]
    negative = [s for s in scores if s["departure"]]
    return dict(
        trials=len(positive),
        verified=sum(s["outcome"] == "verified" for s in positive),
        false_stops=sum(s["outcome"] == "false_stop" for s in positive),
        wrong_person=sum(s["outcome"] == "wrong_person" for s in positive),
        timeouts=sum(s["outcome"] == "timeout" for s in positive),
        wrong_commands=sum(s["wrong_commands"] for s in scores),
        switches=sum(s["switches"] for s in scores),
        runs_with_loss=sum(s["losses"] > 0 for s in positive),
        losses=sum(s["losses"] for s in positive),
        recovered=sum(s["recovered"] for s in positive),
        departures=len(negative),
        departure_stops=sum(s["outcome"] != "timeout" for s in negative),
        departure_searches=sum(s["first_search"] is not None for s in negative),
        expired=sum(s["expired"] for s in scores),
        busy=sum(s["busy"] for s in scores),
    )


def contrast(pairs):
    changes = [int(p["baseline"]["failed"]) - int(p["candidate"]["failed"]) for p in pairs]
    return dict(
        **{a: tally([p[a] for p in pairs]) for a in ARMS},
        gains=changes.count(1),
        regressions=changes.count(-1),
        ties=changes.count(0),
    )


def window_id(run, i):
    return digest(
        [[f["view_sha256"], f["state"], f["t"]] for f in run["frames"][max(0, i - WINDOW + 1) : i + 1]]
    )


def summary(plan, pairs):
    """Keep model identity separate from the protocol to support challenger checks."""
    test = [p for p in pairs if p["split"] == "test"]
    sections = {
        split: contrast([p for p in pairs if p["split"] == split])
        for split in SPLITS
        if any(p["split"] == split for p in pairs)
    }
    by_seed = (
        {str(s): contrast([p for p in test if p["seed"] == s]) for s in plan["seeds"]} if test else {}
    )
    protocol = digest(
        dict(
            cases=plan["cases"],
            baseline=[p for p in plan["policies"]["baseline"]["models"] if p["seed"] in plan["seeds"]],
            seeds=plan["seeds"],
            version=plan["format"],
            score=SCORE_REVISION,
            recovery_s=plan["recovery_s"],
        )
    )
    return dict(
        format=SUMMARY,
        manifest=digest(plan),
        protocol=protocol,
        episodes=2 * len(pairs),
        partitions=sections,
        test_by_seed=by_seed,
        results=[
            dict(id=p["id"], seed=p["seed"], split=p["split"], **{arm: p[arm] for arm in ARMS})
            for p in pairs
        ],
    )


def regression(current, reference):
    """Reject behavioral regressions on individual reserved pairs even when totals tie."""
    if (
        current["format"] != SUMMARY
        or reference["format"] != SUMMARY
        or current["protocol"] != reference["protocol"]
    ):
        raise ValueError("a regression comparison requires the same evaluation protocol")

    def reserve(report):
        rows = [p for p in report["results"] if p["split"] == "test"]
        unique = {(p["id"], p["seed"]): p for p in rows}
        if len(unique) != len(rows):
            raise ValueError("duplicate test pair")
        return unique

    before, after = reserve(reference), reserve(current)
    if not before or before.keys() != after.keys():
        raise ValueError("unmatched test pairs")
    errors = []
    for key, old in before.items():
        new = after[key]
        if new["baseline"] != old["baseline"]:
            raise ValueError("the baseline changed under the same protocol")
        a, b = old["candidate"], new["candidate"]
        if (
            (not a["failed"] and b["failed"])
            or b["wrong_commands"] > a["wrong_commands"]
            or (a["departure"] and a["first_search"] is not None and b["first_search"] is None)
            or (a["outcome"] == "verified" and b["outcome"] != "verified")
        ):
            errors.append(f"{key[0]} (seed {key[1]})")
    if errors:
        raise ValueError("candidate regression on " + ", ".join(errors))
