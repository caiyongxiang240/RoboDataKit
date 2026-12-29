"""Continue from v2.8 checkpoints and evaluate the selected condition on reserved paths."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from .batch_store import digest
from .memory_replay import WINDOW
from .mining_review import simulation_review, validate, viewer
from .mining_runs import load_batch, publish, read, run_split, write
from .mining_scene import encode_policy, jobs_for, restore, revision, score, unpack
from .mining_store import score_key
from .mining_train import ARMS, candidates, counts, lock, paired, reviewed
from .vision_corpus import _digest, read_corpus


def _window(run, index):
    """Compare the complete policy input at one call, independently of path identifiers."""
    frames = run["frames"][max(0, index + 1 - WINDOW) : index + 1]
    return digest([[f["view_sha256"], f["state"], f["t"]] for f in frames])


def _overlap(root, batch, traces, labels, test, selected):
    """Check first searches on failed baseline paths only after the primary test has finished."""
    reviewed_windows = {}
    for e in batch["events"]:
        if e["id"] in labels:
            window = _window(traces[e["key"]], e["frame"])
            reviewed_windows.setdefault(window, []).append(e["session"])
    windows = []
    for row in test:
        if row["arm"] != "baseline" or not row["score"]["failed"]:
            continue
        frame = row["score"]["first_search"]
        if frame is None:
            continue
        key = row["key"]
        run = unpack((root / "test" / "traces" / f"{key}.json.gz").read_bytes(), key)
        window = _window(run, frame)
        windows.append(
            dict(
                session=row["session"],
                scene=row["scene"],
                seed=row["seed"],
                frame=frame,
                window=window,
                matches=reviewed_windows.get(window, []),
            )
        )
    excluded = sorted({w["session"] for w in windows if w["matches"]})
    other = [r for r in test if r["session"] not in excluded]
    return dict(
        baseline_searches=windows,
        excluded_sessions=excluded,
        remaining=counts(other),
        paired=paired(other, selected) if other else None,
    )


def train(dataset, collection, output, *, review=None, simulate_review=False, **backend):
    """Commit the selection record to disk before scheduling any test trajectory."""
    if (review is None) != simulate_review:
        raise ValueError("choose a human review or the simulated intervention")
    corpus = read_corpus(dataset)
    with publish(output) as root:
        base, batch, traces = load_batch(corpus, collection)
        decisions = simulation_review(batch) if simulate_review else read(review)
        labels = validate(batch, decisions, simulated=simulate_review)
        write(root / "review.json", decisions)
        hard = reviewed(batch, traces, labels)
        models = candidates(corpus, base, hard)
        folder = root / "checkpoints"
        folder.mkdir()
        training = []
        for arm, p in models:
            spec = encode_policy(p)
            name = f"{arm}-{p.report['seed']}.json"
            write(folder / name, spec)
            training.append(
                dict(arm=arm, path=f"checkpoints/{name}", digest=digest(spec), report=p.report)
            )
        write(root / "training.json", training)
        validation = run_split(root, models, "validation", **backend)
        decision, finalists = lock(models, validation)
        decision.update(batch=batch["batch"], review=digest(decisions), training=digest(training))
        write(root / "selection.json", decision)
        test = run_split(root, finalists, "test", **backend)
        summary = dict(
            origin=decisions["origin"],
            development=batch["episodes"],
            failures=batch["failures"],
            events=len(batch["events"]),
            retained=len(hard),
            selected=decision["selected"],
            exposure=[
                dict(arm=arm, seed=p.report["seed"], hard_draws=p.report["hard_draws"])
                for arm, p in models
                if arm != "baseline"
            ],
            validation=counts(validation),
            test=counts(test),
            paired=paired(test, decision["selected"]),
        )
        write(root / "summary.json", summary)
        overlap = _overlap(root, batch, traces, labels, test, decision["selected"])
        write(root / "overlap.json", overlap)
        write(
            root / "audit.json",
            dict(
                simulator=revision(),
                selection=digest(decision),
                test=digest(test),
                summary=digest(summary),
                overlap=digest(overlap),
            ),
        )
        viewer(
            root / "report.html", batch, traces, review=decisions, result=dict(summary, overlap=overlap)
        )
    return dict(selected=summary["selected"], paired=summary["paired"])


def verify(directory):
    """Audit pairing, checkpoint identity and the selection log without rerunning the test."""
    root = Path(directory)
    training = read(root / "training.json")
    decision = read(root / "selection.json")
    review = read(root / "review.json")
    summary = read(root / "summary.json")
    audit = read(root / "audit.json")
    if (
        audit["selection"] != digest(decision)
        or audit["summary"] != digest(summary)
        or audit["overlap"] != digest(read(root / "overlap.json"))
        or decision["training"] != digest(training)
        or decision["review"] != digest(review)
        or review["batch"] != decision["batch"]
        or summary["origin"] != review["origin"]
    ):
        raise ValueError("changed training plan or review")
    models = []
    initial = {
        r["report"]["seed"]: r["report"]["weights_sha256"] for r in training if r["arm"] == "baseline"
    }

    for row in training:
        arm = row["arm"]
        seed = row["report"]["seed"]
        if arm not in ("baseline", *ARMS) or type(seed) is not int:
            raise ValueError("invalid training entry")
        name = f"checkpoints/{arm}-{seed}.json"
        if row["path"] != name:
            raise ValueError("unexpected checkpoint path")
        spec = read(root / name)
        if digest(spec) != row["digest"] or spec["seed"] != seed:
            raise ValueError("changed policy checkpoint")
        policy = restore(spec)
        report = row["report"]
        if (
            policy.mode != "history"
            or spec["corpus"] != report["corpus"]
            or _digest(policy.weights) != report["weights_sha256"]
            or (arm != "baseline" and report["initial"] != initial[seed])
        ):
            raise ValueError("inconsistent training checkpoint")
        models.append((arm, policy))
    checked = 0
    for split in ("validation", "test"):
        rows = read(root / split / "index.json")
        if split == "test" and digest(rows) != audit["test"]:
            raise ValueError("changed test index")
        jobs = [(arm, job) for arm, policy in models for job in jobs_for(policy, split)]
        if len(rows) != len(jobs) or counts(rows) != summary[split]:
            raise ValueError("mismatched evaluation totals")
        for r, (arm, job) in zip(rows, jobs):
            # Audit the recorded environment even when the reader has a newer runtime.
            job["simulator"] = audit["simulator"]
            if (
                r["key"] != digest(job)
                or r["score_key"] != score_key(r["key"], 3.0)
                or r["arm"] != arm
                or r["seed"] != job["policy"]["seed"]
                or r["session"] != job["session"]
                or r["scene"] != job["scene"]
            ):
                raise ValueError("changed evaluation pair")
            if r["score"]["failed"] or "trace_sha256" in r:
                _verify_trace(root, split, r)
                checked += 1
        if split == "validation":
            expected, models = lock(models, rows)
            if summary["selected"] != expected["selected"] or any(
                decision[k] != v for k, v in expected.items()
            ):
                raise ValueError("the selected arm differs from validation")
        elif summary["paired"] != paired(rows, decision["selected"]):
            raise ValueError("changed test contrast")
    return dict(verified=True, selected=decision["selected"], media_checked=checked)


def _verify_trace(root, split, row):
    raw = (root / split / "traces" / (row["key"] + ".json.gz")).read_bytes()
    if sha256(raw).hexdigest() != row["trace_sha256"] or score(raw) != row["score"]:
        raise ValueError("media or recorded score changed")
    unpack(raw, row["key"])
