"""Evaluate a local SmolVLA adapter on development paths under the benchmark clock."""

import argparse
import json
from pathlib import Path

from robodatakit.batch_store import digest
from robodatakit.bench_engine import execute
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.bench_score import evaluate
from robodatakit.mining_runs import publish, write


def trial(job, policy, recovery_s):
    """Keep the external checkpoint identity separate from the two reference policies."""
    spec = dict(mode="smolvla", report=policy.report)
    run = execute(dict(job, arm="external", policy=spec), policy=policy)
    return dict(
        case=job["id"],
        key=run["key"],
        proposals=[[i, f["proposal"]] for i, f in enumerate(run["frames"]) if f["proposal"] is not None],
        inputs=digest([[f["view_sha256"], f["state"], f["t"]] for f in run["frames"]]),
        score=evaluate(run, recovery_s),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from robodatakit.memory_smol import load_policy

    plan = load_plan(args.plan)
    jobs = jobs_for(plan, splits=("development",), arms=("baseline",))
    selected = {}
    for job in jobs:
        selected.setdefault(job["world"]["kind"], job)
    if len(selected) != 2 or any("corpus" not in j["policy"] for j in selected.values()):
        parser.error("supply a trained baseline for both single and crossing development cases")
    corpus = {j["policy"]["corpus"] for j in selected.values()}
    if len(corpus) != 1:
        parser.error("the two baseline models must share a corpus")

    with publish(args.output) as root:
        policy = load_policy(args.adapter, args.source, corpus_digest=corpus.pop(), device=args.device)
        report = dict(
            format="robodatakit.benchmark.smolvla/1",
            manifest=digest(plan),
            simulator=jobs[0]["simulator"],
            policy=policy.report,
            trials=[trial(job, policy, plan["recovery_s"]) for job in selected.values()],
        )
        write(root / "smolvla.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
