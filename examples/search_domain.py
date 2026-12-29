"""Measure the complete development domain after selection, at a separate cost."""

from argparse import ArgumentParser
from pathlib import Path

from robodatakit import pair_plan, search_ledger, search_plan, search_runs
from robodatakit.batch_store import digest
from robodatakit.mining_runs import publish, write
from robodatakit.search_policy import rank, score
from robodatakit.search_proposals import domain
from robodatakit.search_traces import Evidence


def enumerate_development(root, output):
    """Reuse checked development results. Store any new simulations outside the study."""
    pair_plan.separate(root, output)
    with search_ledger.exclusive(root):
        plan, report, cache, _ = search_runs.inspect(root)
        if report["status"] != "selected":
            raise ValueError("complete validation before opening the diagnostic")
        cases = pair_plan.public(plan["config"]["design"])["cases"]
        panel = search_plan.panel(cases, "development")
        history, _ = cache.panel("History", panel, owner="diagnostic")
        tested = {digest(t["candidate"]) for run in report["runs"] for t in run["trials"] if t["score"]}
        with publish(output) as folder:
            other = Evidence(folder / "traces", plan["benchmark"]["policies"])
            results = []
            for timer in domain():
                source = cache if digest(timer) in tested else other
                rows, jobs = source.panel(timer, panel, owner="diagnostic")
                results.append(dict(timer=timer, score=score(rows, history), receipts=jobs))
            best = min(results, key=lambda row: rank(row["score"]))
            logical = len(results) * len(panel) * 2
            summary = dict(
                selection=report["selection"],
                timers=len(results),
                eligible=sum(r["score"]["eligible"] for r in results),
                best_eligible=best["timer"] if best["score"]["eligible"] else None,
                logical=logical,
                computed=sum(not job["hit"] for r in results for job in r["receipts"]),
            )
            write(folder / "diagnostic.json", dict(summary=summary, results=results))
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(enumerate_development(args.study, args.output))
