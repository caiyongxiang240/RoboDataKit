"""Match synthetic route labels by episode ID and compute two adjusted Rand indices."""

import argparse
import json
from pathlib import Path

from sklearn.metrics import adjusted_rand_score


def evaluate(root: Path, report: Path):
    truth = json.loads((root / "robodatakit/known_modes.json").read_text(encoding="utf-8"))
    rows = json.loads(report.read_text(encoding="utf-8"))["episodes"]
    modes = {r["episode_index"]: r["mode"] for r in truth["episodes"]}
    if len(modes) != len(truth["episodes"]):
        raise ValueError("duplicate episode in known_modes.json")
    seen = set()
    reference, tasks, clusters = [], [], []
    for row in rows:
        ep = row["episode"]
        if ep in seen or ep not in modes:
            raise ValueError(f"duplicate or unknown episode {ep}")
        seen.add(ep)
        if row["cluster"] is None:
            continue
        if type(row["task_id"]) is not int or type(row["cluster"]) is not int:
            raise ValueError(f"expected integer task_id and cluster for episode {ep}")
        reference.append(modes[ep])
        tasks.append(row["task_id"])
        clusters.append(row["cluster"])
    if len(clusters) < 2:
        raise ValueError("need at least two clustered episodes")

    # Cluster IDs are arbitrary. Compare both labels on the same set of clustered episodes.
    order = sorted(set(clusters))
    counts = [[0] * len(order) for _ in truth["mode_names"]]
    for mode, cluster in zip(reference, clusters):
        counts[mode][order.index(cluster)] += 1
    return {
        "evaluated": len(clusters),
        "missing_from_report": len(modes) - len(seen),
        "unclustered": len(rows) - len(clusters),
        "ari_mode": float(adjusted_rand_score(reference, clusters)),
        "ari_task": float(adjusted_rand_score(tasks, clusters)),
        "mode_by_cluster": {"rows": truth["mode_names"], "columns": order, "counts": counts},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Synthetic dataset root")
    parser.add_argument("report", type=Path, help="JSON report from the analysis")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.root, args.report), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
