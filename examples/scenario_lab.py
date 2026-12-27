"""Train an activity policy and compare its decisions on six matched pairs of scenarios."""

import argparse
import json
from pathlib import Path

from robodatakit.scenario_eval import evaluate
from robodatakit.vla import load_policy, train
from robodatakit.vla_scenario import scenario_demo


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    scenario_demo(root / "activities")
    model = train(
        root / "activities",
        root / "mobile",
        backend="reference",
        steps=350,
        lr=0.008,
        batch_size=48,
        rank=2,
        alpha=2.0,
    )
    plan = json.loads(Path(__file__).with_name("scenario_plan.json").read_text(encoding="utf-8"))
    report = evaluate(plan, root / "comparison", policy=load_policy(root / "mobile"))
    fields = ("end_s", "sensor_arrival", "verified_arrival", "final_distance_m", "losses", "recoveries")
    results = {k: report[k] for k in ("policy", "rule", "approach", "instruction_control")}
    results["training"] = {k: model[k] for k in ("torch", "corpus", "trainable", "total")}
    results["scenes"] = {
        scene["name"]: {
            key: {field: row[field] for field in fields}
            for key, row in scene["runs"].items()
            if not key.startswith("survey-")
        }
        for scene in report["scenes"]
    }
    for control in results["instruction_control"].values():
        if control["changed_first_action"] != control["pairs"]:
            raise RuntimeError("the reference policy ignored an instruction at the initial observation")
    (root / "results.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in results.items() if k != "scenes"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
