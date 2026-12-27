"""Compare predicted commands with physical grasps and instruction-dependent trajectories."""

import argparse
import json
from pathlib import Path

from robodatakit.vision_corpus import grasp_demo
from robodatakit.vla import grasp_trials, load_policy, train, replay
from robodatakit.vla_scenario import APPROACH, SURVEY, Scenario, run_mobile, scenario_demo


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(root, trials):
    root.mkdir(parents=True, exist_ok=False)
    grasp_demo(root / "grasp", train=16, validation=4, size=48)
    text = "lift the red block"
    cfg = train(
        root / "grasp",
        root / "lift",
        backend="reference",
        prompts=text,
        cameras=["top"],
        horizon=2,
        rank=4,
        alpha=4.0,
        steps=400,
        batch_size=48,
        lr=0.007,
    )
    lift = load_policy(root / "lift")
    sample = replay(lift, root / "grasp", frame=5)
    if sample != replay(load_policy(root / "lift"), root / "grasp", frame=5):
        raise RuntimeError("reloaded policy changed the decision")
    if not all(a < b for a, b in zip(cfg["after"]["mae_by_action"], cfg["before"]["mae_by_action"])):
        raise RuntimeError("the CPU control failed to learn the demonstrated commands")
    result = grasp_trials(lift, text, trials=trials)
    save(root / "grasps.json", result)
    summary = dict(
        backend=cfg["backend"],
        corpus=cfg["corpus"],
        torch=cfg["torch"],
        training_seed=cfg["seed"],
        scene_seed=result["seed"],
        trainable=cfg["trainable"],
        total=cfg["total"],
        actions=cfg["schema"]["actions"],
        before=cfg["before"],
        after=cfg["after"],
        sample=sample,
        grasp={
            k: {a: v[a] for a in ("successes", "trials", "rate", "ci95", "records")}
            for k, v in result["suites"].items()
        },
    )

    scenario_demo(root / "activities")
    train(
        root / "activities",
        root / "mobile",
        backend="reference",
        steps=350,
        lr=0.008,
        batch_size=48,
        rank=2,
        alpha=2.0,
    )
    mobile = load_policy(root / "mobile")
    scene = Scenario("approach_side", distance=3.2)
    for key, prompt in (("approach", APPROACH), ("survey", SURVEY)):
        trace = run_mobile(mobile, prompt, scene)
        save(root / (key + ".json"), trace)
        transitions = []
        for row in trace["frames"]:
            event = dict(action=row["action"], track_id=row["track_id"])
            if not transitions or any(transitions[-1][k] != v for k, v in event.items()):
                transitions.append(dict(time=row["time"], **event))
        summary[key] = dict(
            instruction=prompt,
            first_action=transitions[0]["action"],
            transitions=transitions,
            **trace["summary"],
        )
    if summary["approach"]["first_action"] == summary["survey"]["first_action"]:
        raise RuntimeError("changing the instruction did not change the first decision")
    save(root / "results.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()
    run(args.output, args.trials)
