# RoboDataKit

RoboDataKit is a Python toolkit for inspecting robot demonstrations, building training datasets, and testing the controllers that learn from them.

[中文指南](GUIDE.zh-CN.md) · [Quick start](#check-a-dataset) · [Reproduce the experiment](#reproduce-the-grasp-experiment) · [Contributing](CONTRIBUTING.md)

## Does a smaller prediction error mean a better grasp?

Put a cube to the left of a gripper, then repeat the trial with the cube to the right. The gripper starts in the same pose both times. Which way should it reach?

In a demonstration, the expert’s first move gives away the direction of the reach. A model can use that clue to predict the next command. When the model controls the gripper, it must choose that first move itself.

We test how much a camera helps with this choice in MuJoCo, a physics simulator. Three controllers learn from the same 96 demonstrations. Each learns a *policy*, a rule for choosing the next command. All three policies observe the gripper’s position, finger opening, and progress through the trial. We call these inputs the *state*.

We vary the camera views and compare the policies on two measures.

- **Command error.** At each step in 16 unseen demonstrations, we compare the policy’s prediction with the expert’s next command. We average the absolute errors across steps and across the four targets (three position coordinates and finger opening).
- **Grasp success.** We let each policy control the gripper and measure how often it lifts and holds the cube. All three face the same 20 test positions inside the training region and 20 outside it.

| Policy inputs | Mean command error | Success inside the region | Success outside the region |
|---|---:|---:|---:|
| State alone | **1.64 mm** | 21.7% | 0.0% |
| State and overhead view | 2.03 mm | 93.3% | **40.0%** |
| State, overhead view, and angled view | 2.52 mm | **95.0%** | 25.0% |

Each value is the mean of three training runs. **In every run, the most accurate predictor completes the fewest grasps.** The overhead view reveals the cube’s position before the first move. With that view, average success inside the training region rises from 21.7% to 93.3%. Outside the region, the benefit of adding a second camera varies across runs.

## What can the robot see when it acts?

Using vision raises a timing question. If a robot acts at 99 milliseconds and the camera records frames at 67 and 100 milliseconds, the nearest frame comes one millisecond too late. RoboDataKit [selects the earlier frame](VISION.md) and checks its age before training.

For demonstrations in the LeRobot v3 dataset format, RoboDataKit links each exported frame to its original recording. This lets you inspect the evidence behind each training example.

| Question | How to answer it |
|---|---|
| Did the robot really move that abruptly? | [Detect sudden changes](TRAJECTORY.md), [replay video alongside joint motion](REPLAY.md), and [review flagged intervals](REVIEW.md). |
| Which examples should we keep? | [Trim rejected intervals](CLEAN.md), [score the remaining demonstrations](QUALITY.md), and [check which tasks and movements they cover](DISTRIBUTION.md). |
| How do we avoid testing on near copies of training examples? | [Group related recordings](CURATION.md) before splitting the data into training and validation sets. |
| What do images add on a physical robot? | Compare [state and vision models](VISION.md) on the same [SO-101 recordings](reference/SO101-NOTICE.md) using [command prediction error](TRAINING.md). |

## Check a dataset

From the repository root, create and check a small LeRobot v3 dataset with Python 3.12 on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_demo.py demo-ok
robodatakit check demo-ok
```

The checker reports three demonstrations, 18 frames, and zero errors. Now try a dataset with two deliberate errors.

```bash
python examples/make_demo.py demo-bad --broken
robodatakit check demo-bad
```

The checker flags an invalid action at `episode 1, frame 2` and a repeated timestamp at `episode 2, frame 3`. It counts from zero and returns exit code `1` for data errors.

## Reproduce the grasp experiment

Use the same Python environment. MuJoCo uses OpenGL to render the camera views. On Linux machines without a display, follow the [rendering instructions](VISION.md) first.

```bash
python -m pip install -c reference/vision-py312.txt ".[vision,sim,curate]"
robodatakit grasp-demo --output lab10
python examples/paired_grasp.py lab10 > paired.json
```

The [comparison script](examples/paired_grasp.py) trains each policy with three random seeds (42, 43, and 44). Each policy uses an Action Chunking Transformer to predict four commands at a time. The controller executes the first command, observes the result, and predicts again.

<details>
<summary>Calculate the table from the three runs in paired.json</summary>

```python
import json
from pathlib import Path
from statistics import mean

runs = json.loads(Path("paired.json").read_text())["per_seed"]
for policy in ("state", "single", "dual"):
    error_mm = 1000 * mean(r["offline"][policy]["mae"] for r in runs)
    inside = mean(r["in_domain"]["rates"][policy] for r in runs)
    outside = mean(r["shifted"]["rates"][policy] for r in runs)
    print(f"{policy}: {error_mm:.2f} mm, {inside:.1%}, {outside:.1%}")
```

</details>

### Inspect a grasp frame by frame

Once both fingers grip the cube, they must maintain contact. The cube must stay at least 8 cm above its starting height for the final 0.4 seconds. To inspect a trial, generate the interactive report for one run (seed 42).

```bash
robodatakit vision-train lab10 --plan examples/vision_grasp.json --output runs/grasp
```

Open `runs/grasp/report.html` and select experiment 03. Click the height curve to see both camera views and finger contact at that instant.

![Two views of the gripper lifting a red cube alongside the height curve and finger contact history](docs/grasp-evaluation.png)

## Development

[GitHub Actions](.github/workflows/ci.yml) runs the test suite on Python 3.11 and 3.12. The Python 3.12 job also trains a policy and evaluates it in MuJoCo. See the [contributor guide](CONTRIBUTING.md) for local checks and the [roadmap](ROADMAP.md) for planned work.
