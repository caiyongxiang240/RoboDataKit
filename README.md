# ![](docs/mark.svg) RoboDataKit

[![Continuous integration](https://github.com/caiyongxiang240/RoboDataKit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/caiyongxiang240/RoboDataKit/actions/workflows/ci.yml)
[User guide](GUIDE.md) · [Command reference](docs/README.md) · [Examples](examples/README.md) · [Experiment records](reference/README.md)

RoboDataKit is a Python package for **preparing robot demonstrations and testing how data quality affects learned behavior**. A demonstration records what a robot observed and what it did next. A policy uses those observations to choose an action.

- **Prepare training data.** Align images with commands, review unusual motion and build LeRobot v3 datasets that preserve the source of each frame.
- **Evaluate policies.** Change one aspect of the data, hold the training budget fixed and compare the resulting policies in identical simulated scenes.

[Experimental results](#experimental-results) · [Installation](#installation) · [Getting started](#getting-started) · [Architecture](#architecture) · [Contributing](#contributing)

## Experimental results

A camera can capture an image before a command and write it to disk afterward. Matching images by write time can give a policy an older view of the object. **How much does a two-frame delay affect grasp success?**

We ran a [grasp study](STUDY.md) in the MuJoCo physics simulator. For each model, we trained one policy with images aligned by capture time and another with images from 200 milliseconds earlier. Each pair shared the same 48 demonstrations, initial weights and training budget.

We repeated training with 12 random seeds and tested each policy at the same 12 cube positions. A grasp counted as successful if both fingers stayed in contact after grasping the cube and the cube remained at least 8 cm above its starting height for the final 0.4 seconds.

| Policy | Delayed images | Aligned images | Difference |
|---|---:|---:|---:|
| Action Chunking Transformer (ACT) | 53/144 (36.8%) | 107/144 (74.3%) | **+37.5 percentage points** |
| Diffusion Policy | 0/144 (0.0%) | 15/144 (10.4%) | **+10.4 percentage points** |

For ACT, the effect varied across training runs. Alignment produced 11 more successful grasps with seed 102 and two fewer with seed 110.

[![ACT grasp counts for 12 paired training seeds. Aligned images lead in nine pairs, delayed images lead in two and one pair ties.](reference/grasp-alignment.svg)](STUDY.md)

The [statistical analysis](STUDY.md#6-how-stable-is-a-gap-of-375-percentage-points) treats each training seed as one independent repetition. After correction for eight planned comparisons, the adjusted p-values were 0.0820 for ACT and 0.0625 for Diffusion Policy. Both exceed the 0.05 significance threshold.

## Installation

Use Python 3.12 on macOS or Linux. Run the examples from the repository root.

```bash
git clone https://github.com/caiyongxiang240/RoboDataKit.git
cd RoboDataKit
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The base package uses NumPy and PyArrow. All three examples below run on a local CPU. Use fresh output paths when repeating them. The [examples guide](examples/README.md) lists the additional packages for video, training, simulation and deployment.

## Getting started

### Recompute the grasp results

```bash
robodatakit study-report reference/study-grasp.json --output lab14/reference
```

Open `lab14/reference/report.html`. Select **ACT**, **Standard** and **Camera lag of 2 frames**. Each row represents one training seed. Select a cell to inspect contact and lift for one matched pair. The command verifies the [saved trials](reference/study-grasp.json) and recomputes the statistics. To train the policies again, follow the [training protocol](STUDY.md#7-repeat-the-training-experiment).

### Check a dataset

```bash
python examples/make_demo.py demo-ok
robodatakit check demo-ok
```

The example creates three LeRobot v3 demonstrations. The validator checks metadata and numeric frame tables. You can read the same report in Python.

```python
from robodatakit import check

report = check("demo-ok")
print(report["status"], report["episodes_seen"], report["rows_read"])
# PASS 3 18
```

A valid table can still contain unusual motion. The [user guide](GUIDE.md) follows two gripper alerts at frame 126 of a [public SO-101 robot arm recording](reference/SO101-NOTICE.md) through synchronized camera views and a simulated review.

### Run a closed-loop comparison

In a closed loop, the robot observes the consequences of each action before choosing the next one. The [mobile simulator](CLOSED_LOOP.md) compares a robot that keeps its initial heading with one that turns as a person moves.

```bash
robodatakit scenario-eval examples/scenario_plan.json --output lab22-rules
```

Open `lab22-rules/scene-01.html` and select **Next loss**. At 5.80 seconds the first robot loses the person. The second keeps the person in view.

Across [six simulated scenes](reference/scenario-lab.json), the fixed controller passed the stopping distance check in two scenes and the pursuit controller in five. Replaying [measured robot body tilt](reference/scenario-gait.json) in the same simulation changed those counts to two and four.

## Architecture

The unit of data is a **decision**. It links a command to the state and camera observations available when the robot acted. An episode groups decisions from one demonstration. The package preserves episode boundaries when it selects examples, assembles training sequences and evaluates predictions.

| Modules in `robodatakit` | Responsibility |
|---|---|
| [`conversion`](robodatakit/conversion.py) | Align camera frames and commands across [recording formats](CONVERSION.md) and [verify each exported decision](INTEROP.md). |
| [`audit`](robodatakit/audit.py) · [`review`](robodatakit/review.py) | Locate suspect frames and show the corresponding motion and camera evidence. |
| [`clean`](robodatakit/clean.py) · [`curation`](robodatakit/curation.py) | Rebuild continuous episodes and keep fragments of the same source in one split. |
| [`training`](robodatakit/training.py) · [`visual`](robodatakit/visual.py) | Train PyTorch policies from joint states or synchronized camera views. |
| [`vision_corpus`](robodatakit/vision_corpus.py) · [`vla`](robodatakit/vla.py) | Adapt vision-language-action models such as [OpenVLA and SmolVLA](VLA.md) to predict actions from images and instructions. |
| [`study`](robodatakit/study.py) · [`scenario_eval`](robodatakit/scenario_eval.py) | Compare matched grasps or evaluate tracking, loss and recovery. |
| [`batch`](robodatakit/batch.py) · [`streaming`](robodatakit/streaming.py) | Publish versioned collections and distribute training examples across PyTorch workers. |
| [`deployment`](robodatakit/deployment.py) · [`feedback`](robodatakit/feedback.py) | Verify a stream-trained policy, serve a release and collect incidents for review. |

The [architecture guide](docs/architecture.md) traces the files that connect these modules. To follow one policy from training to deployment, [run the three linked examples](examples/README.md#from-training-to-monitoring). They track dataset versions and training parameters with MLflow and Weights & Biases, verify an exported model and evaluate a candidate trained on reviewed corrections.

### Processing larger collections

Workers can convert recordings on one machine or share verified results through [Ray and object storage](DISTRIBUTED.md). In a [local benchmark](INFRASTRUCTURE.md#6-measure-the-cost-of-recovery), four workers processed 256 recordings in a median of 4.26 seconds, compared with 10.15 seconds for one worker. Both produced the same dataset version. The [measurements](reference/batch-benchmark.json) cover three repetitions per configuration on one Apple Silicon machine.

## Contributing

Start with the [contributor guide](CONTRIBUTING.md) for environment setup, regression tests and pull requests. The [release history](CHANGELOG.md) describes compatibility across versions. The [roadmap](ROADMAP.md) outlines the next experiments.
