<h1 align="center"><img src="docs/mark.svg" width="34" alt=""> RoboDataKit</h1>

<p align="center"><strong>Data curation and policy evaluation for robot learning</strong></p>

<p align="center">
  <a href="#installation">Quickstart</a> ·
  <a href="GUIDE.md">Guide</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="BENCHMARK.md">Mobile benchmark</a> ·
  <a href="#experimental-results">Results</a>
</p>

RoboDataKit is a Python toolkit for studying **how training data shapes robot behavior**. Align camera streams with robot commands, trace training examples back to their source recordings, and build versioned datasets. Then change one aspect of the data, train policies under matched conditions, and compare their behavior in the same simulated scenes.

| [Review a slip](ANNOTATION.md) | [Evaluate a grasp](VISION.md) | [Recover a track](CLOSED_LOOP.md) |
|:---:|:---:|:---:|
| [![An orange cube slips from a raised gripper between frames 29 and 34.](docs/slip.gif)](ANNOTATION.md) | [![A visual policy maintains contact with both fingers as it lifts a cube 11.2 cm in MuJoCo.](docs/grasp.gif)](VISION.md) | [![A mobile robot loses the person at 5.80 seconds, turns, and recovers the track at 8.87 seconds.](docs/tracking.gif)](CLOSED_LOOP.md) |

The [three simulations](examples/README.md#rebuild-the-task-gallery) show how to check a label against a scripted slip, verify that a learned policy maintains its grip, and measure how long a mobile robot takes to find a person again.

## Architecture

The basic unit of data is a **decision**. Each decision pairs a requested action with the observations available when the policy began to compute it. A camera can capture an image before a decision and deliver it afterward. When a recording includes both times, the [simulator replay](TRAJECTORIES.md) checks delivery as well as capture.

### From recordings to training sets

| Component | What it preserves |
|---|---|
| [Recording adapters](robodatakit/conversion.py) | A common representation connects [LeRobot v3 and HDF5](CONVERSION.md) with [Reinforcement Learning Datasets and Robot Operating System 2 (ROS 2) bags](INTEROP.md). Conversion reopens each export to verify timing, values, and images. |
| [Review and cleaning](REVIEW.md) | Synchronized video and joint trajectories locate suspect intervals. [Trimming](CLEAN.md) keeps continuous segments separate and records each retained frame’s origin in `lineage.parquet`. |
| [Dataset curation](CURATION.md) | Quality scores, trajectory similarity, and workspace coverage guide selection. Related fragments stay in one split. `curation.json` records which episodes enter `train/` and `validation/`. |
| [Closed-loop trajectories](TRAJECTORIES.md) | A decision links the exact camera and depth packets that reached the policy to a sequence of requested actions. Each training window stays within one episode. |

The [SO-101 walkthrough](GUIDE.md) follows a public robot arm dataset through these checks. All 11,939 frames pass structural validation. Two motion alerts in episode 1 lead to the same instant, frame 126, where the video helps a reviewer interpret the gripper’s deceleration.

### From training sets to behavior

An offline test compares predicted commands with recorded actions. In a **closed-loop test**, the policy controls the robot, so its output changes the next observation. RoboDataKit supports both kinds of evaluation.

- **Visual imitation learning.** [Prepare synchronized views](robodatakit/vision_data.py) and train PyTorch policies from images and joint states. The [MuJoCo grasping task](VISION.md) measures finger contact and sustained lift alongside prediction error.
- **Language-conditioned control.** [Adapt OpenVLA and SmolVLA](VLA.md) with low-rank updates to a pretrained model. The [mobile simulator](CLOSED_LOOP.md) evaluates how instructions, camera geometry, and body motion affect tracking and recovery.
- **Visual perception.** [Score person detections](PERCEPTION.md) on annotated camera footage. Use the observed pattern of missed detections to test when a simulated robot loses its target or stops at the wrong distance.
- **Multi-person tracking.** [Follow a designated person](IDENTITY.md) through a crossing. Compare motion and clothing cues on the same detections, then check which person the robot approaches after an occlusion.
- **Policy memory.** [Separate activity choice from steering](MEMORY.md). Train paired classifiers, compare them with a recovery rule and a vision-language-action model, and replay each decision under a controlled delay.
- **Policy iteration.** [Turn failures into training examples](MINING.md). Review one decision per distinct failure, retrain under a fixed budget, and check whether the new behavior helps when the person returns and when they leave.

### From training runs to releases

For larger collections, [Ray workers](DISTRIBUTED.md) reuse verified conversions through shared object storage. The [streaming loader](STREAMING.md) reads WebDataset archives from local storage or Amazon S3 and distributes samples across PyTorch workers. The stream manifest records both the collection version and the observation and action windows used for training.

The [deployment example](examples/README.md#from-training-to-monitoring) follows a policy trained on this stream. It records the run with MLflow and Weights & Biases, [checks the exported model](DEPLOYMENT.md) against PyTorch, and serves a version through FastAPI. A [ROS 2 monitor](FEEDBACK.md) records incidents for review while the existing controller drives the robot. Held-out sessions measure the effect of retraining with accepted corrections.

The [architecture guide](docs/architecture.md) maps each workflow to its files, interfaces, and verification steps.

## Installation

Use Python 3.12 on macOS or Linux. Run the examples from the repository root.

```bash
git clone https://github.com/caiyongxiang240/RoboDataKit.git
cd RoboDataKit
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The base package uses NumPy and PyArrow. The examples below run on a CPU. The [examples guide](examples/README.md) lists optional dependencies for video, training, and deployment. The [command reference](docs/README.md) describes each input and output.

## Getting started

### Inspect a dataset

Create three short LeRobot demonstrations and check their metadata, timestamps, and frame tables.

```bash
python examples/make_demo.py demo-ok
robodatakit check demo-ok
```

The check covers 18 frames in three episodes. Use the [Python interface](robodatakit/audit.py) to read the same result in a data pipeline.

```python
from robodatakit import check

report = check("demo-ok")
print(report["status"], report["episodes_seen"], report["rows_read"])
# PASS 3 18
```

### Compare two controllers

Run two controllers against the same moving target in six simulated scenes.

```bash
robodatakit scenario-eval examples/scenario_plan.json --output lab22-rules
```

Open `lab22-rules/scene-01.html` and select **Next loss**. The fixed controller loses the track at 5.80 seconds. Select **Next recovery** to see it reacquire the person at 8.87 seconds. The pursuit controller turns as the person moves and maintains the track throughout the scene.

### Trace a policy change through a closed loop

Compare two trained policies in 25 scenes. Each robot sees the consequences of its own actions. The [mobile benchmark](BENCHMARK.md) includes both policies and runs on a CPU.

```bash
python -m pip install '.[benchmark]'
robodatakit benchmark-run examples/benchmark.json --output lab30
robodatakit benchmark-verify lab30 --replay --reference reference/benchmark.json
```

Open `lab30/report.html` at the first disagreement. Both policies see the same distractor at four seconds. One turns and the other waits. Step forward one frame to see how that decision changes the next observation.

Did the robot actually turn? Run `robodatakit benchmark-audit lab30 --output lab31` and open `lab31/report.html`. The [integrity audit](INTEGRITY.md) traces a request through the controller and shows which test decisions repeat an earlier observation.

When could the robot tell a return from a departure? The [paired scenes](OBSERVABILITY.md) keep the policy fixed and change what happens behind a screen. [Replay both views](examples/README.md#compare-two-futures-behind-the-same-screen) to find the first image that reveals the difference and the first decision that can use it.

How long should the robot wait for that evidence? [Compare three ways to choose a recovery timer](examples/README.md#choose-a-recovery-timer). Each run allows 12 attempts to reach more returning people while preserving timely turns after a departure.

Once the timer expires, which way should the robot turn? [Replay the same crossing from both sides](examples/README.md#choose-when-and-where-to-turn) and watch how the person’s last few steps change the robot’s search.

What if two people wearing the same shirt come into view? [Compare waiting with turning for another look](examples/README.md#decide-whom-to-follow-after-an-interruption). The replay shows which observations let the robot identify the person it was following.

Does the robot still recognize the person when the camera moves with each step? [Change the sensor model](examples/README.md#test-identity-decisions-with-measured-sensor-errors) and follow a missed detection from the camera view to the next command.

## Experimental results

### Does camera timing affect grasp success?

We trained two policy architectures under six data conditions with 12 random seeds in a [controlled MuJoCo study](STUDY.md). Each of the **144 training runs** produced a policy that attempted 24 grasps, for **3,456 simulated grasps** in total.

The timing comparison changed only the training images. Each pair of policies shared the same 48 demonstrations, initial weights, and training budget. The control policy saw images from two frames (200 milliseconds) earlier. Success required uninterrupted contact after both fingers touched the cube and a lift of at least 8 cm for the final 0.4 seconds.

The table reports successful grasps at the 12 standard cube positions across all 12 training seeds. The [experiment records](reference/README.md) also include 12 positions near the edge of the workspace.

| Policy | Delayed images | Aligned images | Difference |
|---|---:|---:|---:|
| Action Chunking Transformer (ACT) | 53/144 (36.8%) | 107/144 (74.3%) | **+37.5 percentage points** |
| Diffusion Policy | 0/144 (0.0%) | 15/144 (10.4%) | **+10.4 percentage points** |

The ACT results favored alignment in nine seed pairs and delay in two, with one tie. The [paired analysis](STUDY.md#6-how-stable-is-a-gap-of-375-percentage-points) treats each training seed as an independent repetition. After correction for eight planned comparisons, neither timing result met the 0.05 significance threshold.

[![Successful ACT grasps by training seed. Alignment yielded 11 more successes with seed 102 and two fewer with seed 110.](reference/grasp-alignment.svg)](STUDY.md)

Recompute the statistics from the [saved trials](reference/study-grasp.json) with the base package.

```bash
robodatakit study-report reference/study-grasp.json --output lab14/reference
```

Open `lab14/reference/report.html`. Select **ACT**, **Standard**, and **Camera lag of 2 frames**. Choose a pair to inspect finger contact and lift, or [repeat the training experiment](STUDY.md#7-repeat-the-training-experiment).

### Additional benchmarks

| Experiment | Observation |
|---|---|
| [Parallel conversion](INFRASTRUCTURE.md#6-measure-the-cost-of-recovery) | Four workers converted 256 synthetic recordings in 4.26 seconds, compared with 10.15 seconds for one worker. Both produced the same dataset version. Times are medians of three runs on one Apple Silicon machine. |
| [Mobile tracking](CLOSED_LOOP.md) | The pursuit controller passed the stopping distance check in five of six simulated scenes. Replaying measured body tilt reduced that count to four. The fixed controller passed in two scenes under both conditions. |
| [Failure analysis](FAILURES.md) | After three missed observations, the fixed controller refreshed its heading and reached the verified stopping range in 23 of 54 simulations. Keeping the previous heading reduced that count to zero. |
| [Sensor timing](LATENCY.md) | With fixed steering, a 100 ms inference delay yielded 42 verified arrivals in 126 simulations. A 100 ms command delay yielded 50. Only inference occupied the policy worker. |
| [Training windows](TRAJECTORIES.md) | Across 10,810 decisions, selecting the latest exposure would use 3,350 color images and 3,350 depth readings still in transit. Replaying packet delivery eliminated all 6,700 premature selections. |
| [Person detection](PERCEPTION.md) | On a held-out street video the detector matched 918 of 1,156 annotated person boxes and produced 75 extra boxes. In a separate simulation, a box with 97.7% overlap still led to a 1.02 m range error. |
| [Target identity](IDENTITY.md) | Matching appearance restored the original track in 5 of 15 gaps on street footage, compared with 4 for motion alone. Across 144 simulated approaches, the nearest-person rule stopped at the wrong person in 32 of its 48 runs. |
| [Policy memory](MEMORY.md) | Three classifiers with two seconds of history matched all 509 validation labels. With fixed steering, each timed out after a long occlusion. With pursuit, all three reached the intended person. |
| [Failure mining](MINING.md) | Two corrections from simulated interventions raised verified arrivals from 48/54 to 54/54 on reserved paths. When the person left permanently, searches fell from 18/18 to 6/18. The gains came from two paths, one with a repeated observation window. |
| [Closed-loop policy evaluation](BENCHMARK.md) | Across seven reserved sessions with changes in visibility, identity and delay, verified arrivals rose from 15/36 to 21/36. Excluding the session with a repeated input gives 15/30 and 18/30. Both policies spent 222 control ticks approaching the wrong person. |
| [Paired scenes and observability](OBSERVABILITY.md) | The robot received different observations in 136 of 144 development pairs. When the screen cleared at four seconds, a 60 ms sensor delay moved the first policy call with different inputs from four to five seconds. |
| [Policy search under a fixed budget](SEARCH.md) | On 24 validation pairs, a timer found by random search reached the returning person without approaching a distractor in 18 cases. The original policy and each finalist proposed by the language model did so in 12. Each met the search deadline on all 24 departures. |
| [Active perception and policy memory](ACTIVE.md) | With fixed steering and no inference delay, the selected timer produced 60 clean arrivals in 72 trials. Choosing the turn direction from recent sightings raised the count to 66. All six gains came from one of four validation sessions. Adaptive timing reduced the mean time to turn after departure from 3.10 to 1.975 seconds. |
| [Identity uncertainty and target re-identification](REID.md) | At a confidence threshold of 0.70, turning for another view raised clean arrivals from 12 to 24 in 44 simulated returns. All 12 gains came from people near the edge of the camera view. Across all 80 primary episodes, the robot accepted matches in 19.5% of frames with detections from screen closure onward, below the 20% coverage requirement. |
| [Sensor modeling and simulation fidelity](FIDELITY.md) | On new paths, active observation produced 19 clean arrivals in 32 simulated returns with camera tilt alone. With detection and depth errors added, the robot detected the target in all 32 returns, confirmed its identity in nine and completed no arrivals. |
| [Reviewed corrections](FEEDBACK.md) | After retraining with reviewed corrections, mean absolute command error fell from 0.1415 to 0.0597 radians across two held-out synthetic sessions. |

## Contributing

[![Continuous integration](https://github.com/caiyongxiang240/RoboDataKit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/caiyongxiang240/RoboDataKit/actions/workflows/ci.yml)

The [contributor guide](CONTRIBUTING.md) covers development setup, regression tests, and pull requests. See the [release history](CHANGELOG.md) for compatibility and the [roadmap](ROADMAP.md) for planned experiments.
