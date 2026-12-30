# Running the examples

[Overview](../README.md) · [Command reference](../docs/README.md) · [Architecture](../docs/architecture.md) · [Experiment records](../reference/README.md)

Run these commands from the repository root in a Python 3.12 environment. The [installation steps](../README.md#installation) install the base package. Use fresh output paths to preserve previous results. Each example below generates its own inputs except where a sequence explicitly reuses earlier outputs.

## Start with a local experiment

The base package can validate a small recording, recompute the statistics of a completed study or simulate new trajectories. Choose one of the following entry points.

| Question | Run | Inspect |
|---|---|---|
| What does a failed check identify? | `python examples/make_demo.py demo-bad --broken` followed by `robodatakit check demo-bad` | A nonfinite action and a repeated timestamp. The expected exit code is 1. [Dataset checks](../AUDIT.md) |
| How did camera timing affect the grasp? | `robodatakit study-report reference/study-grasp.json --output lab14/reference` | `lab14/reference/report.html` contains the matched trials. [Study design](../STUDY.md) |
| How does the same comparison vary by training seed? | `python examples/plot_alignment.py --output alignment.svg` | Compare the generated figure with the [reference chart](../reference/grasp-alignment.svg). |
| Can the robot find the person again? | `robodatakit scenario-eval examples/scenario_plan.json --output lab22-rules` | Open `lab22-rules/scene-05.html` and select **Next loss**. [Recovery rules](../CLOSED_LOOP.md) |
| Why does the robot stop early? | `robodatakit failure-study examples/failure_smoke.json --output lab23-small` | Open `lab23-small/report.html`. Choose **Heading** to inspect the turn at frame 83, then [reproduce the full study](../FAILURES.md#repeat-the-full-study). |
| What changes when a command arrives late? | `robodatakit latency-study examples/failure_smoke.json --profiles examples/latency_profiles.json --output lab24-small` | Open `lab24-small/report.html`. Compare **Inference 100 ms** with **Command 100 ms** during the [same crossing](../LATENCY.md). |
| Which observations can a policy use for training? | `python examples/trajectory_lab.py lab25` | [Build and reopen 10,810 decision windows](../TRAJECTORIES.md), then reproduce the [timing figure](plot_window.py). |
| When does a missed detection change the path? | `robodatakit perception-study lab25/dataset --calibration reference/camera-detection.json --output lab26` | [Compare 216 approaches](../PERCEPTION.md) after building the training windows above. |
| How often does a person detector miss someone? | `python examples/camera_lab.py lab26-camera --weights lab26-camera/ssdlite.pth --output lab26-camera/benchmark.json` | [Prepare the two videos and weights](../PERCEPTION.md#repeat-the-camera-measurements), then evaluate the detector at a fixed threshold. |
| Does a track survive an interruption? | `python examples/identity_lab.py lab26-camera --weights lab26-camera/ssdlite.pth --output lab27-camera.json` | [Compare track assignments](../IDENTITY.md) using the two recordings and weights from the preceding example. |
| Does the robot still follow the intended person? | `robodatakit identity-study --output lab27` | [Replay paired crossings](../IDENTITY.md) in an offline viewer. Each run supports independent verification. |
| Does memory improve recovery? | `python -m zipfile -e reference/memory-activities.zip lab28-data` followed by `robodatakit memory-study lab28-data --recording reference/memory-smolvla.json --output lab28` | [Compare two classifiers, a recovery rule and recorded SmolVLA proposals](../MEMORY.md) under matched steering and delay. |
| Which failed decisions help at the next crossing? | Use the [three study commands](../MINING.md#reproduce-the-comparison). Run `python examples/mining_cluster.py lab29-cluster --workers 2` to exercise recovery separately. | [Review failed proposals](../MINING.md), measure search after departure, and verify that a replacement worker reuses published evidence. |

## Compare two mobile policies

The [scenario plan](benchmark.json) pairs the original and retrained [policies](benchmark_models.json) on 25 scenes. The default run uses training seed 29. Replay all 50 episodes and compare the scores with the [saved results](../reference/benchmark.json).

```bash
python -m pip install ".[benchmark]"
robodatakit benchmark-run examples/benchmark.json --output lab30
robodatakit benchmark-verify lab30 --replay --reference reference/benchmark.json
```

Open `lab30/report.html` and select `screen-1`. Under **First differences**, choose **Request**. At 4.00 seconds, the original policy starts searching while the retrained policy waits. Choose **Observation** to see how their views diverge one frame later. [Closed-loop policy evaluation](../BENCHMARK.md) follows that decision through the test results across all three training seeds.

Follow a policy request through delivery and measured motion. The [integrity audit](../INTEGRITY.md) also checks which observation histories appear in the activity corpus. Open `lab31/report.html` to inspect a match.

```bash
python -m zipfile -e reference/memory-activities.zip lab31-data
robodatakit benchmark-audit lab30 --corpus lab31-data --output lab31
robodatakit benchmark-audit-verify lab31
```

The [SmolVLA example](bench_smol.py) runs a local vision-language-action model on two development cases. See the [adapter setup](../BENCHMARK.md#run-a-vision-language-action-model) for the checkpoint and training data.

The [local profiler](bench_profile.py) measures the time spent at each stage of a trial. The [distributed example](bench_cluster.py) compares serial and parallel results before and after replacing a Ray worker node. Both examples run on a single machine.

```bash
python examples/bench_profile.py examples/benchmark.json --output lab30-profile
python -m pip install ".[benchmark,distributed,emulator]"
python examples/bench_cluster.py examples/benchmark.json lab30-cluster --workers 2
```

## Compare two futures behind the same screen

In one scene the person continues walking behind a screen. In the other the person leaves. Both robots use **History**, the original policy trained with seed 29. It reads up to two seconds of observations at each decision. The [paired design](paired.json) repeats this comparison under 72 conditions in each of two development sessions.

To inspect the results immediately, download the `paired-observability` artifact from a successful [continuous integration run](https://github.com/caiyongxiang240/RoboDataKit/actions/workflows/ci.yml). Extract it and open `report.html`.

To reproduce the [saved results](../reference/observability.json), first rebuild the [three-seed audit](../INTEGRITY.md#reproduce-the-study). This supplies the 360 earlier development trials and the training examples for the overlap check.

```bash
python -m pip install ".[benchmark]"
python -m zipfile -e reference/memory-activities.zip lab32-data
robodatakit benchmark-run examples/benchmark.json --all-seeds --output lab32-source
robodatakit benchmark-audit lab32-source --corpus lab32-data --probes --output lab32-audit
```

Generate the paired scenes and compare the decision histories with the audit. The `--depth` option adds a separate study of depth measurements and sensor timing.

```bash
robodatakit pair-plan examples/paired.json --output lab32-plan
robodatakit pair-run lab32-plan --benchmark examples/benchmark.json \
  --audit lab32-audit --depth --output lab32
robodatakit pair-verify lab32 --replay --reference reference/observability.json
```

Open `lab32/report.html`. Set **Screen clears** to **4.00 s** and **Camera delay** to **0 ms**. Select **Observations differ** and **Policy inputs differ**. Both lead to frame 60. Change the delay to **60 ms**. The first different observation now arrives at frame 61, just after the policy call. The next call receives it at frame 75.

Under **Coverage**, set **Camera delay** to **0 ms**. Compare **Completed pairs** with **Different observations** in the **6.40 s** column. All 16 pairs finish and eight produce different observations. [Paired scenes and observability](../OBSERVABILITY.md) explains the other eight and shows how to reserve separate sessions for confirmation.

## Choose a recovery timer

When the robot loses a track, it can wait, scan for the person and pause between scans. The [search plan](search.json) gives each run 12 opportunities to choose those three durations. The [experiment protocol](program.md) defines what a language model may change. Use the [36 recorded proposals](../reference/search-agent.json) to repeat the adaptive searches offline.

Start with two proposals from the fixed grid. The second `search-run` command resumes the same study, completes the grid and runs three random and three adaptive searches. Validation compares the finalists and controls on separate paths.

```bash
python -m pip install ".[benchmark]"
robodatakit search-plan examples/search.json --benchmark examples/benchmark.json --output lab33-plan
robodatakit search-run lab33-plan --recording reference/search-agent.json --output lab33 --max-slots 2
robodatakit search-run lab33-plan --recording reference/search-agent.json --output lab33
robodatakit search-validate lab33
robodatakit search-verify lab33 --reference reference/search.json
```

Open `lab33/report.html`. Set **Restart seed** to **7** and select **Adaptive**. Compare trials 1 and 2. The second timer waits one extra policy call before scanning. Timely turns fall from six to zero across 12 departures. Trial 3 removes the initial wait and restores all 12 turns. Under **Budget axis**, switch from **Allocated episodes** to **Computed episodes** to see how much work the runs reuse. [Policy search under a fixed budget](../SEARCH.md) explains the selection rule and the separate confirmation step.

## Choose when and where to turn

The [active perception study](../ACTIVE.md) uses the person’s motion before an interruption to predict where to look. The [plan](active.json) reuses the development scenes from the timer search and adds four validation sessions. Run the study from the repository root.

```bash
python -m pip install ".[benchmark]"
robodatakit active-study examples/active.json --output lab34 --workers 3
robodatakit active-verify lab34 --reference reference/active.json --workers 3
```

Open `lab34/report.html`. Set **Starting side** to **Right · alcove-a** and **Policy** to **Active**. Jump to **Track loss**, then **First sweep**. The robot predicts that the person has crossed to the left and turns left. Change **Starting side** to see the predicted bearing and measured turn reverse. Under **Ablations**, compare **Timing only** and **Direction only** with **Active**. Which change accounts for the six additional arrivals?

Add `--replay` to the verification command to repeat the simulations.

## Decide whom to follow after an interruption

A person disappears behind a screen. A second person wearing the same shirt remains visible. The [identity study](../REID.md) lets the robot wait, follow the visible person or turn to look for the one it lost.

```bash
python -m pip install ".[benchmark]"
robodatakit reid-study examples/reid.json --output lab35 --workers 3
robodatakit reid-verify lab35 --reference reference/reid.json --workers 3
```

Open `lab35/report.html`. Choose **Edge · Identical shirts · Return** and **Observe**. Select **Screen clears**, then **First match**. The robot identifies the person at frame 71 and begins to approach at frame 75. Repeat the crossing with **Abstain** to see why waiting leaves the person outside the image. Switch to **Fused** to see what happens when the robot must select someone from the detections it has.

For a separate measurement on annotated video, [prepare the two recordings and detector weights](../PERCEPTION.md#repeat-the-camera-measurements). The following command computes Higher Order Tracking Accuracy across 19 overlap thresholds. Compare detection accuracy and the consistency of track assignments in the [camera results](../reference/reid-camera.json).

```bash
python examples/identity_lab.py lab26-camera --weights lab26-camera/ssdlite.pth --hota --output lab35-camera.json
```

## Test identity decisions with measured sensor errors

The [sensor study](../FIDELITY.md) asks whether turning for another view still helps when the camera tilts with each step. The [plan](fidelity.json) uses published profiles of [body motion](../reference/fidelity-motion.json), [detection errors](../reference/fidelity-detector.json) and [depth errors](../reference/fidelity-depth.json). Run the study from the repository root with a new output directory.

```bash
python -m pip install '.[benchmark]'
robodatakit fidelity-study examples/fidelity.json --profiles reference --output lab36 --workers 3
robodatakit fidelity-verify lab36 --reference reference/fidelity.json --workers 3
```

Open `lab36/report.html`. In **Replay**, follow the same scene under **Rigid camera** and **Combined model**. In **Policies**, compare **Observe** with **Abstain** on familiar paths and then on new paths. In **Calibration**, compare each simulated measurement with the corresponding held-out observation.

A closed-loop comparison lets the robot move differently after the first disagreement. To isolate the effect on measurements, render episode 32 twice along its saved path. The original sensor samples detection errors independently over time. The second command uses the combined model, which can repeat a miss or a box displacement across consecutive images.

```bash
robodatakit fidelity-render lab36 --episode 32 --output lab36-frames
robodatakit fidelity-render lab36 --episode 32 --sensor Combined --output lab36-combined
```

Compare the detections at matching timestamps in `measurements.json`. Each detection carries a range estimate after the depth model applies its error. The arrays in `images.npz` contain the color images and ideal range images. These stay identical across the two renders because the camera follows the same path with the same tilt.

## Prepare a training set

The optional packages in the table correspond to installation extras. For example, `python -m pip install ".[replay]"` installs the video reader. Each chapter gives a complete command sequence starting with its input generator.

| Step | Input generator or plan | Extras | Inspect |
|---|---|---|---|
| Convert recordings | [Two-camera arrays](make_conversion_demo.py), [robot messages](make_interop_demo.py), [episode steps](make_rlds_demo.py) | `convert`, plus `rosbag2` or `rlds` for the corresponding format | [Image acquisition times](../CONVERSION.md) and [final observations](../INTEROP.md) |
| Find unusual motion | [Joint trajectory](make_motion_demo.py) and [axis limits](motion.json) | Base | [Intervals and thresholds](../TRAJECTORY.md) |
| Inspect an event | [Camera replay](make_replay_demo.py) and [review workspace](make_review_demo.py) | `replay` | [Synchronized frames](../REPLAY.md) and [review decisions](../REVIEW.md) |
| Trim reviewed episodes | [Two reviews](make_clean_demo.py) | `clean` | [Retained intervals and frame origins](../CLEAN.md) |
| Score and compare episodes | [Quality profiles](make_quality_demo.py) and [motion patterns](make_distribution_demo.py) | `score`, `analysis` | [Quality evidence](../QUALITY.md) and [coverage](../DISTRIBUTION.md) |
| Select demonstrations | [Training pool](make_curation_demo.py) and [selection plan](curate_demo.json) | `curate` | [Source groups and selected trajectories](../CURATION.md) |
| Describe a grasp | [Stable and interrupted grasps](make_annotation_demo.py) | `convert` | [Keyframes, annotations and review](../ANNOTATION.md) |

To inspect measured joint states and video, use the [SO-101 walkthrough](../GUIDE.md#reproduce-the-so-101-investigation). It downloads a pinned revision of a public dataset. The [data notice](../reference/SO101-NOTICE.md) distinguishes original observations from simulated review decisions.

## Train and evaluate a policy

| Experiment | Entry point | Evidence |
|---|---|---|
| Planar reaching | [Generate the reach task](make_reach_demo.py) and [train on eight demonstrations](../TRAINING.md#1-train-a-model-on-eight-demonstrations). | Compare offline prediction with the final distance and speed of the robot. |
| Visual grasping | Follow the [rendering setup](../VISION.md#set-up-simulation-and-training) and run the [paired camera comparison](paired_grasp.py). | Compare the same cube positions across camera configurations and training seeds. |
| Data quality | Start with the [small plan](study_smoke.json) before the [full study](study_grasp.json). | [Retrain the policies](../STUDY.md#7-repeat-the-training-experiment) and compare individual outcomes with the saved records. |
| Language and action | Install `.[vla,sim,replay]` and run `OMP_NUM_THREADS=1 python examples/vla_lab.py lab21`. | Compare `lab21/results.json` with the [reference policy](../reference/vla-lab.json). Grasp trials require the rendering setup above. |
| Mobile tracking | Install `.[vla,replay]` and run `OMP_NUM_THREADS=1 python examples/scenario_lab.py lab22`. | Compare six synchronized pages in `lab22/comparison` with the [recorded results](../reference/scenario-lab.json). |

The language and tracking examples train a small CPU policy. For pretrained models, use the separate [OpenVLA and SmolVLA environments](../VLA.md). Each integration requires its own versions of PyTorch and Transformers. To test measured body motion, follow the [Go2 conversion steps](../CLOSED_LOOP.md#reproduce-the-measured-orientation-experiment) with [`jeplo_motion.py`](jeplo_motion.py).

## Scale the data pipeline

| Experiment | Extras | Run and verify |
|---|---|---|
| [Restart a conversion](../INFRASTRUCTURE.md) | `convert,performance` | [Generate a batch](make_batch_demo.py), interrupt the plan and compare the published version with an uninterrupted run. |
| [Replace a worker](../DISTRIBUTED.md) | `convert,distributed,emulator` | `python examples/ray_lab.py lab16` restores a verified collection in `lab16/restored`. |
| [Train with two processes](../STREAMING.md) | `convert,streaming,emulator` | `python examples/stream_lab.py lab17 --recordings 4 --frames 6 --shard-size 5` records how the workers share 24 decisions in `lab17/two-ranks/report.json`. |

## From training to monitoring

These three examples form one experiment. Install their dependencies together in a fresh environment, then keep the generated directories in place. The scripts use a local MLflow registry and run Weights & Biases offline.

```bash
python -m pip install ".[convert,streaming,experiments,deploy,feedback]"
python examples/experiment_lab.py lab18
python examples/deployment_lab.py lab18 lab19
python examples/feedback_lab.py lab18 lab19 lab20
```

1. [Register and reproduce](../EXPERIMENTS.md) two policy versions. Open `lab18/comparison/index.html` to inspect the repeated run.
2. [Export and verify](../DEPLOYMENT.md) the registered versions. Check `lab19/results.json` for prediction differences after switching versions and rolling back.
3. [Review and retrain](../FEEDBACK.md) from the second release. Compare the candidate with its parent in `lab20/results.json` using two separate validation sessions.

## Rebuild the task gallery

The [homepage](../README.md) shows three independent simulations. The [gallery renderer](render_gallery.py) uses a scripted example, one recorded action sequence, and a mobile robot simulation. The grasp and tracking clips use different playback speeds. Each clip pauses at the final frame.

1. **Review a slip.** The [annotation example](make_annotation_demo.py) renders episode 1 from the side. The commanded gripper pose stays fixed while the cube slips between frames 29 and 34. The labels follow the scripted event.
2. **Evaluate a grasp.** The third case in the [visual policy plan](vision_grasp.json) trains an Action Chunking Transformer with two cameras. The renderer replays its first standard trial in MuJoCo at a higher image resolution. It checks lift and two-finger contact at every step, then checks the final outcome. The [camera timing study](../STUDY.md) uses a separate training plan.
3. **Recover a track.** In the [Cross left scene](scenario_plan.json), the arrow marks the robot, the gold dot marks the person, and the shaded area approximates the horizontal camera view. The fixed controller loses the track at 5.80 seconds and recovers it at 8.87 seconds. The world map shows the person even when the robot cannot detect them.

Follow the [visual training instructions](../VISION.md#set-up-simulation-and-training) to produce `runs/grasp/report.json`. From the repository root, render all three animations to a new directory.

```bash
python -m examples.render_gallery runs/grasp/report.json runs/gallery
```

Compare `slip.gif`, `grasp.gif`, and `tracking.gif` with the [published animations](../README.md). Training on a different machine can change the grasp trajectory. The renderer verifies the replay against the report you supply.
