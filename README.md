# RoboDataKit

**Robot demonstration quality, curation and policy evaluation for LeRobot v3.**

Trace an anomalous action back to its camera frames, review it, rebuild the affected episodes and compare policies on held-out demonstrations and simulated grasps. Start with a local dataset. When a collection spans machines, distribute the conversion across workers and preserve the same dataset version.

[User guide](GUIDE.md) · [Batch processing](INFRASTRUCTURE.md) · [Distributed conversion](DISTRIBUTED.md) · [Data curation](CURATION.md) · [Vision and simulation](VISION.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

![MuJoCo grasp evaluation showing synchronized top and oblique cameras, object height, contact history and success rates](docs/grasp-evaluation.png)

## Try a dataset check

Run these commands from the repository root with Python 3.12 on macOS or Linux. The example creates a small synthetic dataset. No camera, GPU or credentials are required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_demo.py demo-ok
robodatakit check demo-ok
```

Expect three episodes, 18 frames and zero errors. To see a failure, run `python examples/make_demo.py demo-bad --broken` and then `robodatakit check demo-bad`. It identifies a nonfinite action and a repeated timestamp. The validator returns `0` for a completed check with no errors, `1` for data errors and `2` for an incomplete scan or output failure.

## From raw data to a policy

| Task | Commands | Implementation notes |
|---|---|---|
| Check tables and motion | `check`, `check --trajectory` | [Time series and anomaly detection](TRAJECTORY.md) |
| Review events against camera frames | `replay`, `review` | [Synchronized replay](REPLAY.md) · [Human review](REVIEW.md) |
| Trim and rebuild episodes | `clean` | [Video segments, indices and frame lineage](CLEAN.md) |
| Measure quality and coverage | `score`, `analyze` | [Quality dimensions](QUALITY.md) · [Trajectory diversity](DISTRIBUTION.md) |
| Select training data | `curate` | [Deduplication, grouped holdouts and sampling](CURATION.md) |
| Train state policies | `train`, `benchmark`, `evaluate` | [Sequence replay, checkpoints and validation](TRAINING.md) |
| Compare visual policies | `grasp-demo`, `vision-prepare`, `vision-train`, `vision-eval` | [Causal RGB alignment, ACT and diffusion](VISION.md) |
| Convert recordings | `convert`, `verify-conversion` | [HDF5 and LeRobot](CONVERSION.md) · [ROS 2 and RLDS](INTEROP.md) |
| Annotate video | `annotate`, `finalize-annotation`, `annotation-stats` | [Keyframes and human review](ANNOTATION.md) |
| Measure training effects | `study`, `study-report` | [Matched grasp trials and paired inference](STUDY.md) |
| Publish a versioned collection | `batch`, `batch-verify`, `batch-diff`, `batch-select` | [Parallel processing, recovery and benchmarks](INFRASTRUCTURE.md) |
| Recover on another machine | `s3-stage`, `ray-batch`, `s3-verify`, `s3-fetch` | [Shared checkpoints and distributed scheduling](DISTRIBUTED.md) |
| Stream decisions to training processes | `stream-pack`, `stream-publish`, `stream-train`, `stream-benchmark` | [Shards, prefetch and gradient averaging](STREAMING.md) |
| Track, compare and reproduce policies | `stream-train --experiment`, `experiment-compare`, `experiment-reproduce` | [Experiment tracking and model versions](EXPERIMENTS.md) |
| Export, verify and serve a policy | `deploy-export`, `deploy-verify`, `deploy-benchmark`, `deploy-serve` | [Policy deployment and inference](DEPLOYMENT.md) |
| Monitor a policy and learn from corrections | `feedback-profile`, `feedback-ros`, `feedback-inspect`, `feedback-review`, `feedback-train` | [Online monitoring and policy updates](FEEDBACK.md) |
| Adapt a policy to instructions | `vla-train`, `vla-predict`, `vla-grasp` | [OpenVLA, SmolVLA and low-rank adaptation](VLA.md) |
| Test search and recovery | `scenario`, `scenario-replay`, `vla-scenario-demo`, `vla-scenario` | [Closed-loop simulation](SCENARIO.md) |

## Resume a conversion

Each recording has its own checkpoint. The example creates eight small two-camera recordings. Process two of the four shards, then run the full plan. The second run verifies and reuses the first four conversions before publishing a version of the complete collection.

```bash
python -m pip install ".[convert]"
python examples/make_batch_demo.py lab15/input
robodatakit batch lab15/input/plan.json --store lab15/store --workers 2 --shard-size 2 --max-shards 2
robodatakit batch lab15/input/plan.json --store lab15/store --workers 2 --shard-size 2
robodatakit batch-verify lab15/store
```

The [infrastructure chapter](INFRASTRUCTURE.md) shows how to replace one field mapping, inspect the resulting change and recover a previous version. The included [benchmark](reference/batch-benchmark.json) records elapsed time, throughput and memory use for serial and parallel conversion, restart and cache reuse.

What happens if the original worker disappears with its local disk? The [distributed example](DISTRIBUTED.md) replaces a worker after two conversions. Ray assigns the remaining work to new nodes. The workers retrieve verified results from shared object storage and reproduce the local version. The example runs on one machine with an emulated Amazon Simple Storage Service (S3) endpoint.

```bash
python -m pip install ".[convert,distributed,emulator]"
python examples/ray_lab.py lab16
robodatakit batch-verify lab16/restored
```

## Train from a shared collection

The [streaming example](STREAMING.md) follows 24 decisions from a verified collection to two training processes. One process receives 14 decisions and the other receives 10. Inspect `lab17/two-ranks/report.json` to see how they complete four synchronized updates.

```bash
python -m pip install ".[convert,streaming,emulator]"
python examples/stream_lab.py lab17 --recordings 4 --frames 6 --shard-size 5
```

The [loader benchmark](reference/stream-benchmark.json) compares cold and repeat reads with different prefetch settings. Each pass checks that every decision appears exactly once.

## Trace a model version to its training run

What changes when a policy takes a larger optimization step? The [experiment guide](EXPERIMENTS.md) uses the same 24 decisions to train two policies at different learning rates. It registers both versions in a local MLflow database, records the measurements with Weights & Biases in offline mode and repeats the second run from its original seed.

```bash
python -m pip install ".[convert,streaming,experiments]"
python examples/experiment_lab.py lab18
```

Open `lab18/comparison/index.html` to inspect the loss curves, the one setting that changed and the weights shared by the candidate and its replay. The [recorded results](reference/experiment-lab.json) include prediction checks for both model versions.

## Verify a policy before switching versions

Does the deployed policy still predict the same actions? Use the two versions registered above. The [deployment guide](DEPLOYMENT.md) exports each policy to the Open Neural Network Exchange (ONNX) format, checks every predicted command against PyTorch and switches a running FastAPI service between the two versions.

```bash
python -m pip install ".[deploy]"
python examples/deployment_lab.py lab18 lab19
```

Compare the [recorded measurements](reference/deployment-lab.json) with `lab19/results.json`. The example times model execution and the full local request separately. The guide also shows how to compile and verify a TensorRT engine on an NVIDIA graphics processor.

## Follow a change in camera lighting

A model can pass every conversion check and still see a different scene after deployment. The [monitoring guide](FEEDBACK.md) changes the lighting in one camera, saves the affected decisions and trains a candidate on reviewed commands. Continue from the two examples above.

```bash
python -m pip install ".[feedback]"
python examples/feedback_lab.py lab18 lab19 lab20
```

The [recorded experiment](reference/feedback-lab.json) holds out two complete synthetic sessions. Their average command error falls from 0.1415 to 0.0597 radians. The guide then connects the same monitor to Robot Operating System 2 (ROS 2), collects metrics with Prometheus and displays them in Grafana.

## Reproduce the grasp experiment

Use an OpenGL-capable environment. See the [setup guide](VISION.md) for headless Linux. The default benchmark trains small CPU models on generated demonstrations.

```bash
python -m pip install -c reference/vision-py312.txt ".[vision,sim,curate]"
robodatakit grasp-demo --output lab10
robodatakit vision-train lab10 --plan examples/vision_grasp.json --output runs/grasp
python examples/paired_grasp.py lab10 > runs/paired.json
```

Open `runs/grasp/report.html` locally to inspect one training seed, frame by frame. The paired experiment compares the following ACT-style policies over **three training seeds** using the same 20 scenes per domain. A successful grasp requires bilateral contact and at least 8 cm of lift throughout the final 0.4 seconds, with no contact loss after acquisition.

| Policy input | In-domain success | Shifted object positions |
|---|---:|---:|
| Joint state and control phase | 21.7% | 0.0% |
| State, phase and top camera | 93.3% | 40.0% |
| State, phase and both cameras | 95.0% | 25.0% |

The top view supplied object position information missing from the initial joint state. The second camera gave little improvement in-domain and lower mean success on shifted positions. The direction of the difference varied across seeds. See the [experimental protocol and limitations](VISION.md) before interpreting the results.

These figures come from a simulated Cartesian gripper lifting a cube. The separate [SO-101 data example](reference/SO101-NOTICE.md) measures offline action prediction only. The repository contains code, configuration and example summaries. Raw videos, training snapshots and model weights are excluded.

## Change the instruction

What should a robot do when the person it was approaching walks out of view? The [language experiment](VLA.md) starts two trials with identical observations and different instructions. The [simulator](SCENARIO.md) recomputes what the robot sees after each move. Replay the first trial with the path and tracking state beside the camera view.

```bash
python -m pip install ".[vla,sim,replay]"
OMP_NUM_THREADS=1 python examples/vla_lab.py lab21
robodatakit scenario-replay lab21/approach.json --overview --output lab21/approach.mp4
```

The example trains a small CPU policy. The guide shows how to use local OpenVLA and SmolVLA checkpoints with the same observations and evaluation protocol.

## Development

```bash
python -m pip install -c reference/vision-py312.txt ".[analysis,curate,convert,rosbag2,train,vision,sim,dev]"
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

The [CI workflow](.github/workflows/ci.yml) checks Python 3.11 and 3.12. The 3.12 job also runs CPU training, MuJoCo rendering and a live ROS 2 prediction. Separate jobs verify alert rules, query the Grafana dashboard and exercise OpenVLA and SmolVLA with miniature models. Tests for missing optional dependencies skip automatically. Data provenance and licensing for the SO-101 examples are documented [separately](reference/SO101-NOTICE.md).
