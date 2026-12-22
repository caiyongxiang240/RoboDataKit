# RoboDataKit

**Robot demonstration quality, curation and policy evaluation for LeRobot v3.**

Trace an anomalous action back to its camera frames, review it, rebuild the affected episodes and compare policies on held-out demonstrations and simulated grasps. The data tools run locally and keep the original dataset intact.

[中文指南](GUIDE.zh-CN.md) · [Data curation](CURATION.md) · [Vision and simulation](VISION.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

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

## Development

```bash
python -m pip install -c reference/vision-py312.txt ".[analysis,curate,train,vision,sim,dev]"
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

The [CI workflow](.github/workflows/ci.yml) checks Python 3.11 and 3.12. The 3.12 job also runs CPU training and MuJoCo rendering. Tests for missing optional dependencies skip automatically. Data provenance and licensing for the SO-101 examples are documented [separately](reference/SO101-NOTICE.md).
