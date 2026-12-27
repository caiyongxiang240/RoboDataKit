# RoboDataKit v0.9 · How much is a demonstration worth?

A robot must reach a target on a plane and come to rest. We generate 80 independent expert demonstrations and apply the [grouping procedure from the previous chapter](CURATION.md). We reserve 16 for validation and keep 64 training candidates. If we can afford to train on only **eight demonstrations**, which eight will help the robot stop at more distant targets?

We compare random selection with a greedy method called K-Center. At each step, K-Center selects the trajectory farthest from the current set. On targets outside the training region, the resulting eight demonstrations yield a mean success rate of **90.63%** across three training runs. Ten random subsets, each trained three times, average **81.82%**. Two of those subsets outperform K-Center. To understand this variation, we need to separate the effect of drawing a different subset from the effect of retraining on the same one.

We also need two measurements. **Offline error** compares predicted commands with the commands the expert issued along a recorded trajectory. In a **closed-loop trial**, the robot executes its own command, observes the result and chooses the next command. The planar task supports both measurements. The real SO-101 pick-and-place recordings support an offline comparison of joint commands.

## 1. Train a model on eight demonstrations

Run these commands from the repository root in Bash or zsh. The reference experiment uses Python 3.12, PyTorch 2.8.0 and NumPy 1.26.4 on one CPU thread. After installation, the planar experiment runs offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/training-py312.txt ".[train,curate,dev]"
python -m pip check
python examples/make_reach_demo.py lab09
robodatakit train lab09/subsets --config examples/train_reach.json --output runs/first
```

Open `runs/first/report.html`. Compare the first predicted command with the expert command at each decision, then examine the two paths the model followed. Each plot shows the first scene of a test suite. The success rate and mean final distance include every scene in that suite. The individual run view breaks down errors by forecast step and action axis and lists the trajectory identifiers.

This run uses eight demonstrations selected by K-Center. Write each run to a new directory outside the dataset to preserve earlier results.

| File | Purpose |
|---|---|
| `history.jsonl` | Tracks evaluations as training proceeds, one record per line |
| `latest.pt` | Stores the state needed to resume training. The writer replaces the previous checkpoint after completing a temporary file |
| `report.json` and `report.html` | Provide machine-readable results and an interactive report. Re-evaluation produces only these two files |

### Compare runs on the same scenes

One path can reveal how a robot missed a target. To attribute that failure to selection or training, hold one factor fixed and vary the other. These commands compare models, vary demonstration budgets and sampling methods, then measure sensitivity to the random subset.

```bash
robodatakit benchmark lab09/subsets --plan examples/bench_reach.json --output runs/Reach
robodatakit benchmark lab09/subsets --plan examples/bench_budget.json --output runs/Budget
python examples/random_sensitivity.py lab09/subsets > random_sensitivity.json
```

For a second experiment, use the `curated-so101` directory from the [curation tutorial](CURATION.md). Its `curation.json` records the sources of both partitions. The second command evaluates a simple baseline that holds every joint at its current position for six steps.

```bash
robodatakit benchmark curated-so101 --plan examples/bench_so101.json --output runs/SO101
python examples/copy_state_baseline.py curated-so101 --horizon 6
```

The three plans `bench_reach.json`, `bench_budget.json` and `bench_so101.json` specify 12, 36 and 12 runs respectively. The sensitivity experiment uses ten subsets and three training seeds per subset. A seed determines a stream of random numbers, so fixing a seed reproduces a particular draw or initialization. Selection seed 101 reproduces the random subset in the main experiment. The script retains the source identifiers and scores and removes the temporary weights on exit.

### Follow a demonstration through the implementation

The following functions trace a record from input validation to the final report.

| File | Entry points | Responsibility |
|---|---|---|
| `robodatakit/offline.py` | `_load` | Check the two exported partitions, frame provenance, robot identity and duplicate sequences |
| `robodatakit/training_data.py` | `load_data`, `subset`, `fit_stats` | Load the v0.8 export, select training episodes and fit the normalization parameters |
| `robodatakit/training_data.py` | `Windows.indices`, `SequenceReplay.draw` | Sample decision frames and retrieve past observations, future actions and validity masks |
| `robodatakit/bc_models.py` | `build_model`, `_loss`, `_predict` | Expose four models through a common prediction interface |
| `robodatakit/training.py` | `_one`, `benchmark`, `_load` | Optimize models, run paired comparisons, save and restore training state |
| `robodatakit/training_eval.py` | `offline_metrics`, `ChunkPolicy`, `rollout` | Compute errors in physical units and execute policies in closed loop |
| `robodatakit/reach.py` | `demonstrations`, `step_reach`, `evaluate_reach` | Generate expert demonstrations, simulate planar motion and evaluate two sets of new scenes |
| `robodatakit/training.html` | `renderOverview`, `renderSummary` | Display training curves, group means and sample standard deviations |
| `examples/` | `train_reach.json`, `bench_*.json` | Define reproducible experiment configurations |

## 2. Keep unselected demonstrations out of training

First recover episode boundaries. [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) can store several episodes in one Parquet shard. The trainer reconstructs each episode from its provenance records. For your own data, run [`robodatakit curate`](CURATION.md) to export separate training and validation partitions. The planar example performs this step automatically.

```text
lab09/
├── raw/                         80 expert demonstrations
└── subsets/                     Input to the training command
    ├── curation.json            Splits, scores, selection orders and action scales
    ├── train/                   64 episodes, 2,048 frames
    │   ├── meta/
    │   ├── data/
    │   └── robodatakit/lineage.parquet
    └── validation/              16 episodes, 512 frames, same layout as train/
```

Both directories may contain `episode_index=0`. Each index is local to its directory. The reader maps every frame back to its source episode before checking shared ancestry, collection groups, timestamps, robot type, frame rate, channel definitions and partition declarations.

Even after renumbering and retiming, a complete sequence of joint readings and actions may appear in both partitions. The reader recomputes fingerprints of the numeric sequences and stops training if it detects a complete copy. The [curation step](CURATION.md) groups partially overlapping and near-duplicate trajectories on the same side of the split.

### Fix the candidate pool before varying the budget

| Configuration | Selection from the exported `train/` directory |
|---|---|
| `method=full` | Use all exported training episodes, 64 for planar reaching and 10 for SO-101 |
| `method=random` | Generate one permutation with `selection_seed` and take the first N entries |
| Other methods | Take the first N entries of the corresponding `methods[].ids` in `curation.json` |

Export the complete deduplicated pool before comparing methods so every candidate remains available. After selection, the trainer sorts episodes by source identifier. Two methods that choose the same set therefore present episodes in the same order.

### Fit normalization separately for each budget

For each state and action axis, compute the population mean and standard deviation using only the selected episodes. Replace standard deviations below `1e-7` with 1.

$$
z_{td}=(x_{td}-\mu_{d,\mathrm{train}})/\sigma_{d,\mathrm{train}}.
$$

Fitting the mean on all 64 trajectories would leak information from the other 56 into the eight-demonstration experiment. Instead, select the episodes, count each real frame once, and only then construct overlapping windows. This order also prevents interior frames and repeated initial observations from receiving excess weight. Validation and inference reuse the training statistics.

This example constructs a four-frame history and a six-step target for each decision and samples a batch of 64 decisions.

```python
from robodatakit.training import settings
from robodatakit.training_data import load_data, subset, fit_stats, Windows, SequenceReplay

data = load_data("lab09/subsets")
cfg = settings({"method": "kcenter", "budget": 8})
ids, selected = subset(data, cfg)
stats = fit_stats(selected)
train = Windows(selected, stats, history=4, horizon=6)
val = Windows(data.validation, stats, history=4, horizon=6)
replay = SequenceReplay(train, mode="episode", seed=43)
obs, actions, valid = train.batch(replay.draw(64))
assert obs.shape == (64, 4, 6)
assert actions.shape == (64, 6, 2)
assert valid.shape == (64, 6)
print(ids, len(train), len(val))
```

The expected source identifiers are `[0, 5, 31, 35, 46, 55, 57, 59]`, with 256 training starts and 512 validation starts.

## 3. Turn a demonstration into training examples

Learning a control policy from expert actions is called **behavior cloning**. At decision time t the robot observes `q_t` and issues command `u_t`. If a device logs commands after execution, use the controller clock to reconstruct the original pairing first.

For an episode of length L, the input contains T observations ending at t. The target contains H actions beginning at t, an **action chunk**. A mask m marks actions that exist in the episode, with offsets h starting at zero.

$$
X_t=[q_{t-T+1},\ldots,q_t], \qquad
Y_t=[u_t,\ldots,u_{t+H-1}], \qquad
m_{t,h}=\mathbf 1[t+h<L].
$$

Consider L = 5, T = 4 and H = 6. Repeat the first observation when the history is short. A dash denotes a missing label that contributes nothing to the loss.

| Decision | Observation indices | Target indices | Validity mask |
|---|---|---|---|
| 0 | 0, 0, 0, 0 | 0, 1, 2, 3, 4, — | 111110 |
| 2 | 0, 0, 1, 2 | 2, 3, 4, —, —, — | 111000 |
| 4 | 1, 2, 3, 4 | 4, —, —, —, —, — | 100000 |

The implementation concatenates numeric rows and stores the start and length of every episode. It clips indices in local coordinates before adding the episode start and fills invalid actions with zeros in normalized units. A window therefore cannot reach the first frame of the next episode, even within a shared shard.

```python
import torch

def local_indices(t, length, first, history, horizon):
    # Each [B, 1] tensor gives the local time, episode length or global start.
    past = (t + torch.arange(1 - history, 1)).clamp_min(0)
    future = t + torch.arange(horizon)
    valid = future < length
    return first + past, first + torch.minimum(future, length - 1), valid
```

**Why predict six commands and execute one?** Forecasting a sequence teaches the model how actions evolve. Observing again after the first command lets it correct its next move using the actual position. The report separates first-step error from error across the full chunk.

### Which decisions enter training most often?

A replay sampler draws decision points from recorded demonstrations. Changing the sampler changes the relative frequency of observations in a batch. All four models share this interface.

| `replay` | Sampling rule | Intended weighting |
|---|---|---|
| `frame` | Draw uniformly from all real frames with replacement | Equal weight per time point |
| `episode` | Choose an episode uniformly, then a frame within it uniformly | Equal weight per episode regardless of length |
| `shuffle` | Visit every frame once before reshuffling | Complete coverage in each pass |

With episodes of lengths 10 and 90, `frame` selects the first episode 10% of the time and `episode` selects it 50% of the time. Validation always visits every real decision point.

## 4. Compare four interchangeable PyTorch models

Let B denote batch size, T history length, H forecast horizon, and Dq and Da the state and action dimensions. Each model takes a history of shape `[B,T,Dq]`. Its `predict(obs)` method returns normalized actions of shape `[B,H,Da]`. During training, `loss(obs, actions, valid)` also takes expert targets and a mask and returns a differentiable scalar. To add a model, subclass `ChunkModel` and register its name in `build_model` and the configuration validator.

### Direct prediction

The multilayer perceptron (MLP) flattens the history and passes it through two hidden layers of 64 units with Gaussian error linear unit (GELU) activations. Its output contains `H × Da` scalars.

The Transformer preserves time order. It projects each frame to 32 dimensions, adds learned position embeddings and combines the history with one layer of four-head self-attention. The last observation predicts the full action chunk. Every input is available by decision time, so attention can span the entire history.

Both models minimize mean squared error (MSE) over valid positions.

$$
\mathcal{L}_{\mathrm{MSE}}=
\frac{\sum_{b,h,d} m_{b,h}(\hat y_{b,h,d}-y_{b,h,d})^2}
{D_a\sum_{b,h}m_{b,h}}.
$$

Two samples with six and two valid time points on two axes give a denominator of 16. Averaging over all 24 entries, including padding, would dilute the loss for short trajectories.

### Different actions from similar observations

The [Action Chunking Transformer (ACT)](https://arxiv.org/abs/2304.13705) uses a latent variable to capture variation across demonstrations. This implementation uses a conditional variational autoencoder. During training a small MLP estimates the latent distribution from the history, padded expert actions and a mask. The mask distinguishes a genuine zero command from a missing label.

The network outputs mean μ and log variance ℓ. Training draws a sample z from this distribution. The loss combines the mean absolute error (MAE) on valid actions with a penalty that encourages a standard normal latent distribution.

$$
z=\mu+\exp(\ell/2)\epsilon,\quad
\epsilon\sim\mathcal N(0,I),\qquad
\mathcal L=\operatorname{MAE}_{m}+
\frac{\beta}{2B}\sum_{b,j}\left(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}\right).
$$

We use eight latent dimensions (`latent_dim=8`) and a penalty weight β of 0.01 (`kl_weight=0.01`). A single Transformer decoder layer learns one query per forecast offset and reads from the state sequence and the latent vector. During execution, the policy uses only observation history and sets the latent vector to the prior mean `z=0`.

### Generate an action sequence from noise

[Diffusion Policy](https://arxiv.org/abs/2303.04137) generates a chunk by gradually removing noise, conditioned on the observation history. Training samples a step k uniformly from 1 to K, with K = 8 by default. Adding Gaussian noise ε to the standardized expert chunk x₀ gives xₖ. Under the [velocity parameterization](https://arxiv.org/abs/2202.00512), the network predicts the combination vₖ below.

$$
\alpha_k=\cos(\pi k/2K),\quad \sigma_k=\sin(\pi k/2K),\quad
x_k=\alpha_k x_0+\sigma_k\epsilon,\quad
v_k=\alpha_k\epsilon-\sigma_k x_0.
$$

An MLP reads the history, noisy actions and a vector encoding the noise step. It minimizes the MSE of v on valid entries. Inference starts from Gaussian noise and follows the deterministic update of a [denoising diffusion implicit model (DDIM)](https://arxiv.org/abs/2010.02502).

$$
\hat x_0=\alpha_kx_k-\sigma_k\hat v,\quad
\hat\epsilon=\sigma_kx_k+\alpha_k\hat v,\quad
x_{k-1}=\alpha_{k-1}\hat x_0+\sigma_{k-1}\hat\epsilon .
$$

This update remains well defined as α approaches zero. The reverse process draws noise only at initialization. Evaluation fixes the random seed and samples one chunk per decision.

Each loss describes convergence under its own objective. To compare models, use command error on the common validation set and closed-loop success on the same scenes.

## 5. Resume an interrupted run

Continue in the Python session from Section 2 with `train`, `val`, `stats` and `replay`. Replace `mlp` with `transformer`, `act` or `diffusion` to switch models. The full `_one` routine also validates configuration, logs measurements, saves state and schedules evaluations.

```python
import torch
from robodatakit.bc_models import build_model
from robodatakit.training_eval import offline_metrics

torch.set_num_threads(1)
torch.manual_seed(42)
model = build_model("mlp", state_dim=6, action_dim=2, history=4, horizon=6)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
for step in range(1, 601):
    model.train()
    batch = train.batch(replay.draw(64))
    optimizer.zero_grad(set_to_none=True)
    loss = model.loss(*batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if step == 1 or step % 50 == 0:
        score = offline_metrics(model, val, stats, data.scale, seed=1234)
        print(step, loss.item(), score["nmae"], score["chunk_nmae"])
```

The sampler has already drawn one batch in Section 2. To match the command line step by step, recreate `SequenceReplay(train, "episode", 43)` before the loop and assign it to `replay`. Loss refers to the batch before the update, while validation uses the updated weights. The default schedule logs step 1, every 50 steps and the final step. Reporting the final checkpoint at a fixed budget avoids repeatedly using validation to select a checkpoint.

### Resume and re-evaluate

```bash
robodatakit train lab09/subsets --config examples/train_reach.json \
  --steps 200 --output runs/partial
robodatakit train lab09/subsets --resume runs/partial/latest.pt \
  --steps 600 --output runs/resumed
robodatakit evaluate lab09/subsets --checkpoint runs/resumed/latest.pt \
  --output runs/recheck
```

`--steps 600` sets the total number of updates. Resuming from step 200 runs 400 additional updates. The only permitted configuration change is an increase in the target step count beyond the completed steps. A run that ends between scheduled evaluations records an extra final measurement. Resuming removes that temporary point so the curve aligns with an uninterrupted run.

The [PyTorch checkpoint guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) explains how to store model and optimizer state. Reproducing the next batch also requires the training and sampling histories.

| Saved state | Consequence of omission |
|---|---|
| `model`, `optimizer`, `step` | Lost parameters or reset AdamW moment estimates |
| `rng` | Different ACT sampling noise or diffusion noise |
| `replay.rng`, `order`, `cursor` | A different batch order, particularly in shuffle mode |
| `stats`, `config`, `train_ids`, `validation_ids` | Possible changes to scaling or episode membership |
| `digest` | Undetected changes to input states, actions, times or features |
| `trace` | Loss of the earlier training curve |

Evaluation uses an independent random stream and restores training state on exit. A regression test trains a diffusion model with shuffled replay, comparing seven uninterrupted steps with four steps followed by a restart to step seven. On the same processor and software stack it compares weights, replay state, curves and metrics. The loader sets `weights_only=True`. Use trusted checkpoint files.

### Call a trained policy in Python

```python
import numpy as np
from robodatakit.training import load_policy
from robodatakit.reach import evaluate_reach

policy = load_policy("lab09/subsets", "runs/first/latest.pt")
state = np.array([[0, 0, 0, 0, 0.40, -0.25]], dtype=np.float32)
history = np.repeat(state[:, None, :], policy.history, axis=1)
chunk = policy.predict_chunk(history)
print(chunk.shape, chunk[0, 0])  # (1, 6, 2) in original units
policy.reset()
print(policy(history))           # (1, 2) for the first step
policy.reset()
print(evaluate_reach(policy, history=policy.history)["shifted"]["rate"])
```

Call `policy.reset()` at the start of each episode. This resets the policy random stream so trials share the same initial noise while successive decisions draw fresh noise. Reset the simulator separately. `load_policy` checks the channels, episode sources and normalization statistics against the original partitions.

## 6. Measure offline command error

A six-step forecast contributes only its first command to execution. To distinguish that error from errors farther ahead, first convert the predictions back to physical units by multiplying by the training action standard deviation and adding the mean.

Let e be the absolute difference between the prediction and expert command, with offset h = 0 for the command issued at decision time. Let N count validation decisions and D count action axes. Averaging first-step errors gives MAE. Dividing each error by the fixed axis scale from the curation configuration before averaging gives normalized mean absolute error (nMAE).

$$
\mathrm{MAE}_0=\frac1{ND}\sum_{i,d}e_{i,0,d},\qquad
\mathrm{nMAE}_0=\frac1{ND}\sum_{i,d}\frac{e_{i,0,d}}{s_d}.
$$

$$
\mathrm{nMAE}_{\rm chunk}=
\frac{\sum_{i,h,d}m_{i,h}e_{i,h,d}/s_d}{D\sum_{i,h}m_{i,h}}.
$$

- `mae_by_axis` gives first-step MAE in the original units of each axis. A pooled value across incompatible physical units has no direct physical interpretation.
- `nmae_by_offset` reports normalized error at each forecast offset. An offset with no valid labels has value `null`.
- `valid_by_offset` counts valid starts. Each planar validation episode has 32 frames. Offsets 0 through 5 have 512, 496, 480, 464, 448 and 432 valid starts respectively, totaling 2,832 valid time points.
- The chunk metric counts each valid combination of start, offset and axis. The same physical action can serve as a target for several starts. Offsets with more valid targets carry more weight. Every decision uses expert history, so errors do not propagate to subsequent inputs.
- The planar commands span [−1, 1], giving a scale of 2. Each SO-101 axis uses a fixed scale of 100 recorded units. A fixed denominator preserves comparability across subsets. A normalized error can exceed 1.

## 7. What happens when the model controls the next observation?

Offline evaluation always starts from a position the expert reached. To test whether the model can recover from deviations, its commands must determine the next input.

The robot in [`reach.py`](robodatakit/reach.py) observes planar position p, velocity v and target g and commands a two-axis target velocity u. The expert accelerates according to the remaining distance and uses velocity feedback to limit overshoot. The equations update every 0.1 seconds. The clip operation bounds each component separately.

$$
u_t^*=\operatorname{clip}(2.8(g-p_t)-0.45v_t,-1,1),
$$

$$
v_{t+1}=0.65v_t+0.35\operatorname{clip}(u_t,-1,1),\qquad
p_{t+1}=\operatorname{clip}(p_t+0.1v_{t+1},-1,1).
$$

At a boundary the simulator sets outward normal velocity to zero. The expert controls training and validation demonstrations. During closed-loop tests the simulator applies the first predicted command at each step, so the resulting trajectory reveals accumulated errors, overshoot and correction.

1. Independent random streams generate training, validation, standard targets and shifted targets. Initial coordinates lie within ±0.45 m. The robot starts at rest, at least 0.35 m from the target.
2. The largest absolute target coordinate is at most 0.60 m in the standard region and between 0.75 and 0.90 m in the shifted region. Both use the same dynamics.
3. Each suite contains 64 fixed scenes of 32 steps. Success requires a position error of at most 0.06 m and a speed of at most 0.12 m/s after each of the final three actions. Passing through the target at speed fails this test.
4. Record successes, trials, success rate, mean final distance and the first path. The expert achieves 64/64 in both suites and a zero-command policy achieves 0/64. When success rates approach the ceiling, examine distances, errors and variation across seeds.

With `rollout=true`, the trainer checks the planar robot label, channel order and frame rate. Here the policy receives target coordinates directly. The six SO-101 joint readings describe the arm alone, so the same pose can correspond to several goals. Interpret the two experiments separately.

## 8. Estimate the effect of selection at a fixed budget

All three plans use 600 updates, batches of 64, four historical frames, six future actions and training seeds 42, 43 and 44. The learning rate is 0.002, weight decay is 0.0001 and the gradient norm limit is 1. The default seeds are 101 for selection, 1234 for evaluation noise and 1729 for closed-loop scenes. Each plan shares a validation set and requires equal evaluation seeds and scene counts across conditions.

```json
{
  "title": "Demonstration budget comparison",
  "common": {"model": "mlp", "steps": 600, "rollout": true},
  "seeds": [42, 43, 44],
  "cases": [
    {"method": "random", "budget": 8},
    {"method": "kcenter", "budget": 8},
    {"method": "hybrid", "budget": 8}
  ]
}
```

Save the configuration as `study.json` and run `robodatakit benchmark lab09/subsets --plan study.json --output runs/study`. The complete [budget experiment](examples/bench_budget.json) also covers 16, 32 and 64 demonstrations. Each method retains previously selected trajectories as the budget grows. With a fixed number of updates, a smaller dataset exposes each demonstration to more updates on average.

The report gives the mean and sample standard deviation (SD) across training seeds. All three runs use the same 64 scenes, so they measure training variation on 64 distinct scenes. If these results inform tuning, reserve new scenes or collection sessions for final evaluation.

### How does prediction compare with holding position?

Use the [pinned SO-101 demonstrations](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) and the v0.8 split. Ten training episodes contain 2,567 frames and ten validation episodes contain 2,251 frames at 30 Hz. The original metadata identifies the robot as `so100_follower`. We use the six numeric axes in their recorded units. See the [data provenance and license](reference/SO101-NOTICE.md).

| Model | Parameters | First-step MAE, mean ± sample SD | Six-step nMAE |
|---|---:|---:|---:|
| Hold current joint positions | 0 | 2.9999 | 0.04549 |
| MLP | 8,100 | 2.5555 ± 0.2161 | 0.03398 |
| Transformer | 10,084 | 2.2450 ± 0.1941 | 0.03103 |
| ACT variant | 19,190 | 2.2727 ± 0.2311 | 0.03177 |
| Diffusion Policy | 33,348 | 4.5413 ± 0.1704 | 0.05643 |

The baseline repeats `q_t` six times. It applies when observed and commanded positions share axis order, dimensions and units. The script checks `.pos` names and dimensions. The Transformer reduces first-step error by approximately **25.2%** relative to this baseline. Its mean differs from ACT by about 0.028 recorded units, less than the variation across seeds for either model. Under these conditions the diffusion model has higher first-step error than holding position.

### Do similar errors imply equally reliable stops?

With all 64 training episodes fixed, evaluate the same four models on standard and shifted targets.

| Model | First-step nMAE | Six-step nMAE | Standard success | Shifted success | Shifted successes out of 64 by seed |
|---|---:|---:|---:|---:|---|
| MLP | 0.00787 | 0.00554 | 100% | 100% | 64, 64, 64 |
| Transformer | 0.00991 | 0.00728 | 100% | 85.94% | 62, 39, 64 |
| ACT variant | 0.00989 | 0.00574 | 100% | 99.48% | 64, 64, 63 |
| Diffusion Policy | 0.01602 | 0.01045 | 100% | 100% | 64, 64, 64 |

The three Transformer runs have similar first-step nMAE values of about 0.00964, 0.01040 and 0.00969. On shifted targets, seed 43 reaches only 39 successes while seed 44 reaches all 64. A small change in average error on expert paths can accompany a large change in autonomous success.

### Return to the eight-demonstration budget

Hold the MLP architecture fixed and vary only the budget and selection rule. Each entry is the mean shifted-target success rate across three training seeds on the same 64 targets.

| Training episodes | Fixed random permutation | K-Center | Hybrid |
|---:|---:|---:|---:|
| 8 | 70.83% | 90.63% | 90.63% |
| 16 | 96.88% | 100% | 100% |
| 32 | 100% | 100% | 100% |
| 64 | 100% | 100% | 100% |

At eight episodes, K-Center and hybrid selection choose the same set. At 64, all three methods exhaust the candidate pool. Sorting by source identifier then gives identical results for the same training seed.

**How sensitive is the random baseline?** The 70.83% result represents one draw. Varying `selection_seed` from 100 through 109 yields ten random subsets of eight demonstrations. First average across three training seeds within each subset, then summarize the ten means.

| Mean across subsets | Sample standard deviation | Minimum | Maximum | Subsets outperforming K-Center |
|---:|---:|---:|---:|---:|
| 81.82% | 9.61 percentage points | 70.31% | 96.35% | 2/10 |

K-Center leads the single random draw by about 19.8 percentage points. Against the average of ten random draws, the lead falls to 8.8 points. A fair comparison therefore replicates training on fixed subsets and varies the demonstrations in the random control.

## 9. Verify reproducibility

```bash
python -m pip install -c reference/training-py312.txt ".[analysis,curate,dev,train]"
python -m unittest tests.test_training tests.test_reach tests.test_bc_models tests.test_copy_state_baseline -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

[`test_training.py`](tests/test_training.py) checks two small changes. First, copying an entire training sequence of states and actions into validation while preserving partition and source identifiers must trigger duplicate detection. Second, changing one validation command must invalidate the input fingerprint during re-evaluation.

[Continuous integration](.github/workflows/ci.yml) trains, resumes and re-evaluates the model on Python 3.12 and checks isolation of optional dependencies on Python 3.11. Ruff checks code and formatting separately.

The planar robot knows the target coordinates from the first step. A gripper on a table can start from exactly the same pose with a block on either side. How can it choose a direction? [The next chapter](VISION.md) adds camera observations and tests whether they improve the first decision.

---

[RoboDataKit guide](GUIDE.md)
