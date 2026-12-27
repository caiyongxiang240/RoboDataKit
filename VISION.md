# RoboDataKit v1.0 · Why can a more accurate predictor miss more grasps?

Place a cube to the left of the gripper and attempt a grasp. Return the gripper to its starting pose and move the cube to the right. At the start of both trials the gripper has identical coordinates, opening width and elapsed time. Which way should it move?

The [planar reaching task](TRAINING.md) supplies the target coordinates directly. Here only the expert that generates demonstrations can read the cube coordinates. Once the expert moves, the path reveals the intended direction. A model can therefore predict commands accurately along that path. When it controls the gripper itself, it has to choose a direction before any movement reveals the target.

We train three policies in the MuJoCo physics simulator. A policy uses recent observations to choose a command. Each policy reads the gripper position, jaw opening and fraction of the trial elapsed, collectively called the **state**. Two policies also receive camera images. All three learn from the same 96 demonstrations and undergo two tests.

- **Offline prediction** measures the mean absolute difference between model and expert commands for the three coordinates and jaw opening at every decision in 16 independent demonstrations.
- **Closed-loop grasping** lets each policy control 24 consecutive steps and observe the effect of each action. Every policy faces the same 20 cube positions inside the training region and 20 outside it. Once both fingers touch the cube, they must maintain contact. The cube must remain at least 8 cm above its initial height for the final 0.4 seconds.

| Observations | Mean absolute command error | Success inside the training region | Success outside the training region |
|---|---:|---:|---:|
| Gripper state | **1.64 mm** | 21.7% | 0.0% |
| State and overhead view | 2.03 mm | 93.3% | **40.0%** |
| State, overhead and oblique views | 2.52 mm | **95.0%** | 25.0% |

The table averages three training runs. **In all three runs, the policy that predicted expert commands most accurately achieved the lowest autonomous grasp success rate.** The overhead camera reveals the target before motion begins. Adding this view raises mean success in the standard region from 21.7% to 93.3%. The effect of the second camera varies across positions and training runs.

To interpret these results, we need to identify the images available at decision time, determine how much spatial information reaches the policy and define what counts as a stable grasp.

## 1. Reproduce a grasp

### Set up simulation and training

Run the Bash commands below from the repository root. The reference environment uses Python 3.12, PyTorch 2.8.0, torchvision 0.23.0, MuJoCo 3.3.7 and PyAV 15.1.0. The main experiment trains small models on the CPU with 64 × 64 color images.

MuJoCo renders camera images through OpenGL. macOS supports local offscreen rendering. On headless Linux, install OSMesa and GLFW and set `export MUJOCO_GL=osmesa` and `export PYOPENGL_PLATFORM=osmesa` before running the commands. Machines configured for EGL may use that backend. See the [MuJoCo rendering interface](https://mujoco.readthedocs.io/en/3.3.7/python.html).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/vision-py312.txt ".[vision,sim,curate,dev]"
python -m pip check
robodatakit grasp-demo --output lab10
robodatakit vision-train lab10 --plan examples/vision_grasp.json --output runs/grasp
```

Open `runs/grasp/report.html` and select run 03. Click the height curve to inspect both camera images, finger contact and the duration of the lift at the same instant. Switch between standard and shifted scenes to compare positions inside and outside the training region. The replay shows the first trial of each suite. Success rates and failure counts cover all 20 trials.

![Overhead and oblique views synchronized with the cube height curve. The dashed orange line marks the required 8 cm lift.](docs/grasp-evaluation.png)

This report shows one run with seed 42. The training seed controls initialization and sampling. The opening table summarizes the paired experiment in Section 8 with seeds 42, 43 and 44.

### Predict commands from two cameras on a physical robot

In simulation we can observe the state after every action. On the physical SO-101 arm, we use recorded images and joint readings to evaluate predictions of expert commands.

The source is a [pinned revision of LeRobot SO-101 Pick & Place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657). Follow the SO-101 example in the [curation tutorial](CURATION.md) to produce `curated-so101` with partitions, video clocks and frame provenance. See the [LeRobot v3 documentation](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) for the storage layout.

```bash
robodatakit vision-prepare curated-so101 --size 64 --output lab10-so
robodatakit vision-train lab10-so --plan examples/vision_so.json --output runs/so
```

The `lab10` and `lab10-so` directories each contain a reusable snapshot of processed images and numeric observations. Choose a new report directory outside the corresponding snapshot for each run.

### Evaluate the trained policy in new scenes

Re-evaluate the original scenes first. Then change the trial seed and test 50 new scenes per suite. Both commands load the model checkpoint saved by run 03.

```bash
robodatakit vision-eval lab10 \
  --checkpoint runs/grasp/03-resnet_tiny-act-concat.pt \
  --output runs/recheck

robodatakit vision-eval lab10 \
  --checkpoint runs/grasp/03-resnet_tiny-act-concat.pt \
  --trials 50 --trial-seed 4000000 --output runs/fresh
```

`vision-eval` restores the model, image encoder, normalization parameters, configuration, training history and dataset fingerprint from a trusted checkpoint using `weights_only=True`. It writes a new report. Visual checkpoints support inference and re-evaluation. The v0.9 state models also store the optimizer state required to resume training.

## 2. Follow an image from acquisition to action

For each decision, select available images by time and encode each image as a feature vector. The policy combines the camera features with joint measurements to predict a short sequence of commands. The controller executes the first command and repeats the process with the next observation.

| Stage | File | Responsibility |
|---|---|---|
| Command line | `vision_cli.py` | Register `grasp-demo`, `vision-prepare`, `vision-train` and `vision-eval` |
| Raw data | `vision_data.py` | Decode shards, validate clocks, check frame age and resize images while preserving aspect ratio |
| Snapshot | `vision_corpus.py` | Unify real and simulated observations, view order, split identifiers and fingerprints |
| Sequences | `training_data.py` | Construct windows within episodes and sample episodes or frames |
| Vision | `vision_models.py` | Extract image features and combine views with joint state |
| Encoder training and caching | `vision_features.py` | Predict actions from individual images, freeze weights, standardize each view and retain initial features |
| Policy | `bc_models.py`, `visual.py` | Predict commands from fused history and save models and run records |
| Inference | `vision_inference.py` | Update observation history, undo action normalization and return the first command |
| Simulation | `grasp.py`, `vision_rollout.py` | Define the scene, simulate contacts, render both views and determine success |
| Report | `vision.html` | Replay motion and inspect predictions, contact records and training curves |
| Experiments | `examples/paired_grasp.py`, `temporal_ensemble.py`, `probe_backbones.py` | Compare matched seeds, combine forecasts over time and evaluate pretrained encoders |

Each snapshot consists of `manifest.json` and a NumPy archive named `dataset.npz`. The archive stores training states (`train_q`), commands (`train_u`), images (`train_images`), episode lengths (`train_lengths`), the corresponding validation arrays and metadata. For image and state rows to describe the same decision, their clocks must agree.

## 3. Which frame was available at decision time?

### Check both the original and exported clocks

Suppose the robot issues a command at 99 ms and the camera records frames at 67 and 100 ms. The second frame is only 1 ms away, but the camera has yet to capture it. Choose the 67 ms frame and check whether its age of 32 ms falls within the allowed range.

A video frame carries a presentation timestamp (PTS) that determines when it appears during playback. Exporting at a fixed frame rate assigns new timestamps. A frame may precede the command in the export even though it followed the command in the original recording. The [exporter](CURATION.md) preserves the original clock so both times remain available.

Let p be the presentation time of frame j from camera v and t the decision time. Superscripts out and src identify the exported and original clocks. Select the latest frame that satisfies both time constraints.

$$
j_v(t)=\max\{j:p^{out}_{v,j}\le t^{out}+\epsilon,\quad
p^{src}_{v,j}\le t^{src}+\epsilon\}.
$$

A tolerance of $\epsilon=1\,\mu s$ accounts for time representation error. Isolate each episode in a half-open interval. Search both monotonic timestamp arrays and use the smaller upper bound.

```python
import numpy as np

def past_frame(out_pts, src_pts, out_t, src_t, max_age_ms):
    eps = 1e-6
    a = np.searchsorted(out_pts, out_t + eps, side="right") - 1
    b = np.searchsorted(src_pts, src_t + eps, side="right") - 1
    j = min(a, b)
    if j < 0:
        raise ValueError("no causal image in the current episode")
    age = max(out_t - out_pts[j], src_t - src_pts[j], 0)
    if age > max_age_ms / 1000 + eps:
        raise ValueError("stale image")
    return j
```

[`_causal_indices`](robodatakit/vision_data.py) checks timestamp order and matches all decisions in an episode. `_clip` verifies decoded timestamps against provenance and removes any frames decoded from an earlier keyframe during seeking. The default maximum age is one camera period. Missing initial history, incomplete clocks, stale frames and conflicting boundaries stop processing. The report counts reused, discarded and future source frames separately.

Both SO-101 cameras record at 30 Hz. Each contributes 2,567 training and 2,251 validation images, for 9,636 images in total. Neither stream has missing, discarded or reused frames. The largest rounding residual in the file timestamps is about 0.445 microseconds. Measuring physical delay between exposure and motor sampling also requires hardware clock records.

### Assemble time windows

Each 640 × 480 image scales to 64 × 48 pixels with eight padding rows above and below. Pixels contain red, green and blue (RGB) channels. Let N count frames, V views, S pixels per side and F features per view. A batch of B examples contains T historical frames and H target steps per example. Dq and Da denote the state and action dimensions.

| Quantity | Shape | Convention |
|---|---|---|
| Stored RGB | `[N,V,S,S,3]` | Unsigned 8-bit pixels in episode order |
| Encoder input | `[B×T×V,3,S,S]` | Flatten views and time into the batch dimension |
| State history | `[B,T,Dq]` | Observations through time t |
| Camera features | `[B,T,V,F]` | One vector per view in a fixed order |
| Target actions | `[B,H,Da]` | Start with the command at t |
| Validity mask | `[B,H]` | Count only available targets in the loss |

The experiment uses T = 3 and H = 4. With only two commands left, the mask is `[1,1,0,0]`. Windows stop at the episode boundary. A short history repeats the first frame of that episode. SO-101 has Dq = Da = 6. The simulated state contains x, y, z, jaw width and elapsed time t/24. The four commands specify absolute position targets.

## 4. Preserve the location of the cube

### 4.1 Share an encoder across cameras

An encoder maps each image to a vector of fixed length. The cameras share encoder weights. The fusion layer distinguishes them by order or camera identifier. Here eight examples, three times and two views form a batch of 48 images. After encoding, the code restores the original grouping.

```python
import torch
from robodatakit.vision_models import build_encoder

torch.manual_seed(13)
rgb = torch.randint(256, (8, 3, 2, 3, 64, 64), dtype=torch.uint8)
encoder = build_encoder("resnet_tiny", size=64).eval()
with torch.no_grad():
    features = encoder(rgb.flatten(0, 2))
    features = features.reshape(8, 3, 2, encoder.out_dim)
print(features.shape)  # [8, 3, 2, 448]
```

### 4.2 Preserve a spatial grid in a residual network

A [residual network (ResNet)](https://arxiv.org/abs/1512.03385) adds the convolutional branch F to a projection of the input. The projection matches the output shapes of the two paths. This implementation then applies a Gaussian error linear unit (GELU) activation.

$$
y=\operatorname{GELU}(F(x)+W_s x).
$$

The main branch of `ResidualBlock` applies a 3 × 3 convolution, group normalization, GELU, a second convolution and group normalization. Its shortcut uses a 1 × 1 convolution with stride 2. An initial convolution and three residual downsampling stages in `TinyResNet` retain a `16×4×4` feature grid. Global averaging could erase the distinction between a cube on the left and one on the right.

### 4.3 Encode image patches with a Vision Transformer

The [Vision Transformer (ViT)](https://arxiv.org/abs/2010.11929) divides an image into patches, maps each patch to a vector called a token and adds positional information. A 64 × 64 image yields 16 patches of 16 × 16 pixels. A convolution with `kernel_size=stride=16` performs both patch extraction and linear projection.

```python
from torch import nn
import torch

patches = nn.Conv2d(3, 16, kernel_size=16, stride=16)
x = patches(torch.rand(8, 3, 64, 64))
tokens = x.flatten(2).transpose(1, 2)  # [8, 16, 16]
position = nn.Parameter(torch.randn(1, 16, 16) * 0.02)
block = nn.TransformerEncoderLayer(
    16, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True
)
tokens = block(tokens + position)
```

The compact ViT preserves every patch token and restores a `16×4×4` grid. Both compact encoders append a `3×8×8` RGB thumbnail, giving 256 + 192 = 448 features. The thumbnail retains spatial cues but can also encourage reliance on the background. Set `rgb_skip=False` in `build_encoder` to isolate the contribution of the feature extractor.

### 4.4 Compare encoders pretrained on ImageNet

Local weights are supported for [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [ViT-B/16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html). Load all parameters, including the classifier, then replace the classifier with `Identity` to read its input features. Resize images to 224 × 224 and apply the ImageNet mean and standard deviation. Upsampling a 64 × 64 image cannot restore lost texture.

We evaluated the official ImageNet-1K V1 weights on both views at eight evenly spaced validation times from the physical recordings, for 16 images in total.

| Encoder | Tensor shape | Mean cosine similarity between simultaneous views |
|---|---|---:|
| ResNet-18 | `[8,2,512]` | 0.7882 |
| ViT-B/16 | `[8,2,768]` | 0.4965 |

Cosine similarity measures agreement in feature direction between views. To test whether these features improve action prediction, train a policy on them. The main experiment uses compact encoders. The optional commands below evaluate torchvision weights on SO-101. The probe checks the downloaded files for integrity.

```bash
mkdir -p weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o weights/resnet18.pth
curl -fL https://download.pytorch.org/models/vit_b_16-c867db91.pth -o weights/vit.pth
python examples/probe_backbones.py lab10-so --resnet18 weights/resnet18.pth --vit-b-16 weights/vit.pth
robodatakit vision-train lab10-so --plan examples/vision_pretrained.json \
  --resnet18 weights/resnet18.pth --vit-b-16 weights/vit.pth --output runs/large
```

## 5. Combine camera features with joint measurements

### 5.1 Hold the visual representation fixed

Varying the encoder and action model simultaneously makes their effects difficult to separate. The main experiment first trains the encoder, freezes it and shares the result across policies with the same encoder and views.

1. For each of 220 updates, sample 32 training times and choose one enabled camera at random per time. A temporary linear head predicts the current standardized expert action from that image. The single-camera experiment uses only the overhead view from this stage onward.
2. Remove the temporary head, freeze the encoder and call `eval()`. Extract training and validation features separately. Compute training means and standard deviations per camera and feature dimension. Apply a standard deviation floor of 0.01 and clip standardized values to [−5, 5]. Validation never contributes to the fit.
3. Reuse the same windows and sampler to optimize the fusion layer and action model for 600 updates on SO-101 and 900 in simulation. The defaults use batches of 64, the AdamW optimizer, a learning rate of 0.001 and a gradient norm limit of 1. Report the final model at the fixed budget.

State and action statistics also use only real training frames. The snapshot fingerprint covers camera order, metadata, pixels, states, commands and boundaries. Changing one validation pixel invalidates checkpoint re-evaluation. This experiment keeps images and numeric observations in memory. For larger datasets, cache features by shard and check their provenance individually.

### 5.2 Concatenation and cross-attention

At each time, the simplest fusion method concatenates the views in a fixed order, projects them to 32 dimensions and appends that vector to the standardized state. A semicolon between vectors denotes concatenation.

$$
z_t=[\tilde q_t\,;\,\operatorname{GELU}(W[f_t^{top};f_t^{side}]+b)].
$$

Cross-attention lets the joint state determine how much weight to assign each view. The state becomes a query Q. The model adds a camera identity embedding to each image projection to form X. Each attention head projects X into keys K and values V. Query similarity to the keys sets the weights for a weighted sum of the values. The equation shows one head, with key dimension $d_k$. The implementation combines four heads.

$$
Q=W_q\tilde q_t,\quad X_v=W_f f_{t,v}+e_v,\quad
c_t=\operatorname{softmax}(QK^\top/\sqrt{d_k})V,\quad
z_t=[\tilde q_t;c_t].
$$

`VisualPolicy.fuse` combines B and T into one batch dimension so attention operates only across cameras. The action model processes the time sequence later. Camera order determines both normalization and camera identity and must remain fixed at deployment.

The simulator also uses `anchor=true` to concatenate the initial view features with each current view. As the gripper approaches the cube it can obscure the target, so the first frame retains useful information. This increases the input from 448 to 896 features per view. The anchor belongs to one episode and `reset()` clears it. The SO-101 experiment omits this anchor.

### 5.3 Train the entire policy jointly

Use `ImagePolicy` to propagate action prediction errors back to the encoder. This example updates the encoder and an Action Chunking Transformer (ACT) together using eight windows. ACT predicts four consecutive commands per decision. The example reads images directly and omits caching and the initial anchor.

```python
import torch
from robodatakit.vision_corpus import read_corpus
from robodatakit.training_data import fit_stats, Windows, SequenceReplay
from robodatakit.vision_models import build_encoder, VisualPolicy, ImagePolicy

data = read_corpus("lab10")
stats = fit_stats(data.train)
windows = Windows(data.train, stats, history=3, horizon=4)
indices = SequenceReplay(windows, "episode", seed=43).draw(8)
past, _, _ = windows.indices(indices)
q, y, valid = windows.batch(indices)
rgb = torch.from_numpy(data.images)[past].permute(0, 1, 2, 5, 3, 4)
backbone = build_encoder("resnet_tiny", size=64)
policy = VisualPolicy(backbone.out_dim, 2, q.shape[-1], y.shape[-1],
                      3, 4, model="act", fusion="attention")
model = ImagePolicy(backbone, policy)
opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
opt.zero_grad(set_to_none=True)
loss = model.loss(q, rgb, y, valid)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
print(float(loss.detach()), model.predict(q, rgb).shape)
```

## 6. Predict a sequence of commands

### 6.1 Action chunks with ACT

The policy uses the last three fused observations to predict four commands starting at the current step. Each command contains six positions for SO-101 or four control targets in simulation. Joint prediction captures short-term trends. The action chunks and latent variable follow the [ACT paper](https://arxiv.org/abs/2304.13705).

During training, `ACTChunk._loss` passes observation history, padded actions and a validity mask to a multilayer perceptron (MLP). The MLP estimates the mean and log variance ℓ of an eight-dimensional Gaussian distribution. Invalid labels are zeroed before the network estimates this distribution. The loss combines the absolute reconstruction error for a sampled latent vector z with a penalty for deviations from a standard normal distribution.

$$
z=\mu+\exp(\ell/2)\odot\epsilon,\quad \epsilon\sim\mathcal N(0,I),
\qquad
L=\frac{\sum m\lvert\hat a-a\rvert}{D_a\sum m}
+\frac{\beta}{2B}\sum_{b,j}(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}).
$$

The penalty weight is $\beta=0.01$. The model projects the state history, adds temporal position embeddings and appends the latent vector as another token. Four learned queries read these tokens through a single Transformer decoder layer to produce one command per forecast offset.

```python
import torch

def act_objective(posterior, decode, obs, actions, valid, beta=0.01):
    clean = actions.masked_fill(~valid[..., None], 0)
    data = torch.cat([obs.flatten(1), clean.flatten(1), valid.float()], dim=1)
    mu, logvar = posterior(data).chunk(2, dim=-1)
    logvar = logvar.clamp(-12, 8)
    z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
    err = (decode(obs, z) - clean).abs()
    reconstruction = err.masked_fill(~valid[..., None], 0).sum()
    reconstruction = reconstruction / (valid.sum() * clean.shape[-1])
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
    return reconstruction + beta * kl
```

At execution time `_predict` uses the prior mean `z=0`. The controller executes the first command by default, observes the new gripper position and predicts the next four commands from updated images.

### 6.2 Conditional action diffusion

[Diffusion Policy](https://arxiv.org/abs/2303.04137) generates actions conditioned on the fused history of joint readings and camera features. Given a standardized expert chunk $x_0$, training draws a diffusion step k uniformly from 1 through 8 and applies a cosine schedule with the [velocity parameterization](https://arxiv.org/abs/2202.00512).

$$
\alpha_k=\cos(\pi k/16),\quad \sigma_k=\sin(\pi k/16),
\quad x_k=\alpha_k x_0+\sigma_k\epsilon,\quad v_k=\alpha_k\epsilon-\sigma_k x_0.
$$

An MLP reads the step embedding, observation history and noisy actions. It learns to predict v, a combination of noise and the original action. Training minimizes mean squared error on valid action positions. Both actions and noise are zero at invalid positions.

Inference starts from Gaussian noise and applies a deterministic [denoising diffusion implicit model (DDIM)](https://arxiv.org/abs/2010.02502) update. Inverting the rotation recovers the clean action and noise without division by a cosine coefficient that approaches zero.

```python
import torch

@torch.no_grad()
def sample(velocity, obs, x, alpha, sigma):
    for k in range(len(alpha) - 1, 0, -1):
        step = torch.full((len(x),), k, device=x.device, dtype=torch.long)
        v = velocity(obs, x, step)
        x0 = alpha[k] * x - sigma[k] * v
        noise = sigma[k] * x + alpha[k] * v
        x = alpha[k - 1] * x0 + sigma[k - 1] * noise
    return x
```

`VisionController` resets its own random stream to evaluation seed 1234 for every trial and draws fresh starting noise at each decision. Fixed scenes and model weights support paired comparisons. The intervals reflect scene variation under this fixed noise protocol. ACT optimizes reconstruction and the diffusion model optimizes denoising, so we compare them using command error in original units and grasp success.

### 6.3 Combine overlapping forecasts

A command for time t appears at offset 0 in the current chunk, offset 1 in the preceding chunk and offset 2 in the chunk before that. Averaging offset 0 from several chunks would mix different target times. Temporal ensembling aligns each earlier forecast to time t before taking a weighted mean.

$$
\bar a_t=
\frac{\sum_{k=0}^{\min(t,H-1)} e^{-0.25k}\,\hat a_{t-k}[k]}
{\sum_{k=0}^{\min(t,H-1)}e^{-0.25k}}.
$$

`examples/temporal_ensemble.py` keeps a queue of H chunks, uses only current and past predictions and clears the queue on reset. The optional weighting favors recent predictions. Smoother commands may delay closure. To determine whether the fingers close in time, inspect the contacts.

## 7. Determine whether the gripper holds the cube

### 7.1 Scene, controls and demonstrations

[`grasp.py`](robodatakit/grasp.py) contains the full scene description. Three sliding joints move the gripper along the Cartesian axes and two move the fingers. A 4 cm cube weighing 32 g moves freely. Position servos drive all five joints. The policy outputs four targets `[x,y,z,width]` and the controller divides jaw width equally between the fingers.

```python
import numpy as np
from robodatakit.grasp import LOW, HIGH

def to_actuator_targets(action):
    x, y, z, width = np.clip(action, LOW, HIGH)
    return [x, y, z, width / 2, width / 2]
```

A 100 ms control cycle contains 50 physics steps of 2 ms. After reset, the cube moves through contact with the table, friction and gripper motion. The `top` and `oblique` cameras render the same physical state consecutively without an intervening `mj_step`.

An expert with access to the initial cube coordinates generates demonstrations and serves as a reference control. The initial gripper pose is `[0,-0.10,0.145,0.092]` in meters. Linear interpolation between the following points produces 24 commands.

| End of control step | Motion | Target height | Target jaw width |
|---:|---|---:|---:|
| 5 | Move above the cube | 145 mm | 92 mm |
| 10 | Descend vertically | 24 mm | 92 mm |
| 13 | Close both fingers | 24 mm | 30 mm |
| 19 | Maintain pressure and lift | 145 mm | 30 mm |
| 24 | Hold steady | 145 mm | 30 mm |

A 30 mm target opening against a 40 mm cube creates gripping pressure. Contact can prevent the jaws from reaching the target, so state inputs use measured joint positions. Only the expert and evaluator can access the cube position, contact flags, lift height and success label. Every learned policy receives elapsed time t/24, which simplifies timing relative to a grasp of unknown duration.

### 7.2 Execute 24 autonomous steps

```python
from robodatakit.grasp import GraspEnv, HORIZON
from robodatakit.vision_corpus import timed_state
from robodatakit.visual import load_visual_policy

policy = load_visual_policy("lab10", "runs/grasp/03-resnet_tiny-act-concat.pt")
with GraspEnv(size=64) as env:
    q = env.reset(seed=2_000_000, shifted=False)
    policy.reset()
    for t in range(HORIZON):
        images = env.observe()
        command = policy(timed_state(q, t), images)
        q, info = env.step(command)
    print(info["success"], info["height"], info["held"])
```

Demonstration collection and inference both observe the scene before acting. The simulation replay shows the image and height after each command so the viewer can inspect its effect. The first command therefore appears at 0.1 seconds. The offline SO-101 view pairs the original decision image with the command at that frame. Check the step number and units when switching between these conventions.

### 7.3 Success criteria

Let $h_t=z_{\mathrm{cube},t}-z_{\mathrm{cube},0}$ denote height relative to the settled initial position. A final height alone could count a tossed or deflected cube as a successful grasp. The evaluator applies four checks.

1. Identify both finger pads in the MuJoCo contact pairs and require simultaneous contact with the cube. Table contact does not qualify.
2. After the first bilateral contact, any interruption sets `lost=True`. The trial then fails even if the gripper recovers the cube.
3. Throughout all 50 physics steps in a control cycle and again at its end, require bilateral contact and a lift of at least 0.08 m. Increment the consecutive hold count for a qualifying cycle and reset it to zero otherwise.
4. Evaluate success at the end of cycle 24. Require at least four consecutive qualifying cycles and no prior loss of contact. This covers at least 200 physics steps, or 0.4 seconds.

```python
def final_success(t, held, lost):
    return t == 24 and held >= 4 and not lost
```

The contact strip shows contact at the end of each cycle. Even a brief interruption within a cycle triggers `lost`. Keeping both records explains why two trials with similar final heights can receive different outcomes.

## 8. Relate command error to grasp success

### Evaluation protocol

- In simulation, 96 expert trajectories train the policy and 16 independent trajectories validate it. Each has 24 frames. Standard cube positions sample each coordinate uniformly within ±7 cm. Shifted positions lie in a square extending to ±10 cm, with at least one absolute coordinate of 8 cm or more. Test scene identifiers are independent of the demonstrations. Each region uses its own random stream.
- Each policy sees the same 20 scene identifiers per region. The main training seed is 42, the visual encoder seed is 13 and the replay seed is the training seed plus one. Matched starting positions allow a count of wins, losses and ties per scene.
- Physical recordings comprise ten training and ten validation episodes, partitioned by source and collection group. The original robot metadata reads `so100_follower`. Offline evaluation preserves the recorded units for states and actions.
- First-step mean absolute error (MAE) gives each validation start and action axis equal weight in the original units. Normalized errors divide each axis by its fixed range, `[0.29,0.29,0.15,0.07]` meters in simulation and 100 per SO-101 axis. Full-chunk error includes only valid combinations of start, offset and axis. The report displays both cameras for inspection even in single-view runs. Only views marked as policy inputs enter the network.

### Main experiment with seed 42

Each row describes two separately trained models. The first error column comes from the physical arm. The second error and both success columns come from simulation. These single-run results correspond to the reports in Section 1.

| Configuration | SO-101 first-step MAE ↓ | Simulation first-step MAE in mm ↓ | Standard success | Shifted success |
|---|---:|---:|---:|---:|
| State-only ACT | 2.233 | 1.703 | 9/20 | 0/20 |
| Overhead ResNet ACT | 3.118 | 2.112 | 19/20 | 6/20 |
| Dual-view ResNet ACT, concatenation | 3.134 | 2.602 | 19/20 | 3/20 |
| Dual-view ResNet ACT, cross-attention | 2.904 | 2.104 | 18/20 | 4/20 |
| Dual-view ResNet diffusion | 5.573 | 4.095 | 1/20 | 0/20 |
| Dual-view ResNet MLP | 3.627 | 2.128 | 20/20 | 5/20 |
| Dual-view compact ViT ACT | 3.126 | 2.306 | 17/20 | 4/20 |

The expert succeeds in 20/20 trials per region and the open-jaw control in 0/20. For dual-view ACT with concatenation, 19/20 yields a 95% [Wilson confidence interval](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) of approximately 76.4%–99.1%. Even 20/20 has a lower bound of about 83.9%. For k successes in n trials, take $\hat p=k/n$ and $z=1.96$.

$$
CI = \frac{\hat p+z^2/(2n) \pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

This interval describes variation across scenes for one fixed model. To examine sensitivity to initialization and batch order, repeat training.

### Paired experiments with training seeds 42, 43 and 44

The [paired comparison script](examples/paired_grasp.py) fixes the encoder seed and evaluation scenes and trains three ACT policies with each of three seeds. At a given seed, each cube position yields three directly comparable outcomes.

```bash
python examples/paired_grasp.py lab10 > paired.json
```

Entries show means across the three training seeds, with sample standard deviations in percentage points. The final column lists shifted successes in seed order.

| ACT inputs | Standard mean ± SD | Shifted mean ± SD | Shifted successes out of 20 per run |
|---|---:|---:|---|
| Joint state and elapsed time | 21.7% ± 22.5 | 0% ± 0 | 0, 0, 0 |
| State and overhead view | 93.3% ± 2.9 | 40.0% ± 13.2 | 6, 11, 7 |
| State and concatenated views | 95.0% ± 0 | 25.0% ± 17.3 | 3, 3, 9 |

The opening table combines these mean success rates with mean command errors. The following code recomputes its rows from the saved results. Multiply simulated commands by 1,000 to convert meters to millimeters. The keys `state`, `single` and `dual` denote state alone, the addition of the overhead view and the addition of both views.

```python
import json
from pathlib import Path
from statistics import mean

runs = json.loads(Path("paired.json").read_text(encoding="utf-8"))["per_seed"]
for policy in ("state", "single", "dual"):
    error_mm = 1000 * mean(r["offline"][policy]["mae"] for r in runs)
    inside = mean(r["in_domain"]["rates"][policy] for r in runs)
    outside = mean(r["shifted"]["rates"][policy] for r in runs)
    print(f"{policy}: {error_mm:.2f} mm, {inside:.1%}, {outside:.1%}")
```

The state-only policy succeeds in 9, 4 and 0 standard trials. Section 1 reports 9/20 (45%) for the first run. The opening figure of 21.7% averages all three rates on the same 20 distinct positions.

### What does the second camera add?

Compare the dual-view and single-view policies at each shifted position. A win means only the dual-view policy succeeds, a loss means only the single-view policy succeeds, and either shared outcome counts as a tie. The three win/loss/tie counts are 1/4/15, 1/9/10 and 5/3/12. The second view helps in the third run and hurts in the first two. Adding the first overhead camera improves both suites in all three runs.

### Why can a policy make contact and still fail?

In the standard suite with seed 42, the diffusion policy achieves bilateral contact in 19 scenes but loses it in 18, leaving one success. This localizes the failure to maintaining a grip during the lift. Holding the model weights fixed, compare execution of the first command with the temporal ensemble in Section 6.

```bash
python examples/temporal_ensemble.py lab10 \
  --checkpoint runs/grasp/05-resnet_tiny-diffusion-concat.pt > temporal.json
```

Both execution methods share new scene identifiers 3,000,000 through 3,000,019 and fixed inference noise. In each region, first-command execution achieves 0/20 and ensembling achieves 6/20, giving six wins, zero losses and 14 ties. In the standard suite all 20 trials reach contact, and contact losses fall from 20 to 14. The resulting success rate of 30% has a 95% Wilson interval of approximately 14.5%–51.9%.

### What do the physical recordings show?

The ten SO-101 training trajectories use 64 × 64 images. Under the same training budget, state-only ACT achieves the lowest first-step error at 2.233 recorded units. This measures command prediction along expert paths. Evaluating autonomous physical grasps requires trials with different objects, lighting and starting poses, along with records of contact and lift.

## 9. Verify an experiment

```bash
python -m pip install -c reference/vision-py312.txt ".[analysis,curate,train,vision,sim,dev]"
python -m pip check
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

The tests follow the data through three stages. Input tests cover camera timing, windows across shards and isolation of hidden views. Training tests cover encoder gradients, changed validation pixels and checkpoint re-evaluation. Simulation tests cover release, regrasp and a gripper that stays open.

Keep the snapshot, configuration and checkpoint together. Processor, rendering backend and library versions can affect pixels and floating-point results. If tests are skipped, check the vision and simulation dependencies first.

| Symptom | First check |
|---|---|
| `missing video clock lineage` | Verify that the export root contains `curation.json`, `train` and `validation` and that video provenance is complete |
| `no causal image` or `stale image` | Check camera start times, source PTS, the controller clock and re-encoding order. Never substitute a future frame |
| `dataset fingerprint differs` | Use the training snapshot and verify view order, partitions and image bytes |
| Final height meets the threshold but the trial fails | Inspect contact interruptions and all physics steps in the final four cycles |
| Low offline error and few successful grasps | Check whether the first observation reveals the target and whether expert paths supply cues missing during autonomous control |

Return to the two cube positions. On an expert path, the model has already observed the chosen direction. When it must choose that direction itself, the overhead image reveals the cube before the first move. Even a correct approach can end in lost contact. Aligning the pre-action image, issued command and subsequent contacts pinpoints the step at which the grasp failed.

What if the controller and cameras record separate timelines? [The next chapter](CONVERSION.md) follows a two-camera demonstration from HDF5 to LeRobot and back, checking that the model still sees the image available before each decision.

---

[RoboDataKit guide](GUIDE.md)
