# RoboDataKit v2.1 · When should the same image lead to a different action?

A person stands in front of a robot. One operator asks the robot to approach. Another asks it to continue surveying the room. The first camera frame and the measured state agree in both trials. The correct first move depends on what the operator said.

A **vision-language-action model** (VLA) predicts a command from an image and an instruction. Some models also read the robot's state. The command changes the scene, which determines what the model sees next. We can test the first decision on a recording. To find out whether the robot recovers when the person moves, we have to let it act.

We can isolate these questions with two experiments. A tabletop robot must lift a block and keep it between the jaws. A mobile robot must choose whether to approach a person or continue searching. The first experiment tests physical execution. The second holds the initial observation fixed and changes only the instruction.

## Start with a result you can inspect

Run the [experiment](examples/vla_lab.py) from the repository root with Python 3.12. It uses a small reference policy on the CPU. This gives us a way to test the entire procedure before loading a pretrained model. Choose a new directory for each run.

```bash
python -m pip install ".[vla,sim,replay]"
OMP_NUM_THREADS=1 python examples/vla_lab.py lab21
robodatakit vla-predict lab21/grasp lab21/lift --frame 5
robodatakit scenario-replay lab21/approach.json --overview --output lab21/approach.mp4
```

The experiment renders 16 training demonstrations and four validation demonstrations. It fits a policy, reloads it and compares its predictions on the same frame. It then runs 12 new scenes in each of two placement regions. Finally it trains a separate mobile policy and tests both instructions from the same starting pose.

In the [recorded CPU run](reference/vla-lab.json), the block in shifted scene `2000000` rose by about 11 cm. The trial still failed. The robot lost contact after gripping the block. Three other failed trials never established contact with both pads. These are distinct failures even though each contributes zero to the success count.

| Object placement | Successful grasps | Rate | 95% interval |
|---|---:|---:|---:|
| Within the demonstration region | 12 of 12 | 100% | 75.8–100% |
| Outside the demonstration region | 8 of 12 | 66.7% | 39.1–86.2% |

These measurements describe the [CPU reference](robodatakit/vla_reference.py) with one training seed. Its image features summarize color and position in each view. It hashes instruction words into a fixed vector, adds state measurements and conditions these features on the last state coordinate. In the grasp task that coordinate is the elapsed fraction of the episode. A linear readout starts at zero, so its initial physical prediction is the midpoint of each training range. We will use the same data and evaluation procedure with OpenVLA and SmolVLA below.

## Reconstruct one training example

Open `lab21/grasp/manifest.json`. A frame contains the overhead and oblique views, the measured carriage position, the jaw gap and the known phase. Its target contains the next commanded position and jaw gap, all in meters. The [simulator](robodatakit/grasp.py) uses the block position to create expert commands. It withholds that position from the policy.

The **horizon** is the number of future commands predicted together. A sequence of two commands is an action chunk of length two. Fit just the grasp policy with the following settings. We will examine how the rank and scale affect its weights in the next section.

```bash
robodatakit vla-train lab21/grasp --backend reference --camera top \
  --instruction "lift the red block" --horizon 2 --rank 4 --alpha 4 \
  --steps 400 --batch-size 48 --lr 0.007 --output lab21/independent
```

At frame 5, the input is the current image and state. The targets are commands 5 and 6. The image at frame 6 shows the effect of command 5, so including it would reveal the answer. [Windows](robodatakit/vla_data.py) constructs a complete chunk at each valid start. An episode of length $T$ supplies $T-H+1$ examples at horizon $H$. Each validation demonstration supplies 23 starts, giving 92 in total. If an episode is shorter than the horizon, select a shorter horizon.

### Bring in a recorded robot

Start with the separate train and validation directories produced by [curation](CURATION.md). Replace the two camera names with keys from `subsets/train/meta/info.json`. The [visual reader](robodatakit/vision_data.py) checks the image time on both the original recording clock and the exported clock. It selects the latest eligible frame and rejects a stale view. The resulting corpus fixes the camera order, the original episode identifiers and the split.

```bash
python -m pip install ".[vision]"
robodatakit vision-prepare subsets --camera observation.images.front \
  --camera observation.images.wrist --size 224 --output lab21/robot
```

Use `--instruction` when the same request applies to every demonstration. For multiple tasks, create a JSON object with one reviewed instruction per original identifier from `train_ids` and `validation_ids`. This example covers a corpus containing exactly episodes 23, 49 and 71.

```json
{
  "23": "Lift the red block.",
  "49": "Place the red block in the tray.",
  "71": "Lift the blue block."
}
```

Store the mapping for your corpus in `instructions.json`. Describe the intended task in terms the operator could provide before execution. An outcome such as “the block slipped” would leak future information. The [command reader](robodatakit/vla_cli.py) rejects duplicate identifiers. The data adapter rejects missing, extra or blank labels.

```bash
robodatakit vla-train lab21/robot --backend reference --instructions instructions.json \
  --horizon 2 --output lab21/recorded
robodatakit vla-predict lab21/robot lab21/recorded --episode 0 --frame 0
```

The episode argument selects a position in the validation partition. The result reports the original identifier. Recorded robots keep their own command names and units. The tabletop evaluation accepts only a matching simulated scene, actuator schema, success criterion and demonstration seed range.

### Put the channels on comparable scales

For each state and action coordinate, the adapter finds the minimum $l$ and maximum $u$ over training frames. For $u>l$ it uses

$$
z=2\frac{\operatorname{clip}(x,l,u)-l}{u-l}-1,
\qquad
\hat x=l+\frac{\operatorname{clip}(\hat z,-1,1)+1}{2}(u-l).
$$

A constant channel maps to zero and decodes to its fixed physical value. A validation target outside the training range keeps its original value in the error calculation. Clipping can limit reach in shifted scenes. The stored ranges make that constraint visible.

For a batch of $B$ decisions, $V$ views, image side $S$, state width $D$ and action width $A$, both pretrained models use the following boundary.

| Field | Contents at the model boundary |
|---|---|
| `images` | Unsigned 8-bit red, green and blue values with shape `[B, V, S, S, 3]` |
| `instruction` | One string per decision, in the same order as the images |
| `state` | Normalized measurements with shape `[B, D]` for models that use state |
| `action` | Training targets with shape `[B, H, A]`. Inference receives only observations and text. |

## Decide which weights can change

**Low-rank adaptation** (LoRA) learns a correction to a frozen projection $W$ with $d$ inputs and $m$ outputs. The [original method](https://arxiv.org/abs/2106.09685) factors the correction into a down projection $A$ of shape $r\times d$ and an up projection $B$ of shape $m\times r$. Here $r$ is the rank and $\alpha$ sets the scale.

$$
y=Wx+b+\frac{\alpha}{r}B(Ax).
$$

The [implementation](robodatakit/vla_lora.py) initializes the up projection to zero. The first prediction therefore matches the frozen model. The first update can move $B$. Once $B$ is nonzero, gradients can also move $A$. Each projection adds $r(d+m)$ trainable values. At rank four, a 4,096 by 4,096 projection needs 32,768 new values.

The [training loop](robodatakit/vla.py) samples complete windows with replacement. It keeps dropout and running statistics fixed while gradients pass through the frozen computation. Only the two factors per selected layer enter the AdamW optimizer. The loop clips the gradient norm to one and checks the loss, gradients and saved factors for finite values. A run with no change to any up projection fails.

The adapter directory contains `adapter.npz` with the factors and `adapter.json` with the training settings, ordered schema, instructions, data fingerprint, base fingerprint, losses and validation errors. Keep this directory private when instructions contain recording details. A reload verifies the files before applying the factors. Place new reports outside the base directory, since configuration and processor files contribute to its fingerprint.

## Choose how the model represents a command

OpenVLA predicts discrete symbols. SmolVLA estimates a continuous sequence. Their training losses have different meanings. After decoding, both produce commands in the same physical units. Use the same held-out observations and scene seeds to compare them.

Install each backend in its own Python 3.12 environment. They use different releases of PyTorch and Transformers. Run each block in a fresh shell from the repository root after creating `lab21/grasp`. The download commands pin the upstream files. Subsequent training and prediction use local checkpoints.

### OpenVLA predicts the next action symbol

[OpenVLA-7B](https://huggingface.co/openvla/openvla-7b) reads one image and a language prompt. Choose the overhead image explicitly and set the horizon to one. The [adapter](robodatakit/vla_open.py) sends the image through the checkpoint processor. It asks “What action should the robot take to lift the red block?” and appends one action token per coordinate plus an end token.

The [upstream tokenizer](https://github.com/openvla/openvla/blob/main/prismatic/vla/action_tokenizer.py) places 256 edges between −1 and 1. For vocabulary size $N$, the token is $N-\mathrm{digitize}(z,\mathrm{edges})$. For the original tokenizer, a normalized zero maps to 31,872. The decoder uses the 255 interval centers. The upper endpoint shares the final center with its adjacent interval.

Training minimizes next-token cross-entropy on the action suffix and end token. Labels of −100 exclude prompt, image and padding positions. LoRA updates the query and value projections in language self-attention. During inference, greedy generation chooses only action symbols and emits exactly one per coordinate. The adapter converts them to the local robot's units.

```bash
python3.12 -m venv .venv-open
source .venv-open/bin/activate
python -m pip install ".[openvla,sim]"
hf download openvla/openvla-7b --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f \
  --local-dir lab21/base-open
```

Review the downloaded [model and processor code](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f) before granting execution permission. Each load requires an explicit flag. Use a CUDA device with room for the base weights, activations and optimizer. The following example uses the local checkpoint and one decision per update.

```bash
export HF_HUB_OFFLINE=1
robodatakit vla-train lab21/grasp --backend openvla --source lab21/base-open \
  --trust-remote-code --device cuda --camera top --horizon 1 \
  --instruction "lift the red block" --rank 4 --alpha 4 --lr 0.0001 \
  --steps 40 --batch-size 1 --validation-limit 6 --output lab21/open
robodatakit vla-predict lab21/grasp lab21/open --source lab21/base-open \
  --trust-remote-code --device cuda --frame 5
```

To evaluate the adapter on the same 24 scenes as the CPU reference, run the following command in the OpenVLA environment.

```bash
robodatakit vla-grasp lab21/open --source lab21/base-open --trust-remote-code \
  --device cuda --instruction "lift the red block" --trials 12 --output lab21/open-grasps.json
```

The [OpenVLA integration test](tests/test_vla_open.py) checks the full parameter index and 64 target projections without allocating the 7B weights. It then trains a reduced, randomly initialized model with the official processor and model class. This verifies the token and gradient path. A pretrained 7B grasp rate requires a separate run with the downloaded weights.

### SmolVLA refines a noisy action chunk

[SmolVLA](https://huggingface.co/docs/lerobot/smolvla) combines ordered images, instruction tokens and robot state. Its **action expert** is a network that reads these features and refines a candidate sequence. The [LeRobot adapter](robodatakit/vla_smol.py) assigns the selected views to the checkpoint's camera slots in order. It preserves the padded projection widths while changing the number of active state and action coordinates. The base checkpoint accepts one to three views, up to 32 state and action coordinates each, and horizons from 1 to 50.

The training objective is **flow matching**. Given a demonstrated chunk $a$, Gaussian noise $\epsilon$ and a sampled time $t$, the model sees $x_t=(1-t)a+t\epsilon$. It learns the velocity $\epsilon-a$ by minimizing squared error on the active channels. At inference, the [base checkpoint](https://huggingface.co/lerobot/smolvla_base) starts at noise and takes ten Euler steps toward $t=0$. Each step subtracts one tenth of the estimated velocity.

LoRA adapts the action expert's query and value projections along with five projections for state, action and time. Rank four adds 185,664 trainable values to 450,046,176 frozen values. The policy snapshot contains the visual and language weights. The nested `vlm` directory supplies the corresponding processor and configuration.

```bash
python3.12 -m venv .venv-smol
source .venv-smol/bin/activate
python -m pip install ".[smolvla,sim]"
hf download lerobot/smolvla_base config.json model.safetensors \
  --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 --local-dir lab21/base-smol
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --include "*.json" "*.txt" \
  --local-dir lab21/base-smol/vlm
export HF_HUB_OFFLINE=1
robodatakit vla-train lab21/grasp --backend smolvla --source lab21/base-smol \
  --instruction "lift the red block" --rank 4 --alpha 4 --lr 0.0002 \
  --steps 40 --batch-size 1 --horizon 2 --validation-limit 6 --output lab21/smol
robodatakit vla-predict lab21/grasp lab21/smol --source lab21/base-smol --frame 5
robodatakit vla-grasp lab21/smol --source lab21/base-smol --instruction "lift the red block" \
  --trials 1 --output lab21/smol-grasps.json
```

A short run verifies the data path and reload. For a performance study, fix the camera set, horizon, update budget, validation coverage and simulator seeds across models. Repeat with independent training seeds. The [paired study](STUDY.md) explains how to separate variation across scenes from variation across training runs.

## Evaluate what the robot actually does

The training report gives **mean absolute error** (MAE) for each coordinate before and after adaptation. `mae_by_action` averages over all positions in complete chunks. `first_mae_by_action` measures the command the robot would execute now. The optional validation limit selects evenly spaced windows in partition order. Both evaluations use the same indices and sampling seed.

On the CPU reference run, the first-command vertical error fell from 46.30 mm to 3.73 mm. At frame 5 of validation episode 1016, the predicted height was about 115 mm and the target was 121 mm. At this point we know how closely the model follows an expert's observation. The next test replaces that observation with one caused by the model's own action.

```python
from robodatakit.grasp import GraspEnv, HORIZON
from robodatakit.vision_corpus import timed_state
from robodatakit.vla import load_policy

policy = load_policy("lab21/lift")
with GraspEnv(size=policy.spec["size"]) as env:
    state = env.reset(seed=2_000_000, shifted=True)
    policy.reset()
    for step in range(HORIZON):
        top = env.observe()[0:1]
        chunk = policy.predict(top, timed_state(state, step), "lift the red block")
        state, info = env.step(chunk[0])
    print(info["success"], info["held"], info["lost"])
```

The controller sends only the first command, observes both cameras again and replans every 100 ms. The [grasp evaluator](robodatakit/vision_rollout.py) repeats this loop for 24 decisions. The block must rise at least 8 cm above its settled height. Both pads must maintain contact throughout the final four intervals. Losing contact after acquisition disqualifies the trial. A held-out seed of at least 1,000,000 keeps evaluation scenes separate from demonstration seeds.

For $k$ successful trials among $n$ scenes, the estimate is $k/n$. Each suite reports a 95% Wilson interval. With $p=k/n$ and $z=1.96$, its endpoints are

$$
\frac{p+z^2/(2n)\ \pm\ z\sqrt{p(1-p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

Return to the original CPU environment for the next command. Inspect `records` in the output to distinguish missed contact from a dropped block. The first trial also includes the proposed and executed actions, images and height history.

```bash
robodatakit vla-grasp lab21/lift --instruction "lift the red block" \
  --trials 12 --seed 2000000 --output lab21/repeated.json
```

## Change just the instruction

All the grasp demonstrations ask for the same task. Their success rate alone cannot establish that the policy uses language. The [mobile experiment](robodatakit/vla_scenario.py) pairs two requests at each initial distance. For one request the teacher approaches, waits after a loss and searches again. For the other it continues surveying. Both episodes at 2.9 m and 3.1 m enter training. Both episodes at 3.0 m enter validation. The final comparison begins at 3.2 m.

The mobile policy receives a projected front view, tracking and measurement flags, range, bearing and the time since the last track. A value of −1 identifies a track that has never appeared. The three targets are one-hot vectors for `wander`, `approach` and `wait`. The controller selects the largest score in the first predicted row. It receives the next observation only after the [simulator](SCENARIO.md) advances the robot and the person.

```bash
printf '%s\n' '{"distance": 3.2}' > lab21/scene.json
robodatakit vla-scenario approach_side lab21/mobile --parameters lab21/scene.json \
  --instruction "Find the person and approach." --output lab21/follow.json
robodatakit vla-scenario approach_side lab21/mobile --parameters lab21/scene.json \
  --instruction "Continue the survey." --output lab21/continue.json
```

The learned reference policy starts with `approach` in the first run and `wander` in the second. In the first run the track expires at 5.80 s. The policy waits, searches and begins a new approach at 8.67 s. It reaches the person at 13.73 s. The `success` field always measures arrival. A survey can correctly continue for the full 20 seconds with that field set to false.

To collect another set of paired demonstrations, run `robodatakit vla-scenario-demo --output lab21/new-activities`. The corpus includes its own episode instructions. Run `robodatakit vla-train lab21/new-activities --backend reference --rank 2 --alpha 2 --lr 0.008 --batch-size 48 --steps 350 --output lab21/new-mobile` to fit a second activity adapter. The [scenario chapter](SCENARIO.md) shows how to vary the camera calibration, replay measured head motion and reconstruct the images behind each decision.

[Guide](GUIDE.md) · [Online monitoring](FEEDBACK.md) · [Release history](CHANGELOG.md)
