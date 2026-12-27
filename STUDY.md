# RoboDataKit v1.4 · Does aligning training images with commands improve grasp success?

The same cube starts at the same position in two trials. The first gripper raises it **11.8 cm** and the second raises it **12.1 cm**. The first grasp passes the test. The second fails.

The [previous chapter](ANNOTATION.md) used two cameras to track a cube after it slipped from a raised gripper. Here we can inspect both finger contacts directly in the MuJoCo physics simulator. The second gripper touched both sides of the cube, lost contact on at least one side and recovered. The final image conceals that interruption.

Both trials use the same kind of **policy**, a model that selects the next command from observations. We train two policies with identical initial parameters, demonstrations and update counts. Only the timing of the training images differs. The first policy sees the image captured just before the command. The second sees an image captured 0.2 seconds earlier.

**Does the difference persist when the cube moves? What if we train the models again from a different initialization?** The first question requires testing both policies at the same positions. The second requires repeating the entire training comparison independently.

## 1. Read the experiment one pair at a time

Start with the completed experiment. Run these commands from the repository root with Python 3.12. The [scene records](reference/study-grasp.json) contain the results of every training run and grasp. The `study-report` command checks their fingerprint, recomputes the statistics and writes a standalone report to a new directory. This step requires only the base installation.

```bash
python -m pip install .
robodatakit study-report reference/study-grasp.json --output lab14/reference
```

Open `lab14/reference/report.html`. The first policy predicts a sequence of consecutive commands and is called an Action Chunking Transformer (ACT). Keep **ACT** and **Standard** selected. Choose **Camera lag of 2 frames** and select the first cell in the first row of the scene table to inspect the opening pair.

![Matched ACT trials at standard positions. Selecting the two-frame camera delay reveals success rates by training seed, individual outcomes and the contact interruption in the first scene.](docs/study-grasp.png)

- **Read across a row.** A training seed determines the random numbers used for initialization and sampling. Seed 101 identifies a pair of trained policies. Of 12 positions, three yield success only with aligned images, two only with delayed images and seven yield the same outcome. The aligned policy gains one success, a difference of $1/12$ or about 8.3 percentage points.
- **Read down a column.** Hold the cube position fixed and compare 12 independent training repetitions. A green plus means only the full pipeline succeeds. An orange minus means only the control succeeds. Both colors can occur at the same position.
- **Combine the rows.** Of 144 pairs, 69 favor alignment, 15 favor delayed images, 38 succeed under both conditions and 22 fail under both. The policies achieve 107 and 53 successes respectively, a gap of **37.5 percentage points**.

Choose **Export paired data** to check each cell. The 144 pairs of outcomes come from just 12 pairs of trained policies. That distinction determines how we estimate uncertainty.

## 2. Isolate one change at a time

Correcting state readings, adjusting clocks, revising phase labels and widening position coverage all at once would leave the source of any improvement unclear. An **ablation experiment** starts with the full pipeline, removes one operation and retrains. Each comparison estimates the contribution of one operation when the other three remain active.

We reuse the [two-camera grasping task from v1.0](VISION.md). The expert issues 24 commands per grasp at 10 Hz. Each command sets three position targets and a jaw opening. Indices start at zero, so F10 denotes decision index 10. Commands F10, F11 and F12 progressively close the gripper.

| Condition | Change relative to the full pipeline | Evidence in the records |
|---|---|---|
| `full` | Repair isolated spikes, correct camera clocks, favor windows starting at closure and select for position coverage | Common reference for all four operations |
| `unclean` | Keep one erroneous lateral position reading per episode | State fingerprint changes while actions and images match |
| `lagged` | Match both cameras to commands by recording time | Image indices change while states and commands match |
| `noisy` | Shift all closure labels four frames later | Preferred starts change while images, states and commands match |
| `random` | Sample the same number of whole demonstrations at random | Source identifiers and coverage radius change |
| `raw` | Retain all three perturbations and sample at random | Same source identifiers as `random` within a seed |

Every condition selects 48 of the same 96 training demonstrations. Another 16 intact episodes validate the command predictions. For evaluation, generate two sets of 12 new cube positions. Both coordinates lie within ±7 cm in the standard set. At the edge, both coordinates lie within ±10 cm and at least one has magnitude 8 cm or greater.

The [experiment plan](examples/study_grasp.json) fixes 12 training seeds, the budget and the evaluation scenes. We also train Diffusion Policy, which generates commands by progressively removing noise. Two policies and six conditions give $12 \times 2 \times 6 = 144$ training runs. Resetting the gripper and cube at all 24 positions per run gives **3,456 closed-loop grasps**. In a closed loop each command determines the observation that follows.

## 3. Trace each data intervention into training

[`treatment`](robodatakit/study_data.py) introduces controlled perturbations into copies of the training demonstrations and returns the modified inputs and an audit record. The validation demonstrations, test scenes and cameras at execution remain unchanged. This separates exposure to faulty training data from sensor failures at execution.

### Which command survives state correction?

Suppose three consecutive lateral measurements are 20, 95 and 20 mm. The middle reading jumps by 75 mm and immediately returns. Deleting the entire frame would also change the relationship between images and commands. Instead, preserve the command and estimate the middle position from its neighbors.

For each demonstration, the source identifier determines a frame from F6 through F17 and a spike of +75 or −75 mm in the measured lateral position. The detector reads only the perturbed sequence. When the two successive changes have opposite signs and both exceed 50 mm in magnitude, it replaces the middle reading with the mean of its neighbors.

```python
import numpy as np
from robodatakit.study_data import repair_spikes

q = np.array([[0.020], [0.095], [0.020]])
fixed, hits = repair_spikes(q)
assert hits == [1]
np.testing.assert_allclose(fixed[:, 0], [0.020, 0.020, 0.020])
```

The implementation subtracts each neighbor from the middle value. Equal signs identify a local peak or trough. The known location of the injected spike serves only for verification afterward. Interpolation is accurate here because the robot finishes moving horizontally before it descends. For persistent faults or genuine reversals, consider [review and interval trimming](CLEAN.md) and a separate experiment controlling for the amount of data left after trimming.

### Which image accompanies F10?

[Cross-format conversion](INTEROP.md) distinguishes acquisition time from recording time. Here one tick equals one control cycle. The camera captures an image at tick $i$ and the recorder writes it at $i+2$. Selecting the latest recording at or before F10 retrieves F8. Subtracting the known two-frame delay restores F10.

```python
from robodatakit.study_data import camera_rows

late = camera_rows(lag=2, corrected=False)
aligned = camera_rows(lag=2, corrected=True)
assert late[:5].tolist() == [0, 0, 0, 1, 2]
assert (late[10], aligned[10]) == (8, 10)
```

`camera_rows` uses `searchsorted(..., side="right") - 1` to select the last index at or before a command. If the episode has no earlier image, the sampler repeats its first frame. Both views use the same indices. The experimental delay is known. On physical recordings, estimate it with acquisition clocks or a synchronization signal first.

### How can labels influence a model that never reads them?

Phase labels determine which movements the policy practices most often. In the script, the commanded opening narrows from F10 through F12. These verified indices define the correct closure labels. The shifted condition moves preferred starts to F14 through F16, when the gripper is already rising.

[`PhaseReplay.draw`](robodatakit/study_train.py) samples episodes uniformly and assigns starts to 64 windows per batch. It draws 32 starts uniformly from all 24 frames and 32 uniformly from the three preferred indices. The comparison uses the same random draws with a different list of three preferred indices.

```python
import numpy as np

frames = np.arange(24)
close = np.array([10, 11, 12])
def start_mass(priority):
    return 0.5 * np.isin(frames, close).mean() + 0.5 * np.isin(priority, close).mean()

assert start_mass(close) == 0.5625
assert start_mass(close + 4) == 0.0625
```

With correct labels, an average of 36 windows per batch begin during closure. A four-frame shift reduces that number to four. These counts refer to **window starts**. Windows starting earlier can also contain closure commands. During evaluation the only timing input is the elapsed fraction of the task. The policy cannot see review labels or future actions. To assess the [model drafts and human revisions from the previous chapter](ANNOTATION.md), map their respective boundaries to the same demonstration timeline and substitute the resulting sets of preferred starts.

### Does broader position coverage help the gripper?

Represent each training demonstration by its planar target coordinates at F10. Start with the smallest source identifier and repeatedly select the position farthest from the current set until it contains 48 demonstrations. This is [greedy K-Center selection from v0.8](CURATION.md). Equal quality scores prevent another preference from influencing the comparison.

Let $P$ be the candidate pool and $S$ the set of selected positions. The distance from a position $x$ to the closest selected position is $d(x,S)$. The maximum of these distances is the **coverage radius**. A smaller radius places even the least represented candidate closer to a selected demonstration.

$$
R(S)=\max_{x\in P}\min_{s\in S}\lVert x-s\rVert_2
$$

Only the 96 training candidates enter $P$. Greedy selection gives a radius of 12.18 mm. Sampling without replacement gives an average of 29.72 mm over 12 runs. Both methods use 48 demonstrations. Coverage improves measurably, but can the policy use that extra variation?

## 4. Train two policies on the same demonstrations

The model uses the current and two preceding observations to predict four commands starting now. A short history repeats the first frame. A validity mask excludes missing targets near the end of an episode. At execution the controller issues the first command and waits for a new observation before predicting again. Both policies must therefore handle deviations caused by their own actions.

### Control what the image encoder learns

The [visual encoder](robodatakit/vision_features.py) processes both 64 × 64 color images with a shared compact residual network. Each representation includes the network features and color values from an 8 × 8 thumbnail. The encoder first practices predicting the expert command from a randomly sampled training image. Freeze its weights after 160 updates. Concatenate overhead and oblique features in a fixed order, project them to 32 dimensions and append the gripper state.

Only the selected training demonstrations contribute to means and standard deviations for features, states and actions. Within a seed, identical image and action fingerprints allow reuse of the pretrained encoder. State measurements and phase labels play no role in this stage, so the corresponding controls can share it. A change in image timing or episode selection requires a new fit.

### Vary how the model learns action sequences

[ACT](https://arxiv.org/abs/2304.13705) assigns a learned query vector to each of the four forecast positions. During training, it infers a random latent variable from past observations and expert commands. The decoder uses that variable to reconstruct the actions. The objective combines mean absolute error on valid entries with a penalty of weight 0.01 that encourages a standard normal latent distribution. With future commands unavailable at execution, ACT sets the latent variable to zero.

[Diffusion Policy](https://arxiv.org/abs/2303.04137) learns to remove noise. Training adds random noise $\epsilon$ to a standardized action chunk $u$. Two coefficients depend on the noise level and satisfy $\alpha^2+\sigma^2=1$. Given noisy actions $x$, the noise level and the observation history, the model learns to predict the auxiliary quantity $v$.

$$
x=\alpha u+\sigma\epsilon,\qquad v=\alpha\epsilon-\sigma u
$$

The expression $\alpha x-\sigma v$ recovers the action. Inference starts from random noise and progressively removes it over eight levels. Resetting the inference stream before each trial gives paired policies the same initial noise. See [`ACTChunk` and `DiffusionChunk`](robodatakit/bc_models.py) for the compact implementations of both losses and the sampling loop.

The two training curves track different objectives. Comparing the impact of a data change requires a common measure of policy behavior.

### Start each policy from the same initialization within a seed

[`run_seed`](robodatakit/study_train.py) derives separate seeds for the policy, visual encoder and window sampler. Each condition starts with a new policy and optimizer and resets its random streams. The AdamW optimizer performs 800 updates at a learning rate of 0.001. No policy parameters carry over from the preceding condition.

The following check uses the published records to test whether the sampling change reaches the optimizer. The full and shifted-label conditions have identical training arrays and different sampling preferences. If their training traces also matched exactly, the sampler connection would warrant inspection.

```python
import json
from pathlib import Path

study = json.loads(Path("reference/study-grasp.json").read_text(encoding="utf-8"))
arms = {a["variant"]: a for a in study["audits"][0]["audits"]}
for field in ("train_ids", "state_sha256", "images_sha256", "action_sha256"):
    assert arms["full"][field] == arms["noisy"][field]
assert arms["full"]["priority"] == [10, 11, 12]
assert arms["noisy"]["priority"] == [14, 15, 16]
runs = {r["variant"]: r for r in study["runs"] if r["model"] == "act" and r["seed"] == 101}
assert runs["full"]["warmup_trace"] == runs["noisy"]["warmup_trace"]
assert runs["full"]["trace"] != runs["noisy"]["trace"]
```

## 5. Compare prediction error with grasp success

**Offline prediction** follows the expert path. The 16 validation demonstrations provide 384 decision points. At each point, divide the absolute error of the first predicted command by the corresponding axis range. The x, y, height and opening ranges are 290, 290, 150 and 70 mm. Averaging across all four axes and all starts gives the [normalized mean absolute error](robodatakit/training_eval.py), stored as `nmae`. The table reports it as a percentage of range. Lower is better.

**Closed-loop grasping** lets the policy choose its path. Each 0.1-second control interval contains 50 physics steps. The [contact test](robodatakit/grasp.py) checks both fingers and the cube height relative to its settled position at each step. After the first bilateral contact, any interruption sets `lost`. Every physics step in the last four control intervals must maintain bilateral contact and at least 8 cm of lift.

```python
import json
from pathlib import Path

study = json.loads(Path("reference/study-grasp.json").read_text(encoding="utf-8"))
trials = [t for r in study["runs"] for group in r["rollout"].values() for t in group]
assert len(trials) == 3456
assert all(t["success"] == (t["held"] >= 4 and not t["lost"]) for t in trials)
print(sum(t["held"] >= 4 and t["lost"] for t in trials))  # 420
```

In 420 trials the cube remained elevated throughout the final 0.4 seconds despite an earlier loss of contact. The second grasp in the opening example belongs to this group. The criterion requires continuous contact, so even a brief interruption fails the trial. Loss of contact alone cannot establish that the cube reached the table. An expert script with access to the initial coordinates succeeds in all 24 scenes. A script that leaves the jaws open fails all 24. The `controls` field stores these 48 checks separately.

### Results at standard positions

| Training condition | ACT error | ACT success | Diffusion Policy error | Diffusion Policy success |
|---|---:|---:|---:|---:|
| Full pipeline | 1.92% | 74.3% | 3.30% | 10.4% |
| Keep spikes | 2.10% | 67.4% | 3.41% | 9.7% |
| Camera lag of 2 frames | 4.45% | 36.8% | 5.12% | 0.0% |
| Shift phase labels | 2.49% | 79.2% | 3.07% | 7.6% |
| Random sampling | 2.13% | 65.3% | 3.38% | 10.4% |
| Disable all four | 5.71% | 24.3% | 5.31% | 0.0% |

Camera alignment gives the largest mean success difference for both policies. Phase labels yield a more complicated result. Correcting them reduces ACT prediction error from 2.49% to 1.92% while success falls from 79.2% to 74.3%. Improving position coverage leaves mean Diffusion Policy success unchanged at 10.4%. In the underlying trials, 11 pairs favor coverage and 11 favor random selection. Identical means can mask disagreement on individual scenes.

The edge positions test behavior outside the training region. The full pipeline achieves 27.8% for ACT and 2.1% for Diffusion Policy. With camera lag, these rates fall to 6.9% and 0.0%. These results suggest positions to study in a subsequent experiment. The primary tests below cover the four single-factor comparisons at standard positions for each policy, eight comparisons in total.

## 6. How stable is a gap of 37.5 percentage points?

With seed 102 the aligned ACT policy succeeds in 11 more trials than the delayed policy. With seed 110 it succeeds in two fewer trials. To assess stability across retraining, preserve these differences before averaging.

Let $w_s$ be the number of scenes in which only the full pipeline succeeds for seed $s$, and $l_s$ the number in which only the control succeeds. Each pair shares $m$ scenes, and there are $n$ training pairs. Shared successes and failures cancel in the numerator but remain in the denominator.

$$
d_s=\frac{w_s-l_s}{m},\qquad \Delta=\frac{1}{n}\sum_{s=1}^n d_s
$$

Match models by policy, condition and training seed, then match scenes by region and identifier. [`summarize`](robodatakit/study_stats.py) checks that each planned combination occurs exactly once. The code below reconstructs the 12 net success counts for ACT. The next two examples reuse these variables.

```python
import json
from pathlib import Path
import numpy as np

study = json.loads(Path("reference/study-grasp.json").read_text(encoding="utf-8"))
plan = study["plan"]
pairs = {}
for run in study["runs"]:
    if run["model"] == "act":
        pairs[run["seed"], run["variant"]] = {
            t["seed"]: int(t["success"]) for t in run["rollout"]["in_domain"]
        }

gaps = []
for seed in plan["seeds"]:
    full, late = pairs[seed, "full"], pairs[seed, "lagged"]
    assert full.keys() == late.keys()
    gaps.append(sum(full[i] - late[i] for i in full))
gaps = np.array(gaps)
print(gaps.tolist())  # [1, 11, 1, 7, 10, 7, 0, 6, -1, -2, 8, 6]
print(100 * gaps.mean() / plan["trials"])  # 37.5
```

### Estimate variation by resampling entire training pairs

The 12 trials for one model share parameters. Treating each trial as an independent training run would inflate the sample size. Sample 12 rows with replacement from the 12 observed rows and compute the mean difference. Repeat 10,000 times and take the 2.5th and 97.5th percentiles to obtain a [paired bootstrap confidence interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

```python
rng = np.random.default_rng(1400)
resampled = rng.choice(gaps, size=(10_000, len(gaps)), replace=True)
means = 100 * resampled.mean(axis=1) / plan["trials"]
print(np.quantile(means, [0.025, 0.975]).round(1))  # [17.4 56.9]
```

This interval measures training variation conditional on the candidate pool, validation set, test positions and inference noise. The random sampling condition also includes variation in the selected demonstrations. Inference about new collections or new test positions would require independent variation of those sources and a sampling design that accounts for them.

### Exchange conditions to compute a two-sided p-value

Assume that under the null hypothesis the two outcomes within each seed pair are exchangeable and the pairs are independent. Exchanging a pair multiplies its difference by −1. Twelve rows admit $2^{12}=4096$ sign combinations. The fraction with an absolute difference at least as large as the observed one is the p-value for the [two-sided paired permutation test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

```python
sums = np.array([0])
for gap in gaps:
    sums = np.concatenate((sums + gap, sums - gap))
extreme = np.abs(sums) >= abs(gaps.sum())
print(extreme.sum(), len(sums), extreme.mean())  # 48 4096 0.01171875
```

Integer net success counts preserve exact ties. For more than 16 training seeds, the implementation samples 100,000 random sign combinations and adds one to both the extreme count and the total before dividing. A single seed yields only descriptive differences, with no interval or test.

### Control false positives across eight comparisons

With more comparisons, even a collection of ineffective treatments can produce a small p-value. The [Holm procedure](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) treats the eight primary tests as one family and controls the probability of at least one false rejection. Sort the raw p-values from smallest to largest. Multiply them by 8, 7, 6 and so on down to 1. Take the running maximum, cap it at 1 and restore the original order.

| Policy | Operation restored | Success difference in percentage points | Individual 95% interval in percentage points | Raw p | Holm-adjusted p |
|---|---|---:|---:|---:|---:|
| ACT | State correction | +6.9 | [−4.2, 18.1] | 0.3242 | 1.0000 |
| ACT | Camera alignment | **+37.5** | [17.4, 56.9] | 0.0117 | 0.0820 |
| ACT | Correct closure labels | −4.9 | [−14.6, 4.9] | 0.4316 | 1.0000 |
| ACT | Coverage selection | +9.0 | [−3.5, 21.5] | 0.2324 | 1.0000 |
| Diffusion Policy | State correction | +0.7 | [−2.1, 3.5] | 1.0000 | 1.0000 |
| Diffusion Policy | Camera alignment | **+10.4** | [4.9, 16.7] | 0.0078 | 0.0625 |
| Diffusion Policy | Correct closure labels | +2.8 | [−1.4, 8.3] | 0.5000 | 1.0000 |
| Diffusion Policy | Coverage selection | 0.0 | [−5.6, 6.3] | 1.0000 | 1.0000 |

The smallest raw p-value comes from camera alignment for Diffusion Policy. Four of the 12 training pairs tie and all eight remaining pairs favor alignment. There are only $2^8$ effective sign combinations. Both extreme signs count, giving a minimum two-sided p-value of $2/256$. Multiplying by 8 gives 0.0625. ACT ranks second and its raw p-value multiplied by 7 gives 0.0820.

**None of the eight comparisons meets the adjusted 0.05 significance threshold.** The intervals estimate uncertainty for individual comparisons. The tests control false positives across all eight. The observations make camera alignment a priority for independent replication. They leave the value of the other three operations unresolved.

The combined control measures the difference for the entire pipeline. ACT increases from 24.3% to 74.3%, a gain of 50.0 percentage points. Each single-factor effect assumes that the other three operations remain active, so adding those effects would ignore interactions. To test whether alignment changes the benefit of accurate labels, hold cleaning and selection fixed and add one condition with both delayed images and shifted labels. Estimate the benefit of label correction with and without alignment and subtract those two gains within each seed.

## 7. Repeat the training experiment

Use Python 3.12, new output directories and the [offscreen rendering setup from v1.0](VISION.md). On headless Linux, install OSMesa and GLFW and set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`. These commands train on the CPU without downloading pretrained weights.

```bash
python -m pip install -c reference/study-py312.txt ".[vision,sim]"
robodatakit grasp-demo --train 96 --validation 16 --size 64 --seed 1000 --output lab14/grasp
robodatakit study lab14/grasp --plan examples/study_grasp.json --workers 4 --output lab14/full
robodatakit study-report lab14/full/report.json --output lab14/recheck
```

Before training, [`run_study`](robodatakit/study.py) writes `protocol.json` with the plan, dataset fingerprint, training and validation sources, software versions and results of the scripted controls. The option `--workers 4` assigns different training seeds to four processes. Use the default single process when memory is limited. Each process reads and verifies the same snapshot independently. The final report uses the seed order in the plan.

To check the environment first, run `robodatakit study lab14/grasp --plan examples/study_smoke.json --output lab14/smoke`. The [small plan](examples/study_smoke.json) uses one seed and two updates per policy to exercise training, rendering, analysis and reporting together.

| Question | Fields in `report.json` |
|---|---|
| Which demonstrations and images entered training? | `train_ids`, `camera_rows`, `spikes` and `priority` for each condition in `audits` |
| When did training diverge? | `warmup_trace`, `trace` and `metrics` in `runs` |
| Did the fingers lose contact after grasping? | `lost`, `held` and `final_height` in each `rollout` by region and scene |
| How do individual outcomes yield the table? | `per_seed`, `delta`, `ci95`, `p` and `p_holm` in `stats.comparisons` |

Repeating the reference experiment with the installed command in the same environment reproduced all training traces and scene records. When changing renderers, compare image fingerprints first. The success rates here apply to these simulated tasks. To study physical performance, fix the acquisition batch and task and repeat the comparison on independent hardware trials.

The opening pair reveals a contact interruption. One row shows how the result changes with position. Twelve rows expose the variation across training runs. Each comparison rests on a record of the exact inputs used. If preparation stops midway through a larger collection, which results can safely be reused when the job resumes? [The next chapter](INFRASTRUCTURE.md) follows that question from individual shards to a complete dataset version.

[Guide](GUIDE.md) · [Visual annotation](ANNOTATION.md) · [Roadmap](ROADMAP.md)
