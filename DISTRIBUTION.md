# RoboDataKit v0.7 · Choosing what to demonstrate next

One synthetic robot performs 72 pick-and-place demonstrations. Grouped by task, these comprise 40 blocks, 24 tea bags and eight erasers. Grouped by route, they form four equally sized sets of 18. **If the next recording session allows 16 more demonstrations, which ones should the operator collect?**

[Quality scoring](QUALITY.md) identifies risks in individual demonstrations. A collection of excellent demonstrations can still concentrate on a few tasks or a small region of space. The synthetic task separates route from task identity. A second dataset, 50 recorded SO-101 grasps, shows how much movement can vary within a single task.

| Scale | Observation | Question |
|---|---|---|
| Frame | A state and the corresponding command | Which values occur frequently, and how often do commands approach their limits? |
| Episode | One complete demonstration | How long do demonstrations last, and which movement sequences recur? |
| Space | A three-dimensional grid cell, called a voxel, in a fixed coordinate system | Where has the tool been, and which regions remain empty? |

A one-second pause at 20 Hz contributes 20 frames but may add neither a route nor a voxel. The report retains episode identifiers so each aggregate can be checked against [synchronized replay](REPLAY.md).

## 1. Generate two comparable reports

From the repository root, create a Python 3.12 environment and generate the 72 synthetic demonstrations. The last two commands check whether the analysis recovers the four routes and whether the results persist as the analysis settings change. Numerical libraries may compile code on first use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/analysis-py312.txt ".[analysis]"
python examples/make_distribution_demo.py routes
robodatakit analyze routes --config examples/distribution_demo.json \
  --html routes.html --json routes.json
python examples/validate_modes.py routes routes.json
python examples/sensitivity.py routes examples/distribution_demo.json
```

Open `routes.html`. Toggle the scatter plot between primary task and cluster colors. Each point represents an episode. The primary task occupies the most frames. A cluster groups demonstrations with similar motion. Select a cluster to inspect the recorded episode nearest its center. **View path** shows the tool's trajectory in three coordinate planes. Section 7 explains how a complete demonstration becomes one point.

Now analyze the [public SO-101 recordings](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657). All demonstrations share one task, so the analysis focuses on differences within that task. Only numerical tables are required. If the full dataset is available, skip the download and replace `so101-numeric` with its directory.

```bash
sh examples/fetch_so101.sh so101-numeric
robodatakit analyze so101-numeric --config examples/distribution_so101.json \
  --html so101.distribution.html --json so101.distribution.json
python examples/sensitivity.py so101-numeric examples/distribution_so101.json
```

Choose new report paths outside the dataset. Adding `--episode 20 --episode 14 --episode 41` recomputes every statistic on that subset. To examine those episodes in the full population, use the original report. `--no-umap` skips the nonlinear projection while retaining the linear projection, clustering and workspace measurements.

The Python interface returns the same report structure.

```python
from pathlib import Path
import json
from robodatakit import analyze_dataset, write_distribution

cfg = json.loads(Path("examples/distribution_demo.json").read_text())
r = analyze_dataset("routes", cfg, title="Distribution of pick-and-place trajectories")
print(r["tasks"]["effective"], r["diversity"]["pca_dims"])
for group in r["diversity"]["clusters"]:
    print(group["id"], group["size"], group["representative"])
write_distribution(r, "routes", html_path="inspect.html", json_path="inspect.json")
```

## 2. Establish episode boundaries

The arm often resets between grasps. Counting a reset as an action change would introduce a spurious jump. [LeRobot v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) allows episodes to share a file. The analyzer reads each episode's shard, global index range and length, then checks records by `episode_index`. Incorrect row order can affect several episodes in a shard.

For an episode of `T` frames with `Dq` state channels and `Du` command channels, the analyzer retains times `t[T]`, states `q[T,Dq]`, commands `u[T,Du]` and task frame counts. Time must increase strictly. By default, each interval must fall within 20% of the nominal period `1/fps` plus one microsecond.

Time discontinuities, missing frames, duplicate indices, nonfinite values or fewer than two frames exclude the entire episode. The `excluded` field records the reasons. A corrupt manifest, conflicting task vocabulary or empty valid cohort stops analysis. The command returns `0` on success, `1` after writing a report with exclusions and `2` when analysis cannot finish.

Task, joint and spatial statistics use all valid original frames. Only equal-length trajectory features require resampling. For a [cleaned dataset](CLEAN.md), use `lineage.parquet` to identify segments from the same source demonstration. Quality scores enter the later selection stage.

## 3. Account for the effect of episode length

Suppose one episode contains one frame each of tasks A and B. A second contains eight frames of B. A uniformly sampled frame has a 10% chance of showing A. Choosing an episode uniformly before sampling a frame raises that probability to 25%.

For $E$ episodes, let episode $e$ contain $T_e$ frames, of which $n_{ej}$ belong to task $j$. The two sampling schemes give different task shares.

$$
p_j^{frame}=\frac{\sum_e n_{ej}}{\sum_e T_e},\qquad
p_j^{episode}=\frac1E\sum_e\frac{n_{ej}}{T_e}.
$$

The first weights frames equally. The second gives each episode one vote divided among its tasks. A third measure counts episodes containing a task. Half the episodes above contain A. These presence rates can sum to more than 100% across tasks.

```python
import numpy as np

def frequencies(counts):
    # Rows represent episodes. Each task column counts frames, including zero for absent tasks.
    c = np.asarray(counts, dtype=float)
    frame = c.sum(0) / c.sum()
    episode = (c / c.sum(1, keepdims=True)).mean(0)
    p = frame[frame > 0]
    H = float(-p @ np.log(p))
    return frame, episode, np.exp(H), H / np.log(len(frame)) if len(frame) > 1 else None

print(frequencies([[1, 1], [0, 8]]))
```

[Entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) measures how evenly the task shares are distributed. Its value is $H=-\sum_{p_j>0}p_j\ln p_j$. The effective number of tasks, $\exp H$, equals $K$ for $K$ equally represented tasks. Normalized entropy $H/\ln K$ uses the declared vocabulary size and is undefined for $K=1$.

The JSON fields `tasks.entropy`, `effective` and `normalized_entropy` use frame shares. The interface recalculates them when the weighting changes. The scatter plot uses the most frequent task per episode, breaking ties by smaller task identifier. `episodes[].task_frames` retains the counts.

The synthetic tasks contain 40, 24 and eight episodes, contributing 5,262, 3,342 and 1,249 frames respectively. The eraser task accounts for 11.11% of episodes but 12.68% of frames because its demonstrations tend to last longer.

**How long is an episode?** At uniform spacing, $T$ samples span $(T-1)/fps$ seconds. Displaying every frame for one period takes $T/fps$ seconds. The report uses the measured span `t[-1] - t[0]` and records frame count separately. P05, P50 and P95 denote the 5th, 50th and 95th percentiles. SO-101 has a median of 230.5 frames, the mean of the two middle counts, and a median span of 7.65 seconds.

```python
def describe(x):
    x = np.asarray(x, dtype=float)
    counts, edges = np.histogram(x, bins=24)
    return np.percentile(x, [5, 50, 95]), x.mean(), x.std(ddof=0), counts, edges
```

Longer demonstrations receive more weight under uniform frame sampling. For an unpadded window of length $L$, an episode provides $\max(T-L+1,0)$ valid starts. Estimating actual training exposure requires the trainer's padding, sampling and task weighting rules.

## 4. Measure joint and command distributions

Even within a task, the arm can turn in different directions or close the gripper at different times. `observation.state` records sensor readings and `action` records commands. Verify channel names, order, units and semantics first. In the synthetic data, a command targets the absolute position two frames ahead and holds the endpoint near the end. Channel four represents the gripper opening ratio. Action statistics use command issue time.

```python
def axis_distribution(parts, limits=None, margin=.02):
    x = np.concatenate(parts)       # One channel per episode
    step = np.concatenate([np.abs(np.diff(a)) for a in parts])
    answer = {"value": describe(x), "step": describe(step)}
    if limits is not None:
        lo, hi = limits
        valid = (lo <= x) & (x <= hi)
        near = np.minimum(x - lo, hi - x) <= margin * (hi - lo)
        answer.update(saturation=(valid & near).mean(), outside=(~valid).mean())
    return answer
```

Compute differences within each episode. The total number of steps equals valid frames minus valid episodes. A step retains its original units. Dividing by elapsed time gives velocity. Unwrap angles crossing ±π according to the device convention and leave linear readings unchanged.

The near-limit count includes legal samples within 2% of the full range at either endpoint. Count out-of-range observations separately. Both rates use all frames as the denominator. Missing device or command limits give `null`. The synthetic gripper spends 90.68% of frames near fully open or closed with no out-of-range readings. A valid grasp can produce this pattern. For SO-101, `shoulder_pan.pos` spans approximately −83.15 to 81.96 from P05 to P95, with P95 absolute command step near 4.19 in the original units.

**How many directions of variation do the commands contain?** Two commands that always move together can each have a wide histogram. Standardize nonconstant channels using population statistics and form the correlation matrix $R=Z^\top Z/N$. For positive eigenvalues $\lambda_i$, define $p_i=\lambda_i/\sum_j\lambda_j$. The effective rank is $\exp(-\sum_i p_i\ln p_i)$.

```python
def action_rank(U):
    std = U.std(0)
    active = std > 1e-10 * np.maximum(1, np.max(np.abs(U), axis=0))
    if not active.any():
        return 0.0
    Z = (U[:, active] - U[:, active].mean(0)) / std[active]
    eigen = np.linalg.eigvalsh(Z.T @ Z / len(Z))
    p = eigen[eigen > 1e-12]
    p /= p.sum()
    return float(np.exp(-p @ np.log(p)))
```

Two perfectly correlated, nonconstant channels have one direction of variation and rank 1. The six SO-101 commands have effective rank approximately 3.28. To determine where these movements take the arm, convert joint readings into tool coordinates.

## 5. Measure workspace coverage

### Define the tool point and coordinate frame

The first three joint channels rarely give tool position directly. If columns 6–8 already contain Cartesian tool coordinates in millimeters relative to a common base, this configuration converts them to meters. Column indices start at zero.

```json
{
  "workspace": {
    "source": "xyz",
    "columns": [6, 7, 8],
    "scale": 0.001,
    "frame": "base",
    "lower": [0.1, -0.225, 0.025],
    "upper": [0.325, 0.225, 0.225],
    "bins": [9, 18, 8]
  }
}
```

`frame` names the coordinate system. If the data uses camera coordinates, apply the calibrated transformation to the base first or define a fixed reference box in camera coordinates. Directly read XYZ channels also enter state features. Avoid including multiple representations of the same pose.

When only joint readings are available, **forward kinematics** computes tool position from link geometry. The [standard Denavit–Hartenberg (DH) convention](https://petercorke.github.io/robotics-toolbox-python/arm_dh.html) uses a calibrated offset, direction and scale for each revolute joint. Angles use radians and lengths use meters.

$$
\theta_i=s_i q_{a_i}+b_i,\qquad
A_i=R_z(\theta_i)T_z(d_i)T_x(a)R_x(\alpha_i),\qquad
p=(A_1\cdots A_m)[t_x,t_y,t_z,1]^\top.
$$

Here $a_i$ identifies the input channel (`axis`), while $a$ gives link length. $R$ and $T$ denote rotation and translation along the indicated axes. The link offset is $d_i$ and the twist is $\alpha_i$. `tool` gives a translation relative to the last link's frame. The following matrix applies to a serial chain of revolute joints with standard DH parameters.

```python
def one_link(theta, a, d, alpha):
    c, s = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [c, -s*ca,  s*sa, a*c],
        [s,  c*ca, -c*sa, a*s],
        [0,     sa,    ca,   d],
        [0,      0,     0,   1],
    ])

def tool_point(q, model):
    T = np.eye(4)
    for link in model["links"]:
        theta = link["scale"] * q[link["axis"]] + link["offset"]
        T = T @ one_link(theta, link["a"], link["d"], link["alpha"])
    return T[:3, :3] @ model.get("tool", [0, 0, 0]) + T[:3, 3]
```

`positions(q, config)` processes all frames together. The synthetic arm has a 0.13 m base, links of 0.20 m and 0.16 m, a rotating base and two pitch joints. Gripper opening plays no role in this calculation. The SO-101 tables lack a calibrated tool point and matching joint model. Its report explains why coverage is unavailable.

### Fix the reference volume before counting visits

Divide a fixed box into three-dimensional cells. For lower and upper bounds $l$ and $h$, with per-axis bin counts $b$, a point $p$ maps to $\lfloor (p-l)/(h-l)\odot b\rfloor$ using componentwise arithmetic. Cells include the lower bound and exclude the upper bound except at the outermost edge. Reject outside points before assigning that edge to the last cell.

```python
def voxel_coverage(points, lower, upper, bins, mask=None):
    P = np.asarray(points)
    lo, hi, b = map(np.asarray, (lower, upper, bins))
    keep = ((P >= lo) & (P <= hi)).all(1)
    idx = np.floor((P[keep] - lo) / (hi - lo) * b).astype(int)
    cells = set(map(tuple, np.minimum(idx, b - 1)))
    if mask is None:
        return len(cells) / int(np.prod(b))
    valid = set(map(tuple, mask))
    return len(cells & valid) / len(valid)
```

Let $V_e$ contain the cells visited by episode $e$ and $M$ the eligible cells. Coverage is $C=\lvert(\cup_e V_e)\cap M\rvert/\lvert M\rvert$. By default, $M$ includes the entire box. An independently calibrated reachable region can restrict this denominator. Provide a nonempty `mask` of unique in-range cell indices, for example `[[0,0,0],[0,0,1]]`.

The synthetic box contains $9\times18\times8=1296$ cells. The routes visit 219 of them, giving 16.90% occupancy of the reference box. Coverage of the reachable region requires a separate fixed reachability mask.

The report satisfies `inside + outside + outside_mask = summary.frames`. Previews retain up to 80 points per episode. Spatial counts use every original sample. Two-dimensional heat maps sum visits over the third axis. Remaining in one cell for 100 frames increases its heat but contributes only one occupied cell. The analysis counts sampled points without filling intervening cells.

### Compare grid resolutions on the same data

```python
for bins in ([9, 18, 8], [18, 36, 16], [36, 72, 32]):
    trial = {**cfg, "umap": False, "workspace": {**cfg["workspace"], "bins": bins}}
    ws = analyze_dataset("routes", trial)["workspace"]
    print(ws["occupied"], ws["eligible"], f"{ws['coverage']:.2%}")
```

| Cell width | Occupied / eligible | Coverage |
|---|---:|---:|
| 25 mm | 219 / 1,296 | 16.90% |
| 12.5 mm | 839 / 10,368 | 8.09% |
| 6.25 mm | 3,174 / 82,944 | 3.83% |

Doubling resolution on every axis increases the denominator eightfold. A thin path occupies a smaller fraction of the finer grid. Keep tool point, coordinate frame, calibration, bounds, resolution, mask, sample rate and demonstration budget consistent across comparisons. Repeated equal-size samples and coverage curves can separate the effect of additional demonstrations from that of new routes.

## 6. Preserve movement direction and command order

Traversing a route in reverse can visit the same cells. To distinguish these motions, retain states and commands in progress order and flatten each demonstration into a single vector. Every demonstration then contributes one observation regardless of duration.

### Align episodes by progress

For strictly increasing timestamps, compute $s_i=(t_i-t_0)/(t_{T-1}-t_0)$ and sample 32 equally spaced progress values including both endpoints. Interpolate continuous observations linearly. For commands, use zero-order hold, retaining the most recent command already in effect.

```python
def align(t, q, u, M=32):
    progress = (t - t[0]) / (t[-1] - t[0])
    grid = np.linspace(0., 1., M)
    Q = np.column_stack([np.interp(grid, progress, col) for col in q.T])
    eps = min(1e-7, .25 * np.diff(progress).min())
    U = u[np.searchsorted(progress, grid + eps, side="right") - 1]
    return Q, U
```

With progress `[0, .25, 1]` and commands `[1, 2, 4]`, five samples yield `[1, 2, 2, 2, 4]`. `eps` absorbs small float32 timing errors at command boundaries and cannot exceed a quarter of the minimum progress interval. Categorical values, switches and quaternions need appropriate interpolation rules. Brief pulses can disappear between 32 samples. Increase the grid size and retain the original frame-level analysis when timing matters.

Progress removes total duration while preserving relative phase lengths. Grasping at 20% or 50% progress still produces different features. To study shape independently of local speed, consider alignment at closure, lift and placement events followed by constrained dynamic time warping. The current implementation uses global linear time normalization.

### Standardize channels and balance state and action

Let `Q` and `U` have shapes `[E,M,Dq]` and `[E,M,Du]`. Compute channel means and standard deviations across all episodes and progress points. Centering each episode separately could remove differences in grasp location. Divide each block by $\sqrt{M D_{\mathrm{active}}}$ to account for different channel counts.

```python
def block(A):
    mu, sd = A.mean((0, 1)), A.std((0, 1))
    keep = sd > 1e-10 * np.maximum(1., np.abs(A).max((0, 1)))
    if not keep.any():
        return np.empty((len(A), 0))
    Z = (A[..., keep] - mu[keep]) / sd[keep]
    return Z.reshape(len(A), -1) / np.sqrt(A.shape[1] * keep.sum())

# Stack the aligned arrays for all episodes with np.stack to form Q and U.
# X = np.hstack([block(Q), block(U)])
```

Each block contributes its mean squared standardized difference to the squared Euclidean distance. SO-101 produces a `50 × 384` matrix and the synthetic data a `72 × 256` matrix. Features exclude file numbers, task labels, reference routes, duration and quality scores. Commands that closely track position can still emphasize the same motion twice. Standardization can also amplify low-variance noise. Verify the sensor semantics before interpretation.

## 7. Represent a demonstration as a point

### Retain major directions of variation

Principal component analysis (PCA) finds perpendicular directions ordered by explained variation. The first two provide coordinates for display. Later directions can still separate similar movements.

For centered data $X_c=X-\bar X$, the singular value decomposition $X_c=U\Sigma V^\top$ yields coordinates $X_cV$. Component $j$ explains a fraction $\sigma_j^2/\sum_i\sigma_i^2$ of total variance. Retain the smallest number of components reaching 95% cumulative variance for distance calculations. [Scikit-learn's PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) centers the features after the scaling in Section 6.

```python
from sklearn.decomposition import PCA

def reduce(X, target=.95):
    model = PCA(svd_solver="full")
    scores = model.fit_transform(X)
    ratio = model.explained_variance_ratio_
    d = min(len(ratio), 1 + np.searchsorted(ratio.cumsum(), target))
    return scores[:, :d], scores[:, :2], ratio
```

The implementation checks numerical rank and handles a single direction by padding the vertical display coordinate with zeros. With fewer than two episodes or no variation, descriptive statistics remain available and the report explains why projection and clustering are unavailable.

The first two SO-101 components explain 44.81% and 25.24%, totaling 70.05%. Reaching 95.07% requires 16 components. Two points close together in the plot can still differ along the remaining 14 directions.

### Inspect local neighborhoods

Uniform Manifold Approximation and Projection (UMAP) maps the retained components to a plane while trying to preserve nearby points. It finds neighbors in PCA space, weights connections by local distance scales, forms a weighted graph and optimizes low-dimensional coordinates to preserve those connections. `n_neighbors` controls the neighborhood scale and `min_dist` influences how tightly points can pack together. See the [geometric explanation](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html) and [parameter guide](https://umap-learn.readthedocs.io/en/latest/parameters.html).

```python
from umap import UMAP
from sklearn.manifold import trustworthiness

def project(X, Z):
    n = len(Z)
    embedding = UMAP(n_components=2, n_neighbors=min(10, n-1), min_dist=.15,
                     init="random", metric="euclidean", n_jobs=1,
                     random_state=42).fit_transform(Z)
    trust = trustworthiness(X, embedding, n_neighbors=min(5, (n-1)//2))
    return embedding, trust
```

Here `Z` contains retained PCA coordinates and `X` the original standardized vectors. [Trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html) penalizes apparent neighbors in the projection according to how distant they rank in the original space. Values near one indicate fewer false neighbors. The neighborhood size must be below half the sample count. The implementation precomputes Euclidean distances for cohorts of up to 1,500 episodes and skips UMAP when there are fewer than five episodes or fewer than three distinct PCA vectors.

SO-101 achieves trustworthiness 0.963. Many nearby points are also close in the original features. Since a [projection can distort density and separation](https://umap-learn.readthedocs.io/en/latest/clustering.html), clustering uses the retained PCA coordinates independently of UMAP. Disabling the projection preserves cluster assignments.

## 8. Do the clusters identify tasks or routes?

### Select the number of clusters

[K-means](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) alternates between assigning the nearest center and recomputing cluster means to minimize $\sum_i \lVert z_i-\mu_{c_i}\rVert_2^2$. More centers tend to reduce this objective, so choosing a partition requires a separate measure of separation.

For observation $i$, let $a_i$ be the mean distance to other members of its cluster and $b_i$ the smallest mean distance to another cluster. The [silhouette coefficient](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html) is $s_i=(b_i-a_i)/\max(a_i,b_i)$. Values near one indicate compact, separated groups. Values near zero suggest overlap. Negative values suggest greater affinity to another group.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def choose_partition(Z, max_k=8, minimum=.2):
    cap = min(max_k, len(Z)//2, len(np.unique(Z.round(12), axis=0)))
    best = None
    for k in range(2, cap+1):
        model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Z)
        y = model.labels_
        if np.bincount(y, minlength=k).min() < 2:
            continue
        score = silhouette_score(Z, y)
        if best is None or score > best[0]:
            best = score, model
    if best is None or best[0] < minimum:
        return np.zeros(len(Z), dtype=int), Z.mean(0, keepdims=True), None
    score, model = best
    return model.labels_, model.cluster_centers_, score

def representative(Z, labels, centers, episode_ids, j):
    rows = np.flatnonzero(labels == j)
    distance = np.linalg.norm(Z[rows] - centers[j], axis=1)
    return episode_ids[rows[distance.argmin()]]
```

By default, candidates include up to eight clusters with at least two observations each. If none qualify or the best mean silhouette is below `min_silhouette` (default 0.2), the report shows one group and leaves the silhouette empty. This exploratory rule suppresses singletons, so inspect rare or unusual motions with the [quality report](QUALITY.md). K-means favors compact groups and is sensitive to outliers and elongated shapes.

Above 1,500 episodes, the analyzer estimates the silhouette from a subset. It includes at least two observations per cluster and fills the remaining places in a fixed random order. Different candidate counts can use different subsets. Fitting still uses the full cohort. `diversity.candidates` records eligible counts and scores. Final cluster identifiers follow the smallest episode identifier in each group.

A real demonstration nearest the center can be replayed. The mean itself may violate joint limits. `episodes[].distance` measures distance to the center in retained PCA space. For cluster shares $p_c$, the effective cluster count $\exp(-\sum p_c\ln p_c)$ measures balance under the chosen partition. It is 2.90 for SO-101 and 4.00 for the synthetic data.

### Connect the SO-101 clusters to measured positions

Select `shoulder_pan.pos` in **Joints**. At each progress level, interpolate the reading for each episode and take the cluster median in original units. The last column identifies the episode nearest the center.

| Cluster | Count | Start | 25% | 50% | 75% | End | Median duration | Representative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 7.1 | 46.9 | 45.0 | 60.1 | 6.5 | 7.40 s | 20 |
| 1 | 21 | 1.0 | −17.3 | 19.6 | 28.5 | 1.0 | 7.17 s | 14 |
| 2 | 18 | 2.2 | −56.4 | −54.3 | 77.2 | 2.5 | 8.72 s | 41 |

The groups have similar starts and ends but differ at one-quarter progress, with readings of 46.9, −17.3 and −56.4. Replay the first halves of episodes 20, 14 and 41 to inspect object position, movement direction and repeated grasp attempts. Ten members of cluster 0 come from consecutive episodes 20–29, a reason to inspect recording batches.

The two- and three-cluster mean silhouettes are close at 0.326 and 0.339. The synthetic dataset provides independent route labels to test what the algorithm captures.

```python
import json
from pathlib import Path
r = json.loads(Path("so101.distribution.json").read_text())
for c in r["diversity"]["clusters"]:
    print(c["id"], c["representative"], round(c["seconds_p50"], 2),
          [round(row[0], 1) for row in c["state_p50"]])
```

### Distinguish three kinds of validation

The [adjusted Rand index (ARI)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) compares whether pairs belong to the same group under two partitions, correcting for chance. Renumbering clusters leaves it unchanged. Perfect agreement gives 1, chance-level agreement is near zero and values can be negative.

1. **Initialization stability.** Hold features and the chosen cluster count fixed. Repeat K-means with three additional seeds and average agreement with the original partition. Both reports give `stability_ari` of 1. This check holds the data fixed.
2. **Parameter sensitivity.** [The sensitivity script](examples/sensitivity.py) crosses 16, 32 and 64 progress samples with 90%, 95% and 99% variance thresholds, selecting the cluster count each time. Each of nine runs per dataset agrees with the default partition at ARI 1. SO-101 silhouettes range from approximately 0.317 to 0.366 and synthetic silhouettes from 0.850 to 0.894.
3. **Agreement with independent labels.** The synthetic generator combines near and far locations with two travel directions. Each task has equal numbers of all four routes. The analyzer never reads `routes/robodatakit/known_modes.json`. [The validation script](examples/validate_modes.py) joins reference labels by episode only after analysis. Route ARI is 1.000 and primary-task ARI is approximately −0.026. This recovers the intended routes with near-chance agreement to task labels. SO-101 lacks reference route labels, so the first two checks measure stability there.

The synthetic cross-tabulation shows why the routes and task counts tell different stories.

| Primary task | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---:|---:|---:|---:|
| Place the block in the bin | 10 | 10 | 10 | 10 |
| Move the tea bag to the tray | 6 | 6 | 6 | 6 |
| Place the eraser in the pencil case | 2 | 2 | 2 | 2 |

### Compare the two reports

| Measurement | SO-101 demonstrations | Synthetic three-axis arm |
|---|---:|---:|
| Episodes / frames / rate | 50 / 11,939 / 30 Hz | 72 / 9,853 / 20 Hz |
| Declared tasks / effective tasks by frame | 1 / 1.00 | 3 / 2.62 |
| Duration P05 / P50 / P95 (s) | 6.67 / 7.65 / 9.92 | 5.40 / 6.90 / 7.92 |
| State / action dimensions | 6 / 6 | 4 / 4 |
| Effective rank of action correlation | 3.28 | 3.47 |
| Tool coverage | Calibration unavailable | 219 / 1,296 ≈ 16.90% |
| Features per episode | 384 | 256 |
| Variance in first two components | 70.05% | 98.17% |
| Components for 95% variance | 16 | 2 |
| UMAP trustworthiness at five neighbors | 0.963 | 0.955 |
| Cluster sizes | 11 / 21 / 18 | 18 / 18 / 18 / 18 |
| Mean silhouette | 0.339 | 0.894 |

Two directions capture most synthetic variation. SO-101 requires 16 for comparable explained variance. The robots and tasks differ. For a comparison between dataset versions, first establish a common representation.

## 9. Compare recording batches consistently

| Setting | Default | Purpose |
|---|---:|---|
| `bins` | 24 | One-dimensional histogram bins over the observed range |
| `joint_units`, `action_units` | Original units | Display labels without conversion |
| `joint_limits`, `action_limits` | None | Lower and upper bounds per channel, `null` when unknown |
| `saturation_margin` | 0.02 | Fraction of full range at each end |
| `workspace` | Empty | XYZ or DH model, fixed reference grid and optional reachability mask |
| `length_steps` | 32 | Resampling points per episode |
| `pca_variance` | 0.95 | Cumulative explained variance threshold |
| `umap`, `neighbors`, `min_dist` | true, 10, 0.15 | Projection switch, neighborhood size and minimum distance |
| `k_max`, `min_silhouette` | 8, 0.2 | Maximum cluster count and threshold for a single group |
| `seed`, `tolerance` | 42, 0.2 | Random seed and relative interval tolerance |

- **Dataset revisions.** Each run refits scaling, PCA, UMAP and cluster centers. Cluster 0 can have different meanings across reports. Establish shared coordinates, retain source identifiers as external labels and fix histogram edges. For training and validation, fit transformations and clusters on training data alone, then map validation samples. Save fitted models in the analysis script for reuse.
- **Robots and tasks.** Separate systems with different state units, command definitions or channel orders. For dissimilar tasks, use repeated `--episode` options to examine within-task movement independently.
- **Resources.** The analyzer reads tables by shard, retains valid trajectories and performs full singular value decomposition and batch K-means. At much larger scales, consider streaming histograms, quantile summaries, incremental PCA, mini-batch clustering and stratified projection samples.
- **Visual verification.** Replay representative episodes to compare camera viewpoints, object appearance, backgrounds, lighting and grasp outcomes against the numeric patterns.

### Implementation guide

| File | Responsibility |
|---|---|
| [`distribution.py`](robodatakit/distribution.py) | Configuration, validation and episode assembly |
| [`quality_data.py`](robodatakit/quality_data.py) | Shared shard, index and frame checks |
| [`distribution_stats.py`](robodatakit/distribution_stats.py) | Task counts, percentiles, histograms, limits and action correlation |
| [`workspace.py`](robodatakit/workspace.py) | Position sources, DH kinematics, unique voxels and masks |
| [`diversity.py`](robodatakit/diversity.py) | Alignment, standardization, PCA, UMAP, K-means and diagnostics |
| [`reports.py`](robodatakit/reports.py) and [`distribution.html`](robodatakit/distribution.html) | Safe JSON embedding and offline plots |
| [`make_distribution_demo.py`](examples/make_distribution_demo.py) | Reproducible inverse kinematics and grasp routes |
| [`validate_modes.py`](examples/validate_modes.py) and [`sensitivity.py`](examples/sensitivity.py) | External validation and sensitivity experiments |

## 10. Verify results

```bash
python -m pip install -c reference/analysis-py312.txt ".[analysis,clean]"
python -m unittest discover -s tests
```

Optional browser tests use Playwright. Supply a local Chrome executable with `--chrome` to skip the Chromium download.

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_distribution.py routes.html so101.distribution.html
```

The tests cover task shares, difference boundaries, degenerate inputs, command sampling, near-limit denominators, tool positions, voxel counts, rare cluster sampling, label isolation and report writing. Across platforms, compare neighborhoods, groups, counts and explained variance. Numerical libraries and stochastic optimization can reverse projection axes or shift displayed coordinates slightly.

## 11. Allocate the next 16 demonstrations

To increase representation of the least frequent task, collect 16 eraser demonstrations with four per route. Task counts change from 40, 24 and 8 to 40, 24 and 24. Each route still has exactly 22 demonstrations. To expand spatial coverage, target unvisited reachable cells relevant to the task by varying pickup and placement positions and transport height.

A collection budget determines which demonstrations to add. A training budget raises the complementary question of which demonstrations to retain. [The next chapter](CURATION.md) adds copies, near duplicates and faults to these 72 demonstrations and compares six selection methods under the same 16-episode budget.

---

[Return to the RoboDataKit guide](GUIDE.md)
