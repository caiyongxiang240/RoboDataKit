# RoboDataKit v0.8 · Selecting 16 training episodes from 84 demonstrations

A training budget permits 16 synthetic pick-and-place demonstrations. Choosing the highest-scoring episodes gives a mean quality score of 100, but the tool visits only 151 workspace cells. Favoring each trajectory that adds the most new cells increases coverage to 202 and leaves one of three tasks unrepresented. **Which 16 demonstrations should the model see if task, route and location all matter?**

A fair comparison begins with a separate validation set to measure performance on unseen demonstrations. A copy of the same demonstration on both sides can reward memorization, a form of **data leakage**. All six methods therefore draw from one training pool and share one isolated validation set.

## Experimental design

Start with [72 demonstrations from a synthetic three-axis arm](DISTRIBUTION.md) and add 12 test cases. Source episodes (EP) start at zero. EP 72–74 are exact numerical copies. EP 75–80 shift the first state and target command axes by 0.006 radians, producing **near duplicates** with nearly identical motion. EP 81–83 contain abrupt command changes at several times.

The generator records these interventions and reference routes in `robodatakit/injections.json` and `known_modes.json`. Regression tests remove both files and rerun selection to check that the algorithm relies only on observed data and configuration. The hybrid method below considers task, route, additional positions and quality.

| Stage | Count | Check |
|---|---:|---|
| Source | 84 | Each demonstration keeps a source identifier |
| Eligible | 81 | Three episodes with abrupt commands fail the thresholds |
| Training pool and validation | 65 + 16 | Distinct source demonstrations, known recording groups and duplicate groups |
| Deduplicated training candidates | 56 | Remove three copies and six near duplicates |
| Budgeted selection | 16 | Each candidate appears at most once, leaving 40 unselected |
| Separate exports | 2,187 + 2,138 frames | Each split has its own readable LeRobot v3 dataset and lineage table |

The two counts of 16 have different origins. The validation target rounds 20% of the 81 eligible episodes. The training budget selects 16 of the 56 candidates. Changing that budget leaves the validation set fixed. We first derive the candidate pool, then compare six selection methods and finally train a common model on each subset.

### Reproduce the comparison

Run the following from the repository root with Python 3.12. After installation, generation, selection, export and evaluation run offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/curation-py312.txt ".[curate]"
python examples/make_curation_demo.py lab08
robodatakit curate lab08 \
  --profile examples/quality_routes.json \
  --analysis examples/distribution_demo.json \
  --config examples/curate_demo.json \
  --output subsets --html check08.html
python examples/offline_baseline.py subsets
python examples/compare_curation.py lab08 > comparison.json
```

Open `check08.html` and move the budget slider to inspect how many positions each additional episode covers. Compare methods at a fixed budget. The browser reads precomputed selection orders and leaves the original data intact.

For 12 episodes chosen by farthest point sampling, add `--method fps --budget 12` and use `--output subsets-fps --html check08-fps.html`. To inspect a plan without exporting data, omit `--output` and add `--json plan.json`. Choose new paths for each run.

### Lock the validation set in Python

The command line and Python interface share the selection logic. Inspect the split identifiers before changing the method and budget. This example reuses `lab08`. Choose fresh names for `plan.json` and `subsets-fps` if they already exist.

```python
from pathlib import Path
import json
from robodatakit import curate_dataset, write_curation

def load(name):
    return json.loads(Path(f"examples/{name}.json").read_text(encoding="utf-8"))

profile = load("quality_routes")
analysis = load("distribution_demo")
cfg = load("curate_demo")
r = curate_dataset("lab08", profile, cfg, analysis=analysis)
assert r["partition"]["audit"]["passed"] and r["leakage"]["passed"]
assert set(r["features"]["fit_ids"]).isdisjoint(r["validation_ids"])
print(r["train_ids"], r["validation_ids"])
write_curation(r, "lab08", html_path="plan.html", json_path="plan.json")

# Keep the validation IDs fixed, change the method and budget, and choose a new destination.
other = curate_dataset("lab08", profile, {**cfg, "method": "fps", "budget": 12},
                       analysis=analysis, validation_ids=r["validation_ids"],
                       output="subsets-fps")
```

## 1. Which episodes qualify?

### Recompute local evidence

The selector recalculates [seven dimensions of quality](QUALITY.md) from the source. This keeps each judgment attached to the current episode even when cleaning changes identifiers. For episode $i$ and dimension $j$, let $s_{ij}$ denote the score, $c_{ij}$ evidence coverage and $w_j$ the nominal weight. Effective weights determine the overall score $Q_i$ and coverage $C_i$.

$$
Q_i=\frac{\sum_j w_jc_{ij}s_{ij}}{\sum_j w_jc_{ij}},\qquad
C_i=\frac{\sum_j w_jc_{ij}}{\sum_j w_j}.
$$

Scores range from 0 to 100 and coverage from 0 to 1. Missing dimensions contribute no weight. Without usable evidence, the score is undefined. For two episodes scoring 95, compare coverage before treating their scores as equally informative.

Redundancy requires special care. Stationary duration depends only on the episode itself. Duplicate counts depend on other episodes. Including those counts could let a validation copy change a training score. The selector retains stationary evidence and handles duplication separately during grouping. The report keeps `original_score` and uses the recalculated `score` for selection.

```python
from robodatakit.quality_score import dimension, pooled_scores

def local_quality(row, weights):
    dims = row["dimensions"].copy()
    idle = [m for m in dims["redundancy"]["metrics"] if m["key"] == "idle"]
    dims["redundancy"] = dimension(*idle)
    result = pooled_scores(dims, weights)
    return result["score"], result["coverage"]
```

### Apply eligibility thresholds

- Require structural integrity, monotonic time, regular intervals and a local clock that can be reconstructed at the source frame rate. Declared cameras must decode and match every frame.
- Require at least `min_score` and `min_coverage`. The numerical synthetic example gives zero weight to video, synchronization and human review.
- Validate any [review snapshot](REVIEW.md) against the source. Confirmed or unresolved events exclude an episode. `require_review=true` also requires a snapshot. Without a snapshot the episode remains unreviewed.
- Exclude automatic status `blocked`. Status `review` remains advisory. To impose strict per-dimension limits, set `"dimension_minima": {"action": 60, "motion": 65}`. A listed dimension with missing evidence or a low score excludes the episode.

[The example configuration](examples/curate_demo.json) requires a score of 80 and coverage of 0.90. EP 81–83 fail because of command jumps. EP 3 and 26 retain automatic speed warnings but meet the overall thresholds and have no human decisions. The hybrid method selects them. Use stricter dimension thresholds when the intended application requires them.

## 2. Which episodes must stay together?

### Use separate features for grouping and selection

Before splitting, the selector needs to find related demonstrations. After splitting, it needs to identify representative training samples. The information available for distance calculations differs at each stage.

1. **Grouping features** use predetermined channel scales. Each vector depends on one demonstration, the resampling settings and those scales.
2. **Selection features** use channel means and standard deviations fitted to deduplicated training candidates only. Principal component analysis (PCA) reduces the dimensionality and clustering groups similar movements. `features.fit_ids` records every episode used for fitting. See [scikit-learn's guidance on leakage](https://scikit-learn.org/stable/common_pitfalls.html).

Map each trajectory to progress in $[0,1]$ and sample $M=32$ points. Interpolate continuous states linearly and retain the latest active command. Divide states and actions by fixed positive scales, then flatten them. Let $D$ be the combined number of channels.

$$
x_i=\frac{\operatorname{vec}(q_i/s_q,\ u_i/s_u)}{\sqrt{MD}},
\qquad d(i,j)=\lVert x_i-x_j\rVert_2.
$$

The distance is the root mean squared difference over normalized channels and progress points. The synthetic state and command scales are both `[2.4, 2.1, 2.5, 1]`, corresponding to the widths of three angle ranges and the gripper opening ratio.

```python
import numpy as np
from robodatakit.diversity import resample

def descriptor(ep, sq, su, steps=32):
    q, u = resample(ep, steps)
    x = np.concatenate([(q / sq).ravel(), (u / su).ravel()])
    return x / np.sqrt(x.size)
```

EP 75 shifts the first state and command axes of EP 3 by 0.006 radians. Two of eight channels change, giving distance $(0.006/2.4)\sqrt{2/8}=0.00125$, below the example threshold of 0.003. That threshold depends on units, command representation, channels and task. Brief differences may fall between the 32 samples. Increase the sampling density or inspect individual frames when those moments matter.

### Connect related episodes

The selector creates an undirected edge between two eligible episodes whenever any of the following relationships holds.

| Relationship | Evidence |
|---|---|
| Common source after trimming | `origin_episode` in `robodatakit/lineage.parquet`, falling back to `source_episode` |
| Common recording group | Optional `groups` mapping for session, operator, date or object instance |
| Exact numerical copy | Matching shapes and fingerprints of complete state and action arrays, independent of task identifiers and revised clocks |
| Near duplicate | Fixed-scale Euclidean distance at or below the threshold |

Suppose A and B share a recording session and B nearly duplicates C. All three must stay on the same side even if A and C are far apart. A union–find structure maintains these transitive relationships. `find` returns the representative for a group. Each edge joins two groups, leaving every identifier associated with its final representative.

```python
def components(ids, pairs):
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}
```

A recording group file might contain `{"0":"session-a","1":"session-a","2":"session-b"}`. Cover every eligible episode. The Python interface accepts integer keys and the command line reads `--groups groups.json`. Encode the relationships requiring isolation, such as shared operators or object instances, before assigning splits.

## 3. Reserve validation before deduplicating training data

### Split by group

Given $N$ eligible episodes and validation fraction $p$, the target count is $\lfloor Np+0.5\rfloor$, with at least one episode retained on each side. Shuffle indivisible groups and accumulate episodes. Compare the assignments just before and after crossing the target. Repeat 256 times with a fixed seed. Rank candidates by the following priorities in order.

1. Minimize the number of primary tasks absent from training.
2. Minimize the difference from the target validation size.
3. Represent as many primary tasks as possible in validation.
4. Minimize duplicate and near-duplicate pairs within validation.
5. Minimize deviations from the eligible cohort's task composition.

Whole groups can make the target approximate. Measuring size in episodes distinguishes a ten-episode group from a singleton. For comparison, [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) specifies split sizes in groups.

Selecting large groups solely to meet the target can leave eight duplicate pairs among these 16 validation demonstrations. The five priorities above yield task counts of 9, 5 and 2, with zero duplicate pairs. Inspect `partition.internal_validation_pairs` to check this directly.

An existing `validation` or `val` range remains fixed. Original `test` episodes stay outside scoring and selection. Repeat `--validation-id` to lock a custom set. A group conflict, ineligible member or inconsistency with an official split causes an error. Automatically generated validation sets reflect the screened distribution. Reserve a separate untouched test set for final evaluation.

### Remove near duplicates in the training pool

The primary task occupies the most frames in an episode. Within episodes that share a primary task and the same set of task identifiers, rank by descending quality, descending evidence coverage and ascending source identifier. Keep each remaining episode in turn and suppress its direct duplicate neighbors. Identical sequences with different task labels remain on one side but retain their labeling differences for inspection.

```python
def greedy_dedup(rows, neighbors):
    ordered = sorted(rows, key=lambda i: (-rows[i]["score"], -rows[i]["coverage"], i))
    keep, removed = [], {}
    for i in ordered:
        if i in removed:
            continue
        keep.append(i)
        for j in neighbors[i]:
            removed.setdefault(j, i)
    return keep, removed
```

Here `neighbors` contains only direct, symmetric duplicate edges within matching tasks. Every removed identifier points to a retained candidate. If A resembles B and B resembles C but A differs from C, keeping the highest-quality A can remove B while leaving C eligible. Splitting uses transitive closure to protect the boundary. Deduplication uses direct neighbors to preserve meaningful differences.

The synthetic training pool loses EP 72–80. `duplicate_of` identifies the retained representative, which still competes for a place in the final subset.

## 4. Compare six methods at a fixed budget

### Establish a common feature space

`trajectory_matrix` standardizes each channel across training candidates and progress points, removes constant channels and divides the state and action blocks by the square root of their respective element counts. Concatenate the blocks and fit PCA. Keep the fewest components explaining at least 95% of variance. Denote the retained coordinates of candidate $i$ by $z_i$.

K-means groups similar trajectories. The silhouette coefficient balances within-group similarity and between-group separation to choose the number of clusters. A single cluster represents indistinguishable motions. [The distribution chapter](DISTRIBUTION.md) gives the calculations.

Two components retain 98.14% of the variance for the 56 synthetic candidates. The 35 SO-101 candidates in Section 7 require 15 components for 95.24%. The report plots two coordinates, but selection uses every retained coordinate. Budget $B$ counts whole episodes and cannot exceed the deduplicated candidate count.

Consider five points and three places. Both methods below prefer the point farthest from the selection so far, but start from different points. The section on greedy K-center selection below explains their outputs.

```python
import numpy as np
from robodatakit.curate_select import select_subset

# This example runs without data files.
params = dict(
    ids=[2, 5, 7, 13, 19],
    Z=np.array([[0.], [1.], [3.], [4.], [10.]]),
    scores=[75., 100., 80., 90., 70.],
    labels=[0, 0, 0, 1, 1],
    tasks=[0, 0, 1, 0, 0],
    budget=3,
)
print(select_subset(**params, method="kcenter")["ids"])  # [5, 19, 13]
print(select_subset(**params, method="fps")["ids"])      # [19, 2, 13]
```

### Rank by quality or balance the clusters

`quality` selects the highest-scoring $B$ episodes. `balanced` considers the least represented clusters that still have candidates and selects the highest-quality available episode among them. Smaller source identifiers break ties. Once a cluster is exhausted, the remaining places go to the others.

```python
from collections import Counter

def balanced(ids, labels, scores, budget):
    left, chosen, count = set(range(len(ids))), [], Counter()
    for _ in range(budget):
        i = min(left, key=lambda j: (count[labels[j]], -scores[j], ids[j]))
        count[labels[i]] += 1
        chosen.append(ids[i])
        left.remove(i)
    return chosen
```

With 16 places, four clusters and at least four candidates per cluster, the result is 4/4/4/4. A cluster with only one member releases its remaining three places. Several tasks can share a route, so examine task counts separately.

### Greedy K-center selection and farthest point sampling

Treat each selected trajectory as a center. The distance from the worst-represented candidate to its nearest center defines the **coverage radius**. Greedy K-center selection and farthest point sampling (FPS) both seek to cover dispersed motion patterns with a limited number of centers.

For candidate set $P$, the discrete K-center objective minimizes this radius under a budget of $B$ centers.

$$
R(S)=\max_{i\in P}\min_{j\in S}\|z_i-z_j\|_2,\quad
\min_{S\subseteq P,\ \lvert S\rvert=B}R(S).
$$

Maintain each point's nearest distance $D_i=\min_{j\in S}d(z_i,z_j)$. Choose $j^*=\arg\max_{i\notin S}D_i$, compute distances to that new center and update each entry with the smaller distance. This avoids storing the full distance matrix.

```python
def farthest_first(Z, scores, ids, budget, mode="kcenter"):
    left = set(range(len(Z)))
    nearest = np.full(len(Z), np.inf)
    order, radii = [], []
    centrality = np.linalg.norm(Z - Z.mean(0), axis=1)
    for t in range(budget):
        if t == 0:
            priority = scores if mode == "kcenter" else centrality
        else:
            priority = nearest
        j = max(left, key=lambda i: (priority[i], scores[i], -ids[i]))
        left.remove(j)
        order.append(ids[j])
        nearest = np.minimum(nearest, np.linalg.norm(Z - Z[j], axis=1))
        radii.append(float(nearest.max()))
    return order, radii
```

Both implementations share this update. In RoboDataKit, `kcenter` starts with the highest-quality episode. `fps` starts farthest from the candidate mean. Identical starting points, distances and tie rules produce identical orders. See [Gonzalez's farthest-first algorithm](https://www.sciencedirect.com/science/article/pii/0304397585902245), the [core-set selection study](https://arxiv.org/abs/1708.00489) and [PyTorch3D's FPS implementation](https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/sample_farthest_points.html).

In the one-dimensional example, K-center starts at coordinate 1, then selects 10 at distance 9. Coordinate 4 is now farthest at distance 3. The successive radii are 9, 3 and 1. FPS starts at 10, then selects 0 and 4, also ending at radius 1.

For discrete metric K-center under a cardinality constraint, farthest-first selection guarantees a radius at most twice the optimum. The $B$ centers and the next farthest point give $B+1$ points with all pairwise distances at least $R$. One of the optimal $B$ balls must contain two of those points. The triangle inequality implies $R\le 2R^*$. This bound applies to the chosen metric space. Additional task, quality or workspace constraints change the optimization problem.

Each update costs $O(Nd)$ for $N$ candidates and $d$ coordinates, giving $O(BNd)$ total time. The nearest-distance vector requires $O(N)$ storage in addition to features and temporary differences. Faulty outliers can also be far from all other demonstrations, which makes prior quality screening important.

### Maximize additional workspace coverage

When the objective concerns visited positions, map every sampled tool position in episode $i$ into a set of voxels $V_i$. Positions can come directly from measured three-dimensional coordinates or from calibrated joints and standard Denavit–Hartenberg geometry. Use the [same reference frame, grid and mask](DISTRIBUTION.md) throughout. The selected trajectories cover $U(S)=\bigcup_{j\in S}V_j$.

$$
\Delta_i=\lvert V_i\setminus U(S)\rvert,\qquad
C(S)=\frac{\lvert U(S)\rvert}{\lvert M\rvert}.
$$

Here $M$ is the predefined set of eligible cells. Suppose three trajectories visit `{1,2,3,4}`, `{1,2,3,5}` and `{6,7}`. After selecting the first, the second adds one cell and the third adds two. The third therefore comes next.

```python
def space_greedy(cells, scores, ids, budget):
    left, covered = set(range(len(ids))), set()
    history = []
    for _ in range(budget):
        def key(j):
            return len(cells[j] - covered), scores[j], -ids[j]
        j = max(left, key=key)
        history.append((ids[j], key(j)[0]))
        covered.update(cells[j])
        left.remove(j)
    return history
```

Repeated visits to a cell count once. If all gains reach zero, quality determines the remaining selections. This coverage objective is monotone and submodular. Adding a trajectory can only maintain or increase coverage, and its marginal gain cannot grow as the selected set expands. With equal costs and a cardinality constraint, greedy selection guarantees at least $1-1/e$ of optimal coverage. See [Cornell's notes on submodular optimization](https://www.cs.cornell.edu/courses/cs6820/2019fa/handouts/submod.pdf). A frame or duration budget requires a different cost model and guarantee.

### Combine task, cluster, quality and spatial evidence

The default `hybrid` method applies three rules at each step.

1. Give priority to primary tasks still missing from the selection.
2. Among allowed candidates, retain those from the least represented clusters.
3. Select the highest priority below. Break ties by higher quality, then lower source identifier.

$$
P_i=\frac{w_q Q_i/100+w_d D_i/\max D+w_v\Delta_i/\max\Delta}
{w_q+w_d+w_v}.
$$

Each maximum is taken over the current allowed candidates. Distance contributes zero before the first selection. A term with a zero maximum contributes zero. The default weights are 0.20, 0.45 and 0.35, configurable through `weights`. Without workspace data, the hybrid method removes that term and renormalizes. Requesting `workspace` alone requires spatial data. Priorities rank candidates within one round and change as the selection grows.

EP 70 adds 27 cells, EP 19 adds 22 and EP 13 adds 16. The final 16 episodes cover 183 cells. Each step in `methods[].curve` records `priority`, `distance_before`, `gain`, `occupied` and `radius`.

## 5. Which method best meets the objective?

The 56 synthetic candidates contain 7,715 frames. Their four clusters have 16, 15, 13 and 12 members and collectively visit 213 voxels. All methods share the candidates, validation set, episode budget, feature space and reference grid.

| Method | Training frames | Mean quality ↑ | Radius ↓ | Occupied voxels ↑ | Selections by cluster |
|---|---:|---:|---:|---:|---|
| Quality | 2,381 | 100.00 | 0.2011 | 151 | 5 / 5 / 1 / 5 |
| Balanced | 2,408 | 99.90 | 0.2011 | 152 | 4 / 4 / 4 / 4 |
| K-center | 2,161 | 98.61 | 0.1033 | 171 | 3 / 5 / 3 / 5 |
| FPS | 2,189 | 99.08 | 0.1035 | 160 | 4 / 5 / 3 / 4 |
| Workspace gain | 2,145 | 97.55 | 0.1877 | 202 | 3 / 3 / 6 / 4 |
| Hybrid | 2,187 | 98.17 | 0.1400 | 183 | 4 / 4 / 4 / 4 |

The highest-quality subset contains only one episode from the third cluster. Maximizing spatial gain covers 202 cells but represents two of the three tasks. The hybrid subset includes all three tasks and four demonstrations per route. It retains $183/213=85.92\%$ of positions observed in the candidate pool and occupies $183/1296=14.12\%$ of the reference box. The first fraction measures retention. The second describes the portion of predefined space visited.

## 6. Verify the training and validation boundary

The first audit compares the full training pool with validation. The second compares the final subset with validation. Both recompute cross-split numerical distances independently of the original neighbor graph.

```python
def cross_check(train, val, vectors, groups, threshold):
    assert set(train).isdisjoint(val)
    assert {groups[i] for i in train}.isdisjoint({groups[i] for i in val})
    Xv = np.stack([vectors[i] for i in val])
    minimum, count = np.inf, 0
    for i in train:
        d = np.linalg.norm(Xv - vectors[i], axis=1)
        minimum = min(minimum, float(d.min()))
        count += int(np.count_nonzero(d <= threshold))
    return {"minimum": minimum, "near_count": count}
```

This excerpt checks identifiers, groups and distances. `audit_split` also verifies source demonstrations, recording sessions, existing assignments, exact copies and near duplicates. Any failure prevents export. Video export additionally checks actual source paths and presentation timestamps (PTS) for shared frames.

| Dataset | Pool vs. validation | Final subset vs. validation | Nearest distance | Near-duplicate threshold |
|---|---:|---:|---:|---:|
| Synthetic | 65 × 16 = 1,040 | 16 × 16 = 256 | 0.00927 | 0.003 |
| SO-101 | 38 × 10 = 380 | 10 × 10 = 100 | 0.05809 | 0.050 |

Both final splits have zero cross-split copies and near duplicates. `partition.audit` describes the full pool, `leakage` the final subset and `closest_pair` the nearest cross-split examples to inspect first.

Additional checks depend on the collection process. Isolate repeated objects by instance identifier. Compare visual similarity after transcoding. When lineage is unavailable and segments overlap only locally, compare short action windows.

An exact all-pairs scan costs $O(N^2MD)$ and a dense edge list can require quadratic storage. Larger datasets can use candidate retrieval followed by exact verification, with sampled audits to estimate missed pairs.

## 7. Export two independent LeRobot datasets

The `train` and `validation` directories each form a complete [LeRobot v3.0 dataset](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), with local consecutive episode identifiers and separate statistics.

```text
subsets/
├── curation.json
├── train/
│   ├── meta/info.json
│   ├── meta/stats.json
│   ├── meta/tasks.parquet
│   ├── meta/episodes/chunk-000/file-000.parquet
│   ├── data/chunk-000/file-000.parquet
│   ├── videos/<camera>/chunk-000/file-000.mp4
│   └── robodatakit/lineage.parquet
└── validation/
    └── Same directory structure
```

Numerical datasets omit `videos`. Selection order appears in `methods[].ids` and `episodes[].rank`. Files use ascending source identifiers. The positions of source identifiers in `train_ids` and `validation_ids` give the new local episode numbers.

### Rebuild indices and metadata

```python
from robodatakit.clean_tables import make_piece, read_episode

def build_pieces(root, info, manifest, ids, task_names):
    pieces, vocab, offset = [], {}, 0
    for new_ep, old_ep in enumerate(sorted(ids)):
        meta = manifest[old_ep]
        table = read_episode(root, info, meta, task_names, infer_names=True)
        item = make_piece(table, meta, 0, meta["length"], new_ep, offset,
                          int(info["fps"]), task_names, vocab, info["features"])
        pieces.append(item)
        offset += meta["length"]
    return pieces, vocab, offset
```

For an episode of length `n`, set global indices to `offset + arange(n)`, local frame numbers to `arange(n)` and local timestamps to `arange(n) / fps`. The manifest records `[offset, offset + n)`. Advance the offset after each episode. Excessive disagreement between the source clock and the uniform grid stops export to preserve timing semantics.

States and actions retain their original values. Each side rebuilds a local task vocabulary from text, so identical numeric identifiers can refer to different tasks. Map tasks by text across splits. Use training statistics for both fitting and evaluation. The independent validation statistics support format checks, auditing and distribution analysis.

### Rebuild every camera in the same order

Resolve the source video interval for each camera and match decoded PTS values to the numeric clock. Each retained sample needs a match within tolerance, strictly increasing times and a unique source frame. Cameras encode in the same sample order using H.264. Rebuild `from_timestamp` and `to_timestamp` and verify by decoding again. Re-encoding can change pixel values, so use lineage to trace frame correspondence.

Each output row retains `source_episode`, `source_frame` and `source_index`. Existing lineage also preserves the earliest available `origin_episode` and original frame details. A subsequent selection can still keep segments from one original demonstration together.

Export writes to a temporary sibling directory. It renames the entire directory only after verifying tables and videos for both splits. The exporter rejects existing paths, destinations inside the source and empty splits. It supports standard state and action vectors, integer frame rates and optional silent color videos. Each side has one data shard and one video shard per camera. Rewards, termination flags and custom features need explicit preservation and reconstruction rules.

### Reproduce the SO-101 results

Use the [pinned SO-101 revision](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) with both camera files. Reuse an existing full download if available.

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit curate so101-full \
  --profile examples/quality_curation_so101.json \
  --analysis examples/distribution_so101.json \
  --config examples/curate_so101.json \
  --output curated-so101 --html so101.curation.html
robodatakit check curated-so101/train
robodatakit check curated-so101/validation
```

Set common limits before splitting to keep validation out of calibration. The demonstration limits for speed, acceleration, jerk and command step are 180, 1,800, 54,000 and 6 in the original units and corresponding time derivatives. Each near-duplicate feature uses a scale of 100 original units. These reproducible settings illustrate the algorithm. Consult device specifications for physical limits. Without a calibrated tool position, the hybrid method ranks by quality and distance alone.

Of 50 episodes, 48 qualify and ten enter validation. Removing three near duplicates from the 38 training episodes leaves 35 candidates. Clustering in 15 PCA dimensions precedes selection of ten episodes. The final training set contains 2,567 frames and validation contains 2,251.

EP 4 and EP 29 fall below the automatic action review threshold but meet the overall criteria. No human reviews are supplied. To require action continuity, add `"dimension_minima": {"action": 60}` and rerun. Fix the evaluation design before adjusting limits to avoid choosing a split based on validation error.

Verification with LeRobot 0.4.4 and PyAV reads all four exported directories and decodes 9,636 SO-101 images. It checks task labels, numerical statistics, indices and action padding at boundaries. In a separate LeRobot environment, run the following checks.

```bash
python tests/verify_lerobot.py curated-so101/train --all
python tests/verify_lerobot.py curated-so101/validation --all
```

## 8. What does the same model learn from different subsets?

Coverage describes the selected movements. To measure their contribution to prediction, [the offline learner](robodatakit/offline.py) uses **behavior cloning**, training a model to predict the demonstrator's command from recorded state. Each sample retains its state, action, episode and frame.

A controlled selection experiment fixes three independently replaceable components. The model predicts commands, the policy processes its outputs and the replay sampler selects training frames.

| Component | Interface | Implementations |
|---|---|---|
| Model | `fit(states, actions)`, `predict(states)` | `RidgeModel` for regularized regression, `MeanModel` for a constant baseline |
| Policy | `fit(model, training_actions)`, `__call__(states)` | `IdentityPolicy` for unchanged output, `ClipPolicy` for bounded commands |
| Replay | `sample(training_episodes, count) -> Batch` | `EpisodeReplay` samples an episode and then a frame, `FrameReplay` samples all frames uniformly |

For $E$ training episodes with lengths $T_i$, episode-balanced sampling gives each frame in episode $i$ probability $1/(E T_i)$. Frame-balanced sampling gives each frame probability $1/\sum_i T_i$. With lengths two and eight, the shorter episode supplies 50% of samples under the first scheme and 20% under the second. Both samplers return valid training frames without constructing cross-episode transitions.

```python
from robodatakit.offline import (
    OfflineLearner, RidgeModel, MeanModel, ClipPolicy, FrameReplay, EpisodeReplay
)

learner = OfflineLearner(
    model=RidgeModel(alpha=0.2),
    policy=ClipPolicy(),
    replay=FrameReplay(seed=12),
    samples=1000,
)
metrics = learner.run("subsets")
copy_for_next_trial = learner.clone()
assert copy_for_next_trial.model.alpha == 0.2
assert copy_for_next_trial.replay.seed == 12
assert not hasattr(copy_for_next_trial.model, "weights_")

copy_for_next_trial.model = MeanModel()
copy_for_next_trial.replay = EpisodeReplay(seed=12)
print(copy_for_next_trial.run("subsets"))
```

The ridge model standardizes sampled training states and fits regularized least squares with an unpenalized intercept. `ClipPolicy` defaults to training action extrema. Custom components can inherit `Component` and use a `dataclass` for constructor settings. See `OffsetPolicy` in [the offline tests](tests/test_offline.py).

### Preserve configuration across trials

Changing subsets requires identical model configuration and fresh training state. `clone()`, `copy()` and deep copying reconstruct components from `init=True` fields, recursively copy nested settings and reset fitted weights, sampled batches and random streams. Tests cover defaults and custom values, following the approach in [autonomous-learning-library PR #314](https://github.com/cpnota/autonomous-learning-library/pull/314/files).

Regression tests verify regularization strength, seeds, clipping bounds and nested lists. They check that editing a copy leaves the original untouched, the first sample is reproducible and validation inputs have no influence on fitting. Another test protects the grouped split in Section 3 against excessive validation duplicates.

### Compare methods on the same validation set

[The comparison script](examples/compare_curation.py) fixes 16 synthetic validation episodes, 56 training candidates and one ridge model. Each method exports its own subset and samples 4,096 frames with replacement using equal episode weights. Five runs use seeds 42 through 46. On all 2,138 validation frames, compute the mean absolute error (MAE) per axis, divide by the predefined action scale and average across channels. Standard deviation measures variation from replay sampling.

| Method | Training episodes | Mean normalized action error ↓ | Standard deviation over five runs |
|---|---:|---:|---:|
| Quality | 16 | 0.016702 | 0.000302 |
| Balanced | 16 | 0.015348 | 0.000147 |
| K-center | 16 | 0.015879 | 0.000203 |
| FPS | 16 | 0.015964 | 0.000142 |
| Workspace gain | 16 | 0.015851 | 0.000172 |
| Hybrid | 16 | 0.015822 | 0.000200 |
| All candidates | 56 | 0.015822 | 0.000142 |

Quality ranking yields the highest mean quality score and validation error of 0.016702. Cluster balancing selects four examples per route and achieves the lowest error in this experiment, 0.015348. Hybrid selection and all 56 candidates yield approximately 0.01582210 and 0.01582167, identical after rounding to six decimal places.

The synthetic commands target the state two frames ahead. Nearby states are highly correlated. These results measure prediction along an expert's path. Once the model controls the arm, its last command also determines the next state it observes.

### Implementation guide

| File | Responsibility |
|---|---|
| [`curation.py`](robodatakit/curation.py) | `curate_dataset` coordinates scoring, grouping, selection, auditing and export |
| [`curate_split.py`](robodatakit/curate_split.py) | `group_and_split` creates indivisible groups and `audit_split` checks pairs again |
| [`curate_select.py`](robodatakit/curate_select.py) | `fixed_vectors`, `deduplicate`, `fit_pool` and `select_subset` |
| [`curate_export.py`](robodatakit/curate_export.py) | `export_subsets` writes separate datasets and verifies video references |
| [`clean_tables.py`](robodatakit/clean_tables.py) and [`clean_video.py`](robodatakit/clean_video.py) | Shared index reconstruction, statistics and video encoding |
| [`offline.py`](robodatakit/offline.py) | Replaceable models, policies and replay samplers |
| [`curation.html`](robodatakit/curation.html) | Offline budget curves, method comparison, episode explanations and leakage checks |
| `tests/test_curate_*.py` and `tests/test_offline.py` | Mathematical boundaries, rollback, configuration copying and validation isolation |

## 9. Verify the comparison

- The [continuous integration workflow](.github/workflows/ci.yml) runs on pushes, pull requests and manual dispatch. Python 3.11 and 3.12 run regression tests and synthetic exports. Ruff checks lint and formatting. See [Python workflows on GitHub](https://docs.github.com/en/actions/tutorials/build-and-test-code/python) and [Ruff formatting](https://docs.astral.sh/ruff/formatter/).
- The [issue template](.github/ISSUE_TEMPLATE/bug_report.yml) requests minimal inputs, settings and logs. The [pull request template](.github/pull_request_template.md) records behavior changes, regression tests and compatibility. Follow the [contribution guide](CONTRIBUTING.md).
- Retain `curation.json`, the source revision, configurations, recording groups and locked split. For a screening change, rerun its regression case and then the full suite. Compare features on a fixed validation set and reserve the independent test set for final evaluation.

```bash
python -m pip install -c reference/curation-py312.txt ".[analysis,curate,dev]"
python -m unittest tests.test_offline tests.test_curate_split -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

After installing Playwright and Chromium, run `python tests/browser_curation.py check08.html so101.curation.html` to check both interactive reports.

With training and validation fixed, the next question concerns sequential decisions. [The imitation learning chapter](TRAINING.md) lets a policy respond to the state its own action produces, then compares offline error with the probability of reaching the target.

---

[Return to the RoboDataKit guide](GUIDE.md)
