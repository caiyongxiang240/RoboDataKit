# RoboDataKit v0.8 · 从 84 条示教中选择 16 条训练轨迹

在一组合成拾放实验中，训练预算只够使用 16 条轨迹。选分数最高的 16 条，平均质量分达到 100，机械臂末端只到过工作空间中的 151 个格子。改为每次优先选能到达最多新位置的轨迹，覆盖数增加到 202 格，却漏掉了三项任务中的一项。**如果训练要兼顾任务、路线和位置，该保留哪 16 条？**

要比较这些选择，首先得保证评估公正。我们先分出一组验证示教，用来测量模型在未见样本上的表现。如果同一次示教的副本既用于训练又用于验证，模型记住训练样本就可能得到很低的验证误差。这种现象称为数据泄漏。为避免它，所有选择方法都在同一批训练候选中挑选，并共用一份与候选隔离的验证集。

## 实验设计

从 [v0.7 的 72 条三轴机械臂合成示教](DISTRIBUTION.md)出发，加入 12 条用于检验筛选效果的轨迹。报告用 EP 标示原始轨迹（episode），编号从 0 开始。EP 72–74 是数值副本。EP 75–80 把原轨迹第一轴的状态和目标指令同时平移 0.006 弧度，模拟“近重复”，即数值略有差异、运动几乎相同的样本。EP 81–83 则在多个时刻出现指令突跳。

生成器把注入记录和路线标签写入 `robodatakit/injections.json` 和 `known_modes.json`，用作独立核对。回归测试移除这两个文件后重新运行，以确认筛选器只依赖观测数据和配置。下面的混合选样方法依次考虑任务、路线和新增位置，兼顾轨迹质量。

| 环节 | 数量 | 核对内容 |
|---|---:|---|
| 原始数据 | 84 | 每条示教保留来源编号（ID） |
| 通过硬性条件 | 81 | 指令突跳的 3 条被排除 |
| 分为训练池与验证集 | 65 + 16 | 原始演示、已知采集组、重复分组互斥 |
| 训练池去重 | 56 | 移除 3 条复制和 6 条近重复 |
| 预算选样 | 16 | 每个候选最多一次，其余 40 条保留在候选池中 |
| 单独导出 | 2,187 + 2,138 帧 | 训练和验证各有一套可读取的 LeRobot v3 数据与来源表 |

两个“16”有不同的来源。验证集按 81 条合格轨迹的 20% 取整，训练集则从 56 条候选中按预算挑选。改变训练预算，验证集保持不变。下文先解释如何得到这 56 条候选，再比较六种选样方法，最后用同一个模型检验选样差异。

### 本地复现

在项目根目录运行以下命令。推荐使用 Python 3.12。安装依赖后，合成示教、筛选、导出和评估都可以离线运行。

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

打开 `check08.html`，拖动预算滑块，观察每多选一条轨迹能覆盖多少新位置。切换策略可以比较同一预算下的结果。页面预览读取预先算好的顺序，原始数据保持不变。

要按最远点采样法选 12 条轨迹，可在 `curate` 命令中加入 `--method fps --budget 12`，并将输出改为 `--output subsets-fps --html check08-fps.html`。只想查看计划时，省略 `--output` 并加入 `--json plan.json`。每次写文件请选择新路径。

### 固定验证集的 Python 调用方式

命令行和 Python 接口共用同一套筛选逻辑。在 Python 中可以先核对训练、验证分区的编号，再固定验证集切换方法。下面的代码沿用 `lab08`。若已经试过上一段中的可选命令，请为 `plan.json` 和 `subsets-fps` 换用新路径。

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

# 锁定相同的验证 ID，切换策略和预算，输出到新目录
other = curate_dataset("lab08", profile, {**cfg, "method": "fps", "budget": 12},
                       analysis=analysis, validation_ids=r["validation_ids"],
                       output="subsets-fps")
```

## 1. 哪些轨迹有资格进入候选集？

### 1.1 复用逐条证据

筛选器从源文件重新计算[七维质量分](QUALITY.md)。这样即使清洗后编号发生变化，每条判断也能对应当前轨迹。设第 $i$ 条轨迹在维度 $j$ 上的分数为 $s_{ij}$，证据覆盖比例为 $c_{ij}$，名义权重为 $w_j$。以证据覆盖比例修正权重，得到综合分 $Q_i$ 和总覆盖率 $C_i$。

$$
Q_i=\frac{\sum_j w_jc_{ij}s_{ij}}{\sum_j w_jc_{ij}},\qquad
C_i=\frac{\sum_j w_jc_{ij}}{\sum_j w_j}.
$$

Q 在 0–100 之间，C 在 0–1 之间。缺失维度不会被填成满分。若没有有效证据，Q 为空。两条轨迹都得 95 分时，可以先看证据覆盖比例，确认两者的分数是否有可比性。

这里需要单独处理冗余度。一条轨迹的静止时长只取决于自身，它在全库中有几个副本却取决于其他轨迹。若计入后者，验证集中的副本就可能改变训练轨迹的得分。筛选器因此只保留静止证据，随后在分组时单独处理复制关系。报告保留原分数 `original_score`，筛选使用重新计算的 `score`。

```python
from robodatakit.quality_score import dimension, pooled_scores

def local_quality(row, weights):
    dims = row["dimensions"].copy()
    idle = [m for m in dims["redundancy"]["metrics"] if m["key"] == "idle"]
    dims["redundancy"] = dimension(*idle)
    result = pooled_scores(dims, weights)
    return result["score"], result["coverage"]
```

### 1.2 通过门槛的条件

- 结构检查完整，时间单调、无异常间隔，局部时钟可以按原帧率重建。已声明的相机不能有解码失败或未对齐帧。
- 分数达到 `min_score`，证据覆盖比例达到 `min_coverage`。没有视频的合成表使用独立的纯数值权重，视频、同步和审核权重为零。
- v0.4 的复核记录需通过源数据快照校验。已有审核记录中含确认异常或未决事件时排除。`require_review=true` 还要求提供审核快照。未提供快照所代表的含义是未审核。
- 自动状态 `blocked` 直接拦截。`review` 保留为软提示供人工核对。需要严格控制单项风险时，在配置中加入 `"dimension_minima": {"action": 60, "motion": 65}`。列出的单项缺少证据或分数不足均会被排除。

`curate_demo.json` 中训练示例的总分线为 80、证据线为 0.90。EP 81–83 因指令突跳未达标。EP 3 与 26 仍有自动速度提示，综合分通过且没有人工结论，混合策略保留了它们。请根据实际部署条件决定是否启用严格单项门槛。

## 2. 哪些轨迹必须留在同一分区？

### 2.1 为什么准备两套特征

划分前要找出相似轨迹，划分后还要衡量哪些轨迹最能代表训练池。这两步都比较距离，但估计距离所需的信息不同。

1. **分组特征**采用预先指定的每通道尺度。它只依赖当前演示、重采样参数和配置，不学习全库的统计量。
2. **训练选样特征**只在分区并去重后，根据训练候选估计通道均值和标准差，做主成分分析（PCA）并将相似运动聚类。验证样本留在计算之外。`features.fit_ids` 列出所有参与拟合的轨迹编号。参见 [scikit-learn 的数据泄漏说明](https://scikit-learn.org/stable/common_pitfalls.html)。

先将每条轨迹映射到归一化进度 $[0,1]$，取 M=32 个进度点。连续状态线性插值，动作取该时刻已生效的最近命令。状态和动作分别除以固定的正尺度向量，再展开。D 表示两个向量合并后的通道数。

$$
x_i=\frac{\operatorname{vec}(q_i/s_q,\ u_i/s_u)}{\sqrt{MD}},
\qquad d(i,j)=\lVert x_i-x_j\rVert_2.
$$

因此 d 等于所有进度点和通道的归一化均方根差，便于解释阈值。合成数据的状态和命令尺度均为 `[2.4, 2.1, 2.5, 1]`，来自三个角度区间宽度和夹爪比例范围。

```python
import numpy as np
from robodatakit.diversity import resample

def descriptor(ep, sq, su, steps=32):
    q, u = resample(ep, steps)
    x = np.concatenate([(q / sq).ravel(), (u / su).ravel()])
    return x / np.sqrt(x.size)
```

EP 75 在 EP 3 的第一状态轴和动作轴都平移了 0.006 rad。一共 8 个通道，只有 2 个变化，距离约为 $(0.006/2.4)\sqrt{2/8}=0.00125$，低于示例门槛 0.003。这个数字依赖单位、动作定义、所选通道及任务。若不同轨迹只在短暂关键帧有差异，32 点采样可能漏检，建议增加采样点或再做逐帧复核。

### 2.2 由多种关系构造分组

程序在通过筛查的轨迹间建立无向边，以下任一条件成立就合并两个端点。

| 关系 | 判定逻辑 |
|---|---|
| 同源裁剪 | 读取 `robodatakit/lineage.parquet`，优先使用 `origin_episode`，否则使用 `source_episode` |
| 同一采集组 | 可选 `groups` 映射，可表示采集 session、操作者、日期或物体实例 |
| 完整数值复制 | 完整 q、u 的形状和数值内容指纹相同，忽略任务编号和时钟改写 |
| 近重复 | 固定尺度向量的欧氏距离小于或等于配置门槛 |

例如 A 与 B 来自同一次采集，B 与 C 又近乎相同。即使 A 和 C 距离较远，也必须把三者放在同一分区。实现中用并查集维护这一传递关系。`find` 找到每个组的代表，循环把相连的两个组合并，最后每个编号都指向所在组的代表。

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

若按采集批次隔离，分组文件可以写成 `{"0":"session-a","1":"session-a","2":"session-b"}`。文件需覆盖全部合格轨迹。Python 接口使用整数键，命令行通过 `--groups groups.json` 读取。将操作者、物体实例等需要隔离的关系提前编码在组号中，才能在划分时保留这些关系。

## 3. 先划分验证集，再对训练池去重

### 3.1 按组划分

给定合格轨迹数 N 和目标比例 p，目标验证条数取 $\lfloor Np+0.5\rfloor$，并保留至少一条训练和一条验证轨迹。以不可拆分组为单位打乱顺序，从头累加各组轨迹数，比较累计数量刚好达到目标前后的两种划分。固定种子运行 256 次。候选方案按以下优先级依次比较。

1. 尽量减少在训练池完全缺失的主任务数。
2. 尽量接近目标验证轨迹条数。
3. 尽量让更多主任务出现在验证集。
4. 减少验证集内的重复及近重复样本对。
5. 缩小任务构成与合格全集的偏差。

由于整组一起分配，目标比例有时只能近似满足。这里以轨迹数衡量偏差。若按组数计算比例，一个包含十条轨迹的组与只含一条的组会占相同份额。参见 [GroupShuffleSplit 对分组单位的说明](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)。

目标条数相同，验证内容也可能不同。只优先选择最接近目标的大组，会在这 16 条验证示教里留下 8 对重复轨迹。按上述五项规则比较，三项任务分别分到 9、5、2 条，重复对为零。报告的 `partition.internal_validation_pairs` 列出验证集内部的重复关系，便于单独核对。

如输入已有 `validation` 或 `val` 区间，会锁定它。原始 `test` 不参与评分或筛选。可重复使用 `--validation-id` 明确指定验证轨迹。锁定集合存在跨组冲突、包含未达标轨迹或与官方划分不符时，程序报错，避免静默修改验证集。自动创建的验证集已受质量门槛及重复约束，评估结论限于这个筛查后分布。对正式评测，应另设未触碰的测试集。

### 3.2 只对训练池做近重复移除

每条轨迹以帧数最多的任务作为主任务。在同一主任务且任务编号集合相同的轨迹内，按质量分降序、证据覆盖降序、原编号升序处理。每次保留当前未被抑制的轨迹，并让它的直接重复邻居退出候选。若两个通道序列相同却带不同任务标注，只将其绑定到同一分区，保留差异供核对。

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

这里 `neighbors` 只包含同任务的对称直接重复边。每个被移除的 ID 都能追踪到保留的候选。若 A≈B、B≈C、A 与 C 差异较大，且 A 的质量最高，保留 A 后去掉 B，C 仍可能保留。划分使用传递闭包，去重使用直接邻居。两者的设计目标分别是保护分区边界、保留有效运动差异。

合成数据在训练池中去除 EP 72–80。`duplicate_of` 指向进入候选池的代表演示，该代表仍需参加后续预算竞争。

## 4. 在固定训练预算下比较六种选样方法

### 4.1 统一比较空间

对去重后的训练候选调用 `trajectory_matrix`。先在所有候选的统一进度点上逐通道标准化，去掉常数列。状态和动作分别除以各自元素数量的平方根，再拼接为每条轨迹一个向量的矩阵。对该矩阵做 PCA，选择累计解释方差至少达到 95% 的最小维数，记保留特征为 $z_i$。

接着用 K-means 把相似轨迹分为若干组（簇），通过衡量簇内紧密程度和簇间分离程度的轮廓系数选择簇数 K。若数据缺少可分辨的差异，则合并为一簇。计算细节见 [v0.7 分布分析](DISTRIBUTION.md)。

56 条合成候选的前两维保留了 98.14% 的方差。第 7 节 SO-101 机械臂的 35 条真实候选则需要 15 维才能保留 95.24%。因此页面用二维图定位样本，选样用全部保留维度计算距离。预算 B 以完整训练轨迹计，上限为去重后的候选数。

下面把问题缩小到五个点、三个名额。两种方法都倾向于选择离已选样本最远的点，只是起点不同。第 4.3 节会逐步算出这两行输出。

```python
from robodatakit.curate_select import select_subset

# 小例子不依赖数据文件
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

### 4.2 质量排序与簇均衡

`quality` 直接选择分数最高的 B 条，作为基线。`balanced` 在所有仍有候选的簇里，先找已选数量最少的簇，再从这些簇中挑最高质量的样本。每次选一条，按原 ID 破同分。小簇耗尽后剩余名额自动分给其他簇。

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

当 B=16、K=4 且每簇至少四条时，得到 4/4/4/4。若某簇只有一条，剩余三条配额会流向其他簇。均衡的是聚类模式。多个任务可能共享同一种抓取路线，仍应检查主任务构成。

### 4.3 贪心选择中心与最远点采样

把每条选中的轨迹看作一个中心。所有候选中，距离最近中心最远的那个点决定了覆盖半径。贪心选择中心（K-Center Greedy）和最远点采样（Farthest Point Sampling，FPS）都试图用有限的中心覆盖分散的运动模式。

给定候选全集 P，目标是在 B 个中心的限制下，让最难代表的那条轨迹到最近中心的距离尽可能小。

$$
R(S)=\max_{i\in P}\min_{j\in S}\|z_i-z_j\|_2,\quad
\min_{S\subseteq P,\ |S|=B}R(S).
$$

维护数组 $D_i=\min_{j\in S}d(z_i,z_j)$。选择 $j^*=\arg\max_{i\notin S}D_i$，随后只需计算所有点到新中心的距离，并逐项取更小值。无需保存整张距离矩阵。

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

这两个选项共享最远优先更新。`kcenter` 以质量最高的轨迹作为起点，`fps` 以距离候选均值最远的点作为起点。这是本项目的初始化约定。同一起点、同一距离与同一平局规则会给出相同顺序。可对照 [Gonzalez 的最远优先算法](https://www.sciencedirect.com/science/article/pii/0304397585902245)、[核心集选择论文](https://arxiv.org/abs/1708.00489) 和 [PyTorch3D 的 FPS 实现](https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/sample_farthest_points.html)。

在上面的一维例子中，K-Center 先选坐标 1，再选距离它 9 的点 10。坐标 4 距最近中心 3，因此第三个选它。覆盖半径依次为 9、3、1。FPS 从坐标 10 开始，然后选择 0、4。最后的半径也为 1。

对于标准度量下、仅有数量限制的离散 K-Center，最远优先给出 2 倍近似界。直观地看，B 个已选点加上下一个最远点，共 B+1 个点，任意两个的距离至少为当前半径 R。最优 B 个球中必有一个球覆盖其中两个点，三角不等式给出 $R\le 2R^*$。这个界描述给定特征空间内的覆盖半径。加入任务、质量或空间覆盖约束后，需要重新评估相应目标。

每次更新的距离代价为 $O(Nd)$，总计 $O(BNd)$。除特征矩阵和临时差分矩阵外，最近距离向量只占 $O(N)$。噪声离群点也可能离其他轨迹很远，因此质量门槛应先于最远优先选择。

### 4.4 工作空间覆盖增量

前两种距离方法衡量动作序列的差异。若目标是让末端尽量多去不同位置，就在固定网格内把每格视作一个体素，将候选的全部末端采样点转换为体素集合 $V_i$。末端位置既可以来自实测的三维坐标，也可以由标定后的关节读数和标准 Denavit–Hartenberg（DH）几何参数推算得到。边界、参考坐标系和掩码沿用 [v0.7](DISTRIBUTION.md)。定义已覆盖体素集合 $U(S)=\bigcup_{j\in S}V_j$。

$$
\Delta_i=|V_i\setminus U(S)|,\qquad
C(S)=\frac{|U(S)|}{|M|}.
$$

其中 M 是事先规定的有效体素集合。比如第一条覆盖 {1,2,3,4}，第二条覆盖 {1,2,3,5}，第三条覆盖 {6,7}。已选第一条后，第二条只能新增 1 格，第三条能新增 2 格，故下一步选第三条。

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

同一体素的多次访问只计一次。所有新增数均为零时按质量继续填满预算。这个集合并集目标是单调次模函数，已选集合越大，下一条轨迹的增量越小或不变。在等成本、仅限制选择数量时，最大边际增益贪心的经典保证是最优覆盖的至少 $1-1/e$。参见 [Cornell 次模优化讲义](https://www.cs.cornell.edu/courses/cs6820/2019fa/handouts/submod.pdf)。如果训练限制为总帧数或时长，必须重新设计成本约束，不能直接套用该保证。

### 4.5 混合选样

默认 `hybrid` 每一步遵循三个规则。

1. 若仍有未覆盖的主任务，优先在这些任务中选择。
2. 仅保留其中当前入选数最少的簇所对应的轨迹。
3. 在剩余候选内计算综合优先级，最高者入选。优先级相同先选分数高者，再选源 ID 小者。

$$
P_i=\frac{w_q Q_i/100+w_d D_i/\max D+w_v\Delta_i/\max\Delta}
{w_q+w_d+w_v}.
$$

最大值只在本轮允许的候选上计算。首轮无已选点，距离项记零。所有增量为零时对应项为零。默认权重依次为 0.20、0.45、0.35，可在 `weights` 覆盖。缺少工作空间时去掉该项后重新归一化，单独请求 `workspace` 策略则报错。此分数用于当前轮比较，不应把不同时刻的优先级直接当作质量分比较。

示例中最先入选的是 EP 70，新增 27 格。第二条 EP 19 新增 22 格，第三条 EP 13 新增 16 格。16 步后共覆盖 183 格。每一步的 `priority`、`distance_before`、`gain`、`occupied` 和 `radius` 都在 `methods[].curve` 中。

## 5. 质量最高、覆盖最广和任务齐全分别需要什么选择？

合成实验的训练候选有 56 条，共 7,715 帧，四簇大小为 16、15、13、12。它们总计覆盖 213 个体素。比较以下策略时，输入候选、验证集、轨迹预算、特征空间和参考网格都保持相同。

| 策略 | 训练帧数 | 质量均值 ↑ | 覆盖半径 ↓ | 已覆盖体素 ↑ | 簇内入选数 |
|---|---:|---:|---:|---:|---|
| 质量排序 | 2,381 | 100.00 | 0.2011 | 151 | 5 / 5 / 1 / 5 |
| 簇均衡 | 2,408 | 99.90 | 0.2011 | 152 | 4 / 4 / 4 / 4 |
| K-Center | 2,161 | 98.61 | 0.1033 | 171 | 3 / 5 / 3 / 5 |
| FPS | 2,189 | 99.08 | 0.1035 | 160 | 4 / 5 / 3 / 4 |
| 工作空间增量 | 2,145 | 97.55 | 0.1877 | 202 | 3 / 3 / 6 / 4 |
| 混合 | 2,187 | 98.17 | 0.1400 | 183 | 4 / 4 / 4 / 4 |

回到开头的选择。质量排序的平均分是 100，但第三簇仅有一条入选。空间增量法覆盖 202 格，只涵盖三项任务中的两项。若希望三项任务都出现、四条路线各占四个名额，混合策略满足这两个条件，并覆盖了训练候选所访问体素的 $183/213=85.92\%$。若关心整个参考盒，则占用率为 $183/1296=14.12\%$。前者衡量选样保留了多少已见位置，后者衡量这些位置在预设空间中占多大比例。

## 6. 怎样验证训练和验证数据的隔离？

第一次检查发生在训练池和验证集之间，第二次检查发生在最终训练子集和验证集之间。两次都重新计算跨分区数值距离，不依赖构图时保存的近邻列表。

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

这段代码检查编号、组号和距离。正式实现 `audit_split` 还会核对原始示教、采集会话、已有分区归属、完整数值副本和近重复对。检查失败会阻止导出。生成视频时，程序还会按源视频的实际路径和画面显示时间戳（PTS）检查是否复用了同一帧。

| 数据 | 训练池对验证集 | 最终训练对验证集 | 最近距离 | 近重复阈值 |
|---|---:|---:|---:|---:|
| 合成 | 65 × 16 = 1,040 | 16 × 16 = 256 | 0.00927 | 0.003 |
| SO-101 | 38 × 10 = 380 | 10 × 10 = 100 | 0.05809 | 0.050 |

两组的最终跨分区数值复制和近重复计数均为零。`partition.audit` 记录完整训练池，`leakage` 记录最终选择。`closest_pair` 记录最近跨侧样本，可以优先回放核对。

如何补充检查取决于数据来源。同一物体跨批次出现时，需按实例编号隔离。画面转码到不同文件时，可用图像相似度复查。若片段缺少来源表且只有局部重叠，可以按短窗口比对动作序列。

精确扫描全部合格轨迹对耗时 $O(N^2MD)$。近重复关系密集时，边表也可能达到二次规模。大型数据集可先检索候选对再精确复核，并抽样估计漏检率。

## 7. 怎样导出两套可独立读取的 LeRobot 数据？

输出目录内的 `train` 和 `validation` 分别是独立的 [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)。每一侧单独建立连续的局部轨迹 ID，并各自生成统计文件。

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
    └── 同样的目录结构
```

纯数值表没有 `videos`。选样顺序记录在 `methods[].ids` 和 `episodes[].rank`。实际写入按原编号升序，`train_ids` 与 `validation_ids` 是原始 ID 列表，位置就是新的本地 episode ID。

### 7.1 重建索引和元数据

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

若一条原轨迹长 n，新全局帧索引为 `offset + arange(n)`，本地帧号为 `arange(n)`，局部时钟为 `arange(n)/fps`。元数据范围为半开区间 `[offset,offset+n)`。写完后更新 offset。输入原时钟与理想规则时钟偏差超限时停止，避免悄悄改变不规则采样的时间含义。

状态和动作逐帧保留，局部任务词表按任务文本重建。两侧相同的整数任务编号可能对应不同任务，跨侧必须按文本映射。训练使用训练侧统计量，评估时用同一套训练统计量。验证目录内的独立统计量只用于该目录的格式完整性、审计和分布检查。

### 7.2 同步重建多相机视频

读取源视频分片的时间范围，使用各相机解码帧的 PTS 与数值表局部时钟匹配。为每个保留时刻选择误差限制内的相邻帧，检查时间严格递增、无同一来源帧重复使用。各相机按相同样本顺序编码为 H.264，重建 `from_timestamp`、`to_timestamp`，然后回读检查。重编码会改变像素值，索引和帧对应关系通过来源表追溯。

每条导出帧保留 `source_episode`、`source_frame`、`source_index` 等字段。存在上游来源记录时，还保留可用的最早 `origin_episode` 与原始帧信息。重新筛选已裁剪数据时，依然可把同一原始示范产生的不同片段绑定到同一侧。

输出在同级临时目录生成。只有训练、验证两套表和视频全部检查通过后，才将整个临时目录重命名为输出目录。现有路径、数据集内部路径和空分区都会被拒绝。导出器支持标准状态与动作列、整数帧率和可选的多路无音轨彩色视频，每侧合并为一个数据分片、每相机一个视频分片。额外奖励、终止标志或自定义特征需要先定义保留与重建规则。

### 7.3 复现真实数据结果

真实样本来自 [LeRobot SO-101 Pick & Place 固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。请确保双相机文件存在。若已在 v0.5 下载完整版，可复用该目录。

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

为了让验证集中的样本不影响训练筛选，这里预先为各通道设定统一阈值，速度、加速度、加加速度、单步动作依次为 180、1,800、54,000、6，单位取原始读数及其对应时间导数。近重复特征按每通道 100 个原始读数单位换算。它们仅作为可复现实验配置，不代表硬件物理限位。数据没有提供标定后的末端点，因此未估算工作空间，混合方法只用质量和距离两项排序。

原始 50 条中有 48 条达标，10 条留作验证。38 条训练池演示中去除 3 条近重复，35 条候选经 15 维 PCA 聚类后选出 10 条。最终训练 2,567 帧，验证 2,251 帧。EP 4 和 EP 29 的动作连续性低于 v0.6 自动单项复核线，但符合示例综合门槛。没有提供人工审核。若动作连续性是硬性条件，给筛选配置增加 `"dimension_minima": {"action": 60}` 并重新运行。调整门槛前应提前锁定评估方案，避免用验证误差反复挑选划分。

本地使用 LeRobot 0.4.4 和 PyAV 验证四个物理目录，完整解码 SO-101 的 9,636 张图像。测试还核对任务标签、数值统计、索引和跨轨迹边界动作窗口补齐。已有独立的 LeRobot 环境可运行以下验证。

```bash
python tests/verify_lerobot.py curated-so101/train --all
python tests/verify_lerobot.py curated-so101/validation --all
```

## 8. 同一模型从不同子集中学到了什么？

覆盖率反映选中了哪些运动，要衡量这些运动对预测动作有多大帮助，还需要一次训练实验。[离线学习模块](robodatakit/offline.py)采用行为克隆，即让模型根据记录的状态预测示教者的控制指令。每条训练样本包含同一时刻的状态、动作、轨迹编号和帧号。

为了单独考察选样方法的影响，训练时固定三项设置。模型预测指令，动作策略处理模型输出，经验回放决定从已保存的示教中抽哪些帧。三者都可以独立替换。

| 组件 | 接口 | 内置实现 |
|---|---|---|
| 预测模型 | `fit(states, actions)`、`predict(states)` | `RidgeModel` 岭回归、`MeanModel` 常量基线 |
| 动作策略 | `fit(model, training_actions)`、`__call__(states)` | `IdentityPolicy` 原样输出、`ClipPolicy` 指令限幅 |
| 经验回放 | `sample(training_episodes, count) -> Batch` | `EpisodeReplay` 等概率抽轨迹再抽帧、`FrameReplay` 等概率抽帧 |

设训练集共有 $E$ 条轨迹，第 $i$ 条含 $T_i$ 帧。轨迹等权时，该轨迹内某帧的抽样概率为 $1/(E T_i)$。逐帧等权时，每帧概率为 $1/\sum_i T_i$。两条轨迹长度分别为 2、8 帧时，按轨迹抽样选择短轨迹的概率为 50%，按帧抽样约为 20%。两个采样器都只从训练分区取样，返回有效帧，不创建跨轨迹转移。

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

模型对训练回放的状态做标准化，拟合正则化最小二乘，截距不受惩罚。没有给 `ClipPolicy` 指定范围时，使用训练动作的极值。所有组件都可继承 `Component` 并用 `dataclass` 定义构造配置。自定义行为可参考 `tests/test_offline.py` 里的 `OffsetPolicy`。

### 为什么复制测试重要

更换选样方法后，比较实验需要相同的模型配置和全新的训练状态。`clone()`、`copy()` 和深复制按标记为 `init=True` 的字段重新构造组件，递归复制嵌套配置，并重置模型权重、采样批次和随机数流。测试覆盖默认配置和自定义配置，做法可参照 [autonomous-learning-library 的第 314 号合并请求](https://github.com/cpnota/autonomous-learning-library/pull/314/files)。

回归测试会检查自定义正则强度、随机种子、限幅和嵌套列表是否保留，改动副本是否污染原对象，首次采样能否复现，以及验证数据是否影响模型拟合。另一个测试专门核对第 3 节的分组结果，防止验证集中出现过多副本。

### 用相同验证集比较六种选样方法

`examples/compare_curation.py` 固定 16 条合成验证轨迹、56 条训练候选和同一个岭回归模型。每种方法单独导出训练子集，再按轨迹等权、有放回地抽取 4,096 帧。分别用随机种子 42 至 46 重复五次。每次在全部 2,138 个验证帧上逐轴计算平均绝对误差（Mean Absolute Error，MAE），除以预设动作尺度后再对各通道取平均。表中标准差反映回放抽样带来的变化。

| 方法 | 训练轨迹 | 归一化动作误差均值 ↓ | 5 次标准差 |
|---|---:|---:|---:|
| 质量排序 | 16 | 0.016702 | 0.000302 |
| 簇均衡 | 16 | 0.015348 | 0.000147 |
| K-Center | 16 | 0.015879 | 0.000203 |
| FPS | 16 | 0.015964 | 0.000142 |
| 空间增量 | 16 | 0.015851 | 0.000172 |
| 混合 | 16 | 0.015822 | 0.000200 |
| 全部训练候选 | 56 | 0.015822 | 0.000142 |

质量排序平均得分最高，验证误差却达到 0.016702。簇均衡保留了四类路线各四条，验证误差为 0.015348，在本组实验中最低。混合策略与使用全部 56 条候选的误差分别约为 0.01582210 和 0.01582167，四舍五入到六位小数后相同。

这里的示教指令由两帧后的状态生成，前后时刻高度相关。上述比较回答的是“给定专家走到的位置，模型能否预测下一条指令”。让模型连续控制机械臂时，它接下来看到的位置还取决于自己上一步的动作。

### 项目中的接口

| 实现文件 | 主要入口与职责 |
|---|---|
| `robodatakit/curation.py` | `curate_dataset` 串起评分、分组、筛选、审计和导出 |
| `robodatakit/curate_split.py` | `group_and_split` 用并查集建立不可拆分的组，`audit_split` 逐对复查 |
| `robodatakit/curate_select.py` | `fixed_vectors`、`deduplicate`、`fit_pool`、`select_subset` |
| `robodatakit/curate_export.py` | `export_subsets` 生成独立目录并检查源视频引用 |
| `robodatakit/clean_tables.py`、`clean_video.py` | 复用 v0.5 索引重建、统计量与视频重编码 |
| `robodatakit/offline.py` | 可替换的模型、动作输出策略和离线经验回放 |
| `robodatakit/curation.html` | 单文件报告，预算曲线、策略切换、逐条解释和泄漏检查 |
| `tests/test_curate_*.py`、`test_offline.py` | 数学边界、失败回滚、复制配置和验证集隔离的回归用例 |

## 9. 怎样复核这次比较？

- `.github/workflows/ci.yml` 在推送代码、发起合并请求或手动触发时运行。Python 3.11 与 3.12 分别执行测试与合成数据端到端导出，另有 Ruff 静态检查与格式检查。参见 [GitHub Python 工作流说明](https://docs.github.com/en/actions/tutorials/build-and-test-code/python) 和 [Ruff 格式检查](https://docs.astral.sh/ruff/formatter/)。
- `.github/ISSUE_TEMPLATE/bug_report.yml` 记录复现所需的最小输入、配置与日志。`.github/pull_request_template.md` 引导提交者说明行为变化、回归用例和兼容性。具体步骤见 [贡献指南](CONTRIBUTING.md)。
- 保留 `curation.json`、源数据版本、配置、采集组文件和固定划分。若筛查规则变动，重跑被修复的失败用例、再跑全套检查。新特征应比较训练候选在固定验证集下的结果，避免把策略调参过程与最终独立测试混在一起。

```bash
python -m pip install -c reference/curation-py312.txt ".[analysis,curate,dev]"
python -m unittest tests.test_offline tests.test_curate_split -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

安装 Playwright 和 Chromium 后可以运行浏览器测试 `python tests/browser_curation.py check08.html so101.curation.html`。它会同时检查合成示教和 SO-101 的交互报告。

有了固定的训练子集和验证集，就可以进一步检验连续决策时的表现。[v0.9 模仿学习与数据价值评估](TRAINING.md)让策略根据自己执行动作后的状态继续决策，比较离线预测误差和实际到达目标的成功率。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
