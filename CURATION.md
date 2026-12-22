# RoboDataKit v0.8　智能筛选与 LeRobot 训练子集构建

## 先从一个能验证的实验开始

假设有 84 条演示，训练预算只允许使用 16 条。如何避免只选到重复的简单路线，又能保留可信的离线评估？

合成实验沿用 v0.7 的 72 条三轴机械臂演示。新增 EP 72–74 为数值复制，EP 75–80 将原演示第一轴的状态和目标指令同时平移 0.006 rad，EP 81–83 在多个时刻注入指令突跳。生成真值写入 `robodatakit/injections.json` 和 `known_modes.json`，筛选器不读取它们。测试会删除这两个文件后再运行，验证结果仍然成立。

| 环节 | 数量 | 可验证的不变量 |
|---|---:|---|
| 原始数据 | 84 | 每条演示保留源 episode ID |
| 通过硬性条件 | 81 | 指令突跳的 3 条被排除 |
| 分为训练池与验证集 | 65 + 16 | 原始演示、已知采集组、重复分组互斥 |
| 训练池去重 | 56 | 移除 3 条复制和 6 条近重复 |
| 预算选样 | 16 | 每个候选最多一次，其他 40 条可供后续补采分析 |
| 单独导出 | 2,187 + 2,138 帧 | 训练和验证各有一套可读取的 LeRobot v3 数据与来源表 |

验证集比例作用于通过初筛的 81 条数据。训练预算作用于去重后的 56 条候选。在这个例子里两侧恰好各 16 条，原始验证比例约为 20%。切换选样策略时，验证集应保持不变。

### 本地复现

从解压后的仓库根目录执行。推荐 Python 3.12，安装依赖后合成演示与筛选都能离线运行。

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

打开 `check08.html`，先看预算滑块每向右移动一步带来的增益，再切换策略对比同一预算下的结果。界面上的预览只切换已计算的轨迹顺序，不改写数据。要生成另一套目录，使用 `--method fps --budget 12 --output subsets-fps` 并换一个新的 HTML 文件名。省略 `--output` 时只做规划，可以另加 `--json plan.json`。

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

Python 入口与 CLI 共用实现。这里复用已生成的 `lab08`，只生成一份规划。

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

## 1　基于质量评分过滤

### 1.1 复用逐条证据

沿用 v0.6 的权重、锚点和原始检测逻辑，重新读取源文件计算评分，避免把旧 JSON 中的编号套到已经重新编号的数据集。设第 i 条轨迹在维度 j 上的分数为 $s_{ij}$，证据覆盖比例为 $c_{ij}$，标称权重为 $w_j$。

$$
Q_i=\frac{\sum_j w_jc_{ij}s_{ij}}{\sum_j w_jc_{ij}},\qquad
C_i=\frac{\sum_j w_jc_{ij}}{\sum_j w_j}.
$$

Q 在 0–100 之间，C 在 0–1 之间。缺失维度不会被填成满分。若没有有效证据，Q 为空。两条轨迹都得 95 分时，可以先看证据覆盖比例，确认两者的分数是否有可比性。

v0.6 的冗余度同时考虑静止时长和全库完全重复次数。全库计数可能受到另一分区样本的影响。v0.8 在进入质量门槛前重新计算该维度，只保留单条轨迹内部的静止证据，复制关系在后续分组阶段单独处理。报告中 `original_score` 用于核对原始评分，`score` 才是参与筛选的分数。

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

## 2　近重复检测与不可拆分组

### 2.1 为什么准备两套特征

划分前需要发现跨轨迹相似性，但全库拟合的标准差、PCA 或 K-means 会把验证数据的信息传给训练筛选。项目采用两个阶段的表示。

1. **分组特征**采用预先指定的每通道尺度。它只依赖当前演示、重采样参数和配置，不学习全库的统计量。
2. **训练选样特征**只在划分并去重后的训练候选上拟合。验证样本不进入训练标准化、PCA、聚类和覆盖增量集合。可查 `features.fit_ids` 验证。有关先划分再拟合的原则，参见 [scikit-learn 的数据泄漏说明](https://scikit-learn.org/stable/common_pitfalls.html)。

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

并查集使关系具有传递性。假设 A 与 B 同源、B 与 C 近重复，即使 A 与 C 距离较远，也必须将 A、B、C 一起分配。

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

外部分组文件是 JSON 对象。示意 `{"0":"session-a","1":"session-a","2":"session-b"}`。实际文件需覆盖全部合格轨迹。Python API 使用整数键，CLI 通过 `--groups groups.json` 读取。未提供分组文件时，系统无法推断未记录的人员、场景或设备关系。

## 3　先划分验证集，再执行训练去重

### 3.1 按组划分

给定合格轨迹数 N 和目标比例 p，目标验证条数取 $\lfloor Np+0.5\rfloor$，并保留至少一条训练和一条验证轨迹。以不可拆分组为单位打乱顺序，在目标条数附近比较前缀。固定种子运行 256 次。候选方案按以下优先级依次比较。

1. 尽量减少在训练池完全缺失的主任务数。
2. 尽量接近目标验证轨迹条数。
3. 尽量让更多主任务出现在验证集。
4. 减少验证集内的重复及近重复样本对。
5. 缩小任务构成与合格全集的偏差。

这是启发式分组分层，不能保证每个比例精确达标。与直接按组数抽样相比，此处明确关注 episode 数。可参考 [GroupShuffleSplit 对分组单位的说明](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)。

最初版本逐步选取能最快接近目标的组，导致大组优先，16 条验证数据中有 8 对重复轨迹。修正后同一输入的验证集包含 9、5、2 条对应三类任务的演示，内部重复对为零。该故障已写入回归测试。报告 `partition.internal_validation_pairs` 显式列出残留的验证集内部重复关系。

如输入已有 `validation` 或 `val` 区间，会锁定它。原始 `test` 不参与评分或筛选。可重复使用 `--validation-id` 明确指定验证轨迹。锁定集合存在跨组冲突、包含未达标轨迹或与官方划分不符时，程序报错，避免静默修改验证集。自动创建的验证集已受质量门槛及重复约束，评估结论限于这个筛查后分布。对正式评测，应另设未触碰的测试集。

### 3.2 只对训练池做近重复移除

在同一主任务和相同任务 ID 集合内，按质量分降序、证据覆盖降序、原编号升序处理。每次保留当前未被抑制的轨迹，并让它的直接重复邻居退出候选。若两个通道序列相同却带不同任务标注，只将其绑定到同一分区，保留差异供核对。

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

## 4　训练池特征与六种预算选样方法

### 4.1 统一比较空间

对训练候选重新调用 `trajectory_matrix`。状态、动作各通道在训练候选的所有进度点上统一标准化，去掉常数列。每块除以该块元素数量的平方根，再拼接成每条轨迹一个向量的矩阵。只在该矩阵上拟合 PCA，保留累计解释方差至少 95% 的最小维数。记保留特征为 $z_i$。训练候选上的 K-means 根据轮廓系数选 K，退化样本回退到单簇。具体原理见 [v0.7 分布分析](DISTRIBUTION.md)。

合成实验的 56 条候选在前两维已保留 98.14% 方差。真实样本有 35 条候选，需要 15 维才能保留 95.24% 方差。网页上的二维距离只适合作预览。覆盖半径使用实际保留的全部主成分坐标。预算 B 表示完整训练轨迹数，不能超过候选数，也不能将重复记录或验证样本补进来凑数。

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

### 4.3 K-Center Greedy 与最远点采样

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

这两个选项共享最远优先更新。`kcenter` 以质量最高的轨迹作为起点，`fps` 以远离候选均值的点作为起点。这是本项目的初始化约定。同一起点、同一距离与同一平局规则会给出相同顺序。可对照 [Gonzalez 的最远优先算法](https://www.sciencedirect.com/science/article/pii/0304397585902245)、[核心集选择论文](https://arxiv.org/abs/1708.00489) 和 [PyTorch3D 的 FPS 实现](https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/ops/sample_farthest_points.html)。

在上面的一维例子中，K-Center 先选坐标 1，再选距离它 9 的点 10。坐标 4 距最近中心 3，因此第三个选它。覆盖半径依次为 9、3、1。FPS 从坐标 10 开始，然后选择 0、4。最后的半径也为 1。

对于标准度量下、仅有数量限制的离散 K-Center，最远优先给出 2 倍近似界。直观地看，B 个已选点加上下一个最远点，共 B+1 个点，任意两个的距离至少为当前半径 R。最优 B 个球中必有一个球覆盖其中两个点，三角不等式给出 $R\le 2R^*$。这个保证只适用于当前特征空间中的上述目标，不能转化成策略成功率保证。带任务、质量或体素约束的混合算法也不直接继承它。

每次更新的距离代价为 $O(Nd)$，总计 $O(BNd)$。除特征矩阵和临时差分矩阵外，最近距离向量只占 $O(N)$。噪声离群点也可能离其他轨迹很远，因此质量门槛应先于最远优先选择。

### 4.4 工作空间覆盖增量

首先在固定的参考网格里，将每个候选的全部末端采样点变成体素集合 $V_i$。输入可以是实测 XYZ，也可以是带关节标定和几何参数的标准 DH 正向运动学。边界、参考坐标系和掩码沿用 v0.7。定义已覆盖体素集合 $U(S)=\bigcup_{j\in S}V_j$。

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

## 5　同一预算下的真实运行结果

合成实验的训练候选有 56 条，共 7,715 帧，四簇大小为 16、15、13、12。它们总计覆盖 213 个体素。比较以下策略时，输入候选、验证集、轨迹预算、特征空间和参考网格都保持相同。

| 策略 | 训练帧数 | 质量均值 ↑ | 覆盖半径 ↓ | 已覆盖体素 ↑ | 簇内入选数 |
|---|---:|---:|---:|---:|---|
| 质量排序 | 2,381 | 100.00 | 0.2011 | 151 | 5 / 5 / 1 / 5 |
| 簇均衡 | 2,408 | 99.90 | 0.2011 | 152 | 4 / 4 / 4 / 4 |
| K-Center | 2,161 | 98.61 | 0.1033 | 171 | 3 / 5 / 3 / 5 |
| FPS | 2,189 | 99.08 | 0.1035 | 160 | 4 / 5 / 3 / 4 |
| 工作空间增量 | 2,145 | 97.55 | 0.1877 | 202 | 3 / 3 / 6 / 4 |
| 混合 | 2,187 | 98.17 | 0.1400 | 183 | 4 / 4 / 4 / 4 |

空间贪心选出的演示只覆盖三项任务中的两项。混合策略涵盖三项任务、每簇四条，保留了训练候选已见体素的 $183/213=85.92\%$。固定参考盒的占用率则为 $183/1296=14.12\%$。两个百分比的分母不同。PCA 覆盖半径也不等于物理距离。

## 6　数据泄漏检查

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

上述片段仅演示核心计算。正式实现 `audit_split` 会检查 ID、连通组、原始演示、采集会话、跨侧移动、完整数值复制和近重复对。检查失败会阻止导出。视频生成过程中还会检查源视频真实路径和 PTS 的组合有没有被复用。

| 数据 | 训练池对验证集 | 最终训练对验证集 | 最近距离 | 近重复阈值 |
|---|---:|---:|---:|---:|
| 合成 | 65 × 16 = 1,040 | 16 × 16 = 256 | 0.00927 | 0.003 |
| SO-101 | 38 × 10 = 380 | 10 × 10 = 100 | 0.05809 | 0.050 |

两组的最终跨分区数值复制和近重复计数均为零。`partition.audit` 记录完整训练池，`leakage` 记录最终选择。`closest_pair` 记录最近跨侧样本，可以优先回放核对。

这些检查无法发现所有泄漏。缺少会话映射时，同一操作员或物体实例可能出现在两侧。不同文件中重新编码的相同画面不能靠路径和 PTS 识别。没有来源表的局部重叠窗口也可能逃过全轨迹距离检查。正式项目还应根据任务补充窗口指纹、图像相似性、对象实例 ID 和采集批次隔离。距离构图精确扫描所有合格轨迹对，时间为 $O(N^2MD)$，若大量近重复，边表也可能达到二次规模。大规模检索可先提候选再精确复核，但要评估漏召回。

## 7　如何重新导出 LeRobot 训练子集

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

输出在同级临时目录生成。只有训练、验证两套表和视频全部检查通过后，才将整个临时目录重命名为输出目录。现有路径、数据集内部路径和空分区都会被拒绝。当前物化导出针对标准状态与动作列、整数 FPS、可选多路静音 RGB 视频，每侧合并为一个数据分片、每相机一个视频分片。额外奖励、终止标志或自定义特征需要先定义保留与重建规则。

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

v0.6 旧演示中部分阈值参考了整批数据的分布。此处单独使用固定的通道通用示例值，速度、加速度、加加速度、单步动作依次为 180、1,800、54,000、6，单位取原始读数及其对应时间导数。近重复特征按每通道 100 个原始读数单位换算。它们仅作为可复现实验配置，不代表硬件物理限位。数据没有提供标定后的末端点，因此未估算工作空间，混合方法只用质量和距离两项排序。

原始 50 条中有 48 条达标，10 条留作验证。38 条训练池演示中去除 3 条近重复，35 条候选经 15 维 PCA 聚类后选出 10 条。最终训练 2,567 帧，验证 2,251 帧。EP 4 和 EP 29 的动作连续性低于 v0.6 自动单项复核线，但符合示例综合门槛。没有提供人工审核。若动作连续性是硬性条件，给筛选配置增加 `"dimension_minima": {"action": 60}` 并重新运行。调整门槛前应提前锁定评估方案，避免用验证误差反复挑选划分。

本地使用 LeRobot 0.4.4 和 PyAV 验证四个物理目录，完整解码 SO-101 的 9,636 张图像。测试还核对任务标签、数值统计、索引和跨轨迹边界动作窗口补齐。已有独立的 LeRobot 环境可运行以下验证。

```bash
python tests/verify_lerobot.py curated-so101/train --all
python tests/verify_lerobot.py curated-so101/validation --all
```

## 8　独立替换模型、策略和经验回放

`robodatakit/offline.py` 提供一个小型离线行为克隆实验。每条经验由同一时刻的状态、动作、本地轨迹号、帧号组成。当前实验不依赖环境交互，不创建虚构的奖励或终止标志。这里的动作策略与前面选择轨迹的策略是两层不同的接口。

| 组件 | 接口 | 内置实现 |
|---|---|---|
| 预测模型 | `fit(states, actions)`、`predict(states)` | `RidgeModel` 岭回归、`MeanModel` 常量基线 |
| 动作策略 | `fit(model, training_actions)`、`__call__(states)` | `IdentityPolicy` 原样输出、`ClipPolicy` 指令限幅 |
| 经验回放 | `sample(training_episodes, count) -> Batch` | `EpisodeReplay` 等概率抽轨迹再抽帧、`FrameReplay` 等概率抽帧 |

轨迹等权时，某条轨迹内某帧的抽样概率为 $1/(E T_i)$。逐帧等权时，每帧概率为 $1/\sum_i T_i$。两条轨迹长度分别为 2、8 帧时，按轨迹抽样选择短轨迹的概率为 50%，按帧抽样约为 20%。两个采样器都只从训练分区取样，返回有效帧，不创建跨轨迹转移。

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

[autonomous-learning-library 的 PR #314](https://github.com/cpnota/autonomous-learning-library/pull/314/files) 在复制环境时保留构造参数和包装配置，并为默认与自定义设置补充测试。本项目采用相同的测试思路。`clone()`、`copy()` 和深复制会根据标记为 `init=True` 的字段重新构造组件。嵌套配置深复制，模型权重、采样批次及已推进的随机数流均不复制。配置复制适合新实验。若需要训练断点恢复，应设计独立的状态保存接口。

回归测试会检查自定义正则强度、随机种子、限幅和嵌套列表是否保留，改动副本是否污染原对象，首次采样能否复现，以及验证数据是否影响模型拟合。原先的“大组优先”划分缺陷也有独立的重现和防回退测试。

### 用相同验证集比较六种选样方法

`examples/compare_curation.py` 固定 16 条合成验证轨迹、相同的 56 条训练候选和同一个岭回归模型。每种方法独立物化导出，从训练侧按轨迹等权、有放回抽 4,096 帧，重复 5 个随机种子 42–46。对验证侧全部 2,138 帧逐轴计算 MAE，再除以预先配置的动作尺度并对通道取平均。表中标准差只衡量回放抽样造成的变化。

| 方法 | 训练轨迹 | 归一化动作误差均值 ↓ | 5 次标准差 |
|---|---:|---:|---:|
| 质量排序 | 16 | 0.016702 | 0.000302 |
| 簇均衡 | 16 | 0.015348 | 0.000147 |
| K-Center | 16 | 0.015879 | 0.000203 |
| FPS | 16 | 0.015964 | 0.000142 |
| 空间增量 | 16 | 0.015851 | 0.000172 |
| 混合 | 16 | 0.015822 | 0.000200 |
| 全部训练候选 | 56 | 0.015822 | 0.000142 |

混合策略与使用全部 56 条训练候选的平均误差分别约为 0.01582210 和 0.01582167。两者在本次简单回归任务上的数值接近，不能据此断言两个策略等效。合成动作直接由未来两帧的状态生成，预测目标本身具有较强时间相关性。这一实验没有验证闭环成功率、视觉理解或跨环境泛化。

## 9　GitHub 与长期维护

- `.github/workflows/ci.yml` 在 push、PR 和手动触发时运行。Python 3.11 与 3.12 分别执行测试与合成数据端到端导出，另有 Ruff 静态检查与格式检查。参见 [GitHub Python 工作流说明](https://docs.github.com/en/actions/tutorials/build-and-test-code/python) 和 [Ruff 格式检查](https://docs.astral.sh/ruff/formatter/)。
- `.github/ISSUE_TEMPLATE/bug_report.yml` 记录复现所需的最小输入、配置与日志。`.github/pull_request_template.md` 引导提交者说明行为变化、回归用例和兼容性。具体步骤见 [贡献指南](CONTRIBUTING.md)。
- 保留 `curation.json`、源数据版本、配置、采集组文件和固定划分。若筛查规则变动，重跑被修复的失败用例、再跑全套检查。新特征应比较训练候选在固定验证集下的结果，避免把策略调参过程与最终独立测试混在一起。

```bash
python -m pip install -c reference/curation-py312.txt ".[analysis,curate,dev]"
python -m unittest tests.test_offline tests.test_curate_split -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

浏览器测试可单独安装 Playwright 与 Chromium 后运行 `python tests/browser_curation.py check08.html so101.curation.html`。CI 配置可在推送至你指定的仓库后运行，本地测试与 GitHub 托管运行记录应分开报告。
