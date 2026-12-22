# RoboDataKit v0.7 实战指南

## 从数据分布判断下一批演示该怎么采

假设同一台机器人完成 50 次“把粉色积木放进透明盒子”。如果它每次都从同一处出发，任务成功率很高也无法说明模型见过多少种起始状态和运动路径。v0.7 从三个尺度描述数据。

| 尺度 | 每个样本是什么 | 适合回答的问题 |
|---|---|---|
| 帧 | 一次状态观测及对应动作 | 训练看到哪些数值，哪些指令经常贴近限位 |
| 轨迹 | 一次完整演示 | 演示有多长，动作顺序和形状有几种常见组合 |
| 空间 | 一个固定参考坐标系中的三维体素 | 末端采样点去过哪些位置，哪些区域仍为空 |

v0.6 的质量报告可帮你定位时间戳错误、指令突跳等问题。v0.7 单独输出分布、覆盖和聚类证据，保留原始 episode 编号，方便回到回放与审核页面。稀有演示值得优先核对，单靠簇大小不能决定是否删除数据。

### 先看报告里的两个例子

| 指标 | SO-101 公开拾放演示 | 三轴机械臂合成实验 |
|---|---:|---:|
| 轨迹 / 帧数 / 频率 | 50 / 11,939 / 30 Hz | 72 / 9,853 / 20 Hz |
| 任务总数 / 按帧有效任务数 | 1 / 1.00 | 3 / 2.62 |
| 时长 P05 / P50 / P95，秒 | 6.67 / 7.65 / 9.92 | 5.40 / 6.90 / 7.92 |
| 状态维数 / 动作维数 | 6 / 6 | 4 / 4 |
| 动作相关矩阵有效秩 | 3.28 | 3.47 |
| 末端覆盖 | 未提供标定 | 219 / 1,296 ≈ 16.90% |
| 每条轨迹的特征数 | 384 | 256 |
| 前两主成分方差占比 | 70.05% | 98.17% |
| 达到 95% 方差所用维度 | 16 | 2 |
| UMAP 邻域可信度，k=5 | 0.963 | 0.955 |
| 簇大小 | 11 / 21 / 18 | 18 / 18 / 18 / 18 |
| 平均轮廓系数 | 0.339 | 0.894 |

这两份报告的机器人、任务设计和数据来源都不同。表中结果用来解释指标，不能据此给机器人排名。

## 1　复现与代码导航

使用 Python 3.12 和一个空目录，从解压后的 RoboDataKit 根目录开始。依赖安装需要网络，合成、分析和 HTML 回放可以离线运行。UMAP 首次运行时 Numba 会编译部分函数。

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

浏览器打开 `routes.html`。先切换 PCA 和 UMAP，再切换按主任务和按聚类着色。点击簇卡片会定位到离簇中心最近的真实样本。点“查看路径”，可以在 XY、XZ、YZ 投影中查看当前轨迹的末端运动。关节页可以查看同一关节在不同进度下的簇中位数。

公开样本来自 [lerobot/svla_so101_pickplace 固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。本模块仅读取表格。已下载的同版目录可直接跳过第一行。

```bash
sh examples/fetch_so101.sh so101-full
robodatakit analyze so101-full --config examples/distribution_so101.json \
  --html so101.distribution.html --json so101.distribution.json
python examples/sensitivity.py so101-full examples/distribution_so101.json
```

报告只写入数据集外部尚未使用的文件名。`--episode 20 --episode 14 --episode 41` 可选取子集，所有统计会在子集内重新拟合。要查看全量结果中的一条轨迹，请直接查原报告。`--no-umap` 可跳过非线性投影，不会改变 PCA、聚类和覆盖率。

| 文件 | 推荐阅读顺序 |
|---|---|
| `robodatakit/distribution.py` | 配置、校验、组织 episode、调用各模块 |
| `robodatakit/quality_data.py` | 复用 v0.6 的分片读取、索引和帧检查 |
| `robodatakit/distribution_stats.py` | 任务计数、分位数、直方图、近限位比例、动作相关矩阵 |
| `robodatakit/workspace.py` | 位置来源、标准 DH 正向运动学、体素去重、掩码 |
| `robodatakit/diversity.py` | 对齐、标准化、PCA、UMAP、K-means 与诊断 |
| `robodatakit/reports.py`、`distribution.html` | 安全嵌入 JSON，离线绘图和联动 |
| `examples/make_distribution_demo.py` | 可复现的合成逆运动学、不同抓取路线 |
| `examples/validate_modes.py`、`sensitivity.py` | 外部标签验证、参数敏感性实验 |

Python 接口与 CLI 返回相同的报告结构。

```python
from pathlib import Path
import json
from robodatakit import analyze_dataset, write_distribution

cfg = json.loads(Path("examples/distribution_demo.json").read_text())
r = analyze_dataset("routes", cfg, title="抓放轨迹分布")
print(r["tasks"]["effective"], r["diversity"]["pca_dims"])
for group in r["diversity"]["clusters"]:
    print(group["id"], group["size"], group["representative"])
write_distribution(r, "routes", html_path="inspect.html", json_path="inspect.json")
```

## 2　建立可靠的 episode 边界

[LeRobot v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) 允许多条轨迹写入同一文件。按文件做差分会把相邻演示之间的复位算进去。程序从元数据读取每条轨迹的分片、全局起止索引和长度，再按 `episode_index` 分组检查。同一分片的物理顺序错误可能影响整组轨迹。

每条可用轨迹保留时间 `t[T]`、状态 `q[T,Dq]`、动作 `u[T,Du]` 和逐任务帧数。时间必须严格递增。相邻间隔和 `1/fps` 的差默认最多为标称间隔的 20% 加 1 微秒。时间跳变、缺帧、重复索引、非有限值或不足两帧的轨迹整条排除，避免在断点之间人工补出运动。失效原因写入 `excluded`。清单损坏、任务词表冲突或没有有效轨迹时停止。CLI 成功返回 0，有排除项时写出报告并返回 1，无法完成时返回 2。

原始分布使用全部有效帧。只有构建定长轨迹向量时才会重采样。这里不读取视频、不自动应用审核，也不根据质量分筛选。若训练集由 v0.5 导出，应分析该导出目录，跨版本追踪时查对应的 `lineage.parquet`。拆分出的轨迹仍可能来自同一次原始示范。

## 3　任务分布与长度

令第 e 条轨迹含 $T_e$ 帧，其中任务 j 占 $n_{ej}$ 帧。任务份额有两种常用定义。

$$
p_j^{frame}=\frac{\sum_e n_{ej}}{\sum_e T_e},\qquad
p_j^{episode}=\frac1E\sum_e\frac{n_{ej}}{T_e}.
$$

按帧统计接近均匀抽帧时的训练曝光量。按轨迹统计让每段演示贡献一票，在一条轨迹里有多个任务时按比例分票。比如两条轨迹，第一条各有一帧任务 A、B，第二条全部八帧为 B。A 的帧份额是 10%，轨迹等权份额是 25%，含 A 的轨迹比例是 50%。第三个指标适合看出现频次，各任务相加可以超过 100%。

```python
import numpy as np

def frequencies(counts):
    # 行是轨迹，列是任务，值为帧数。未出现的已登记任务保留零列。
    c = np.asarray(counts, dtype=float)
    frame = c.sum(0) / c.sum()
    episode = (c / c.sum(1, keepdims=True)).mean(0)
    p = frame[frame > 0]
    H = float(-p @ np.log(p))
    return frame, episode, np.exp(H), H / np.log(len(frame)) if len(frame) > 1 else None

print(frequencies([[1, 1], [0, 8]]))
```

任务熵为 $H=-\sum_{p_j>0}p_j\ln p_j$，有效任务数为 $\exp H$。若 K 个任务完全均衡，该值等于 K。归一化熵 $H/\ln K$ 使用声明词表中的任务数，K=1 时不定义。公式可对照 [SciPy 的熵定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html)。JSON 的 `tasks.entropy`、`effective`、`normalized_entropy` 按帧计算。页面切换口径时会依据份额重算。散点颜色按帧数最多的主任务确定，平票取较小任务编号，明细在 `episodes[].task_frames` 中。

合成实验三任务各有 40、24、8 条轨迹，帧数为 5,262、3,342、1,249。把橡皮放进笔盒只占 11.11% 的轨迹，却占 12.68% 的帧，说明这个任务平均更长。

**先区分帧数、首尾跨度和播放时长。** 对一条 T 帧的规则序列，首尾跨度是 $(T-1)/fps$。按每帧展示一个周期计算的播放长度是 $T/fps$。报告用 `t[-1] - t[0]`，并单独统计帧数。SO-101 中位帧数为 230.5，这是偶数个样本中间两项的平均数，时长中位数为 7.65 秒。

```python
def describe(x):
    x = np.asarray(x, dtype=float)
    counts, edges = np.histogram(x, bins=24)
    return np.percentile(x, [5, 50, 95]), x.mean(), x.std(ddof=0), counts, edges
```

按帧数据取样时，长演示有更高权重。若训练使用不补齐的 L 帧窗口，一条轨迹只产生 $\max(T-L+1,0)$ 个候选起点。要预测真实训练曝光量，还要使用训练器的补齐、采样和任务重加权规则。

## 4　关节与动作空间

`observation.state` 描述观测，`action` 是控制指令。先核对各通道名称、顺序、单位和语义。位置目标、位置增量、速度和力矩应分别解读。合成例子采用两帧后的绝对目标，末尾保持终点，第四通道是夹爪开度比例。v0.7 用采集时刻记录的动作，未做延迟补偿。

```python
def axis_distribution(parts, limits=None, margin=.02):
    x = np.concatenate(parts)       # 每项是一条轨迹的某个通道
    step = np.concatenate([np.abs(np.diff(a)) for a in parts])
    answer = {"value": describe(x), "step": describe(step)}
    if limits is not None:
        lo, hi = limits
        valid = (lo <= x) & (x <= hi)
        near = np.minimum(x - lo, hi - x) <= margin * (hi - lo)
        answer.update(saturation=(valid & near).mean(), outside=(~valid).mean())
    return answer
```

差分在每条轨迹内计算，所以总步数应等于有效帧数减有效轨迹数。绝对单步变化量保留原单位，不能直接解释为速度。要比较不同采样率下的速度，需除以有效时间差。旋转关节若跨越 ±π，应先按角度定义消除回绕。夹爪和有限位的普通线性读数不能一律做角度展开。

近限位比例的分子只含合法区间两端各 2% 范围内的样本，越界帧另计。两者分母都为总帧数。限位需来自设备或命令定义，缺失时返回 `null`。合成夹爪约 90.68% 的帧接近全开或全闭，越界为零。合理的抓取保持也会产生这种分布。SO-101 的 `shoulder_pan.pos` 状态 P05 至 P95 约为 −83.15 到 81.96，指令绝对单步变化 P95 约为 4.19，均保留数据中的原始单位。

**多通道联合变化。** 若两维指令总是同步变化，分别画出的直方图可能都很宽。对各非常数通道做总体标准化，构造相关矩阵 $R=Z^\top Z/N$。设其正特征值为 $\lambda_i$，令 $p_i=\lambda_i/\sum_j\lambda_j$。谱熵有效秩取 $\exp(-\sum_i p_i\ln p_i)$。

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

完全线性相关的两列有效秩为 1。SO-101 六个动作通道的有效秩约 3.28，表明变化集中在少数线性方向。这个值不代表可控自由度，也不衡量完整六维空间的体积。非线性依赖仍可能存在。

## 5　工作空间覆盖率

### 5.1 确定末端点和坐标系

关节向量的前三个分量通常无法直接表示末端位置。若状态中已包含同一基座坐标系下的工具中心点，例如第 6 至 8 列为毫米 XYZ，以下配置把读数换算成米。列编号从 0 开始，示例仅适用于匹配的状态表。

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

`frame` 记录坐标系名称，不执行相机到基座的外参变换。如果原始 XYZ 在相机坐标系，先标定并做坐标变换，或在该相机坐标系中固定相应参考盒。直接读取 XYZ 时这些列也会作为状态特征参与轨迹比较，避免同时重复加入多份表达同一姿态的通道。

若只有关节读数，需准备每个转动关节的零位、符号、比例以及标准 DH 几何参数。采用 [标准 DH 约定](https://petercorke.github.io/robotics-toolbox-python/arm_dh.html)，角度以弧度计，长度以米计。

$$
\theta_i=s_i q_{a_i}+b_i,\qquad
A_i=R_z(\theta_i)T_z(d_i)T_x(a)R_x(\alpha_i),\qquad
p=(A_1\cdots A_m)[t_x,t_y,t_z,1]^\top.
$$

这里 $a_i$ 表示配置中的通道索引 `axis`，$a$ 表示当前连杆的长度参数。最后一项 `tool` 是工具点相对最后一个连杆坐标系的三维平移。模型支持串联转动关节，不读取 URDF，也不自动转换改进型 DH。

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

源码的 `positions(q, config)` 同时处理所有帧。合成模型基座高 0.13 m，两段连杆长 0.20、0.16 m，基座旋转之后是肩、肘两个俯仰关节。第 4 个通道为夹爪比例，不参与正解。SO-101 表中没有已标定的工具点、关节换算关系和对应模型，报告给出不可用原因，避免混用两台机器人的参数。

### 5.2 固定分母，再计算并集

给定固定参考盒 $[l,h]$ 及体素数向量 $b$，盒内点的索引为 $\lfloor (p-l)/(h-l)\odot b\rfloor$。边界采用左闭右开，最外层上界落到最后一格。先判越界，再处理上界，防止把盒外位置堆到边界体素。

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

源码用稀疏计数器记录每格访问帧数，所有轨迹取并集，即 $C=|(\cup_e V_e)\cap M|/|M|$，其中并集先计算，再与可用体素集合 M 求交。默认 M 是参考盒的全部格子。可选 `mask` 是独立确定的可达体素索引列表，如 `[[0,0,0],[0,0,1]]`，必须非空、无重复且在网格内。不要以本次演示自身占据的区域定义可达集合。没有掩码时，16.90% 表示参考盒占用率，无法解释为机器人全部可达空间的比例。

报告满足 `inside + outside + outside_mask = summary.frames`。路径预览每条最多 80 点，空间计数使用所有原始样本。二维热图把第三轴的访问次数求和，与三维去重计数分开。停留 100 帧提高热度，只给覆盖率贡献一个体素。离散采样不补齐两个位置之间途经的格子。

### 5.3 在同一批数据上改变网格

```python
for bins in ([9, 18, 8], [18, 36, 16], [36, 72, 32]):
    trial = {**cfg, "umap": False, "workspace": {**cfg["workspace"], "bins": bins}}
    ws = analyze_dataset("routes", trial)["workspace"]
    print(ws["occupied"], ws["eligible"], f"{ws['coverage']:.2%}")
```

| 体素边长 | 命中 / 参考体素 | 覆盖率 |
|---|---:|---:|
| 25 mm | 219 / 1,296 | 16.90% |
| 12.5 mm | 839 / 10,368 | 8.09% |
| 6.25 mm | 3,174 / 82,944 | 3.83% |

分辨率加倍，体素总数扩大 8 倍。细长轨迹不会同步填满这 8 倍空间。跨版本比较应固定工具点、坐标系、标定、边界、分辨率和掩码，还要控制采样率和示范预算。可按等轨迹数重复抽样并画覆盖增长曲线，以区分增加采集数量与增加新路线的效果。

## 6　把不同长度的演示变成可比较的向量

这里的一行是一条轨迹。直接对每帧做 PCA 只能回答常出现哪些姿态，还会让长演示在聚类中占更大权重。举例来说，同一条路正向走和反向走的位置直方图可以完全相同，按顺序展开的向量却会保留方向差异。

### 6.1 统一进度

对时间严格递增的轨迹计算 $s_t=(t_t-t_0)/(t_{T-1}-t_0)$，再取包含两端的 M=32 个等距进度。连续观测用线性插值。控制指令采用零阶保持，即取该时刻已经生效的最后一条指令。

```python
def align(t, q, u, M=32):
    progress = (t - t[0]) / (t[-1] - t[0])
    grid = np.linspace(0., 1., M)
    Q = np.column_stack([np.interp(grid, progress, col) for col in q.T])
    eps = min(1e-7, .25 * np.diff(progress).min())
    U = u[np.searchsorted(progress, grid + eps, side="right") - 1]
    return Q, U
```

例子中进度为 `[0, .25, 1]`，命令为 `[1, 2, 4]`。采 5 个进度点得到 `[1, 2, 2, 2, 4]`。`eps` 处理 float32 存储的时间戳恰好落在指令边界时的微小偏差，上限为最小采样间隔的四分之一。状态若含类别、开关或四元数，请先替换对应插值方法。默认实现假设连续状态及采样保持型命令。快速脉冲可能在 32 个点中丢失，此时应提高 M 并保留原帧动作分析。

统一进度去掉总时长本身，但保留各阶段占时比例。两次抓取在 20% 和 50% 进度发生，特征仍会相差明显。需要比较与速度变化无关的形状时，可按夹爪闭合、抬升、放置事件分段对齐，再考虑受限动态时间规整。此版只做全局线性时间归一化。

### 6.2 通道标准化和两块特征的权重

令 Q 和 U 分别为形状 `[E,M,Dq]`、`[E,M,Du]` 的数组。每个通道在所有轨迹和所有进度点上共同计算均值与标准差。若逐条独立减均值，不同抓取位置造成的整体偏移就可能消失。动作与状态分别除以 $\sqrt{M D_\text{active}}$，防止通道数更多的一块仅因维数占主导。

```python
def block(A):
    mu, sd = A.mean((0, 1)), A.std((0, 1))
    keep = sd > 1e-10 * np.maximum(1., np.abs(A).max((0, 1)))
    if not keep.any():
        return np.empty((len(A), 0))
    Z = (A[..., keep] - mu[keep]) / sd[keep]
    return Z.reshape(len(A), -1) / np.sqrt(A.shape[1] * keep.sum())

# Q、U 分别由 np.stack 收集每条轨迹对齐后的数组
# X = np.hstack([block(Q), block(U)])
```

每块特征对两条轨迹的平方欧氏距离贡献为该块标准化差值的均方。SO-101 得到 `50 × 384`，合成数据得到 `72 × 256`。输入不含文件编号、主任务、路线真值、总时长和质量分。动作若与位置高度重合，仍可能重复强化同一类运动。低方差噪声通道在标准化后也可能被放大，需先核实传感器语义。

## 7　PCA 与 UMAP 如何配合

### 7.1 PCA 保留主要变化方向

令中心化矩阵为 $X_c=X-\bar X$，奇异值分解为 $X_c=U\Sigma V^\top$，主成分坐标为 $X_cV$。第 j 个方向的解释方差比是 $\sigma_j^2/\sum_i\sigma_i^2$。取累计比例首次达到 95% 的维度 d，使用前 d 维进行距离计算。标准化发生在上一步，[scikit-learn 的 PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) 会逐特征中心化。

```python
from sklearn.decomposition import PCA

def reduce(X, target=.95):
    model = PCA(svd_solver="full")
    scores = model.fit_transform(X)
    ratio = model.explained_variance_ratio_
    d = min(len(ratio), 1 + np.searchsorted(ratio.cumsum(), target))
    return scores[:, :d], scores[:, :2], ratio
```

源码还检查数值秩、单条轨迹和完全相同的轨迹。只有一个主方向时，展示用的第二维补零。若有效轨迹不足两条或完全无差异，基础统计仍可用，投影与聚类返回原因。SO-101 的 PC1 和 PC2 分别解释 44.81% 和 25.24%，合计 70.05%。第 16 维累计才达到 95.07%，因此图上相近的两个点在其余 14 维可能差很远。

### 7.2 UMAP 观察局部邻域

UMAP 在保留的 PCA 空间中为每个点寻找近邻，按局部距离尺度给邻接边赋权，合并为加权邻接图，再优化低维坐标使邻接关系尽量保持。`n_neighbors` 调节观察的邻域尺度，`min_dist` 影响点在低维中能排得多紧。参见 [UMAP 的几何原理](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html) 和 [参数说明](https://umap-learn.readthedocs.io/en/latest/parameters.html)。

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

这里 Z 是保留的 PCA 特征，X 是对齐后的完整标准化向量。邻域可信度比较最终二维图和 X，对被错误拉近的非近邻按原始距离排名惩罚。越接近 1，局部近邻的侵入越少。[该指标](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html) 要求评估邻居数小于样本数的一半。源码对最多 1,500 条轨迹预计算欧氏距离，样本少于 5 条或不同 PCA 向量少于 3 个时跳过 UMAP。

UMAP 图上的空白、岛屿面积或点团间距容易被过度解读。[UMAP 的聚类说明](https://umap-learn.readthedocs.io/en/latest/clustering.html) 讨论了密度失真和人为断裂。即使可信度达到 0.963，也不能把它称作 96.3% 分类正确率。聚类直接读取 Z，关闭 UMAP 不改变簇标签。

## 8　轨迹聚类、代表样本与复核

### 8.1 选择簇数

[K-means](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) 交替执行最近中心分配和更新簇均值，目标是最小化 $\sum_i \lVert z_i-\mu_{c_i}\rVert_2^2$。增加 K 可以持续降低这项误差，因此还需要评估分离程度。

对轨迹 i，令 $a_i$ 为与同簇其他样本的平均距离，$b_i$ 为到其他各簇平均距离的最小值。[轮廓系数](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html) 取 $s_i=(b_i-a_i)/\max(a_i,b_i)$。接近 1 说明同组样本相对紧密，接近 0 提示组间重叠，负值提示邻近另一簇。以下是小数据集的核心循环。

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

默认最多尝试 8 簇，每个候选都要通过最小簇大小 2 的检查。若没有合格候选或最优平均轮廓系数低于 0.2，就合并展示为一组，轮廓系数返回空值。0.2 是项目的探索性默认值，可用 `min_silhouette` 调整。这项规则会抑制单例模式，异常或罕见动作仍需结合 v0.6 审核。K-means 倾向于欧氏空间中较紧凑的簇，对离群点和非球状结构敏感。

源码对超过 1,500 条的候选分组抽样计算轮廓系数，先确保每簇至少两条，再按固定随机顺序补齐。大数据集下各 K 的评估子集可能不同，结果是近似值。拟合本身仍使用全部样本。`diversity.candidates` 记录有效的 K 和分数。为方便展示，最终簇编号按各簇包含的最小 episode 编号排序。

最近中心的真实演示便于直接回放，虚拟均值不一定满足关节限制。`episodes[].distance` 是保留 PCA 坐标中的欧氏距离，不是末端移动的米数。令簇比例为 $p_c$，有效簇数同样用 $\exp(-\sum p_c\ln p_c)$，SO-101 为 2.90，合成数据为 4.00。这个数反映簇的均衡程度，也依赖分组方式。

### 8.2 从 SO-101 的三个簇回到可观测值

在关节页选择 `shoulder_pan.pos`，下表分别取每一条轨迹在指定进度的插值，然后在簇内求中位数。保留原始单位。每行最后一列是距中心最近的轨迹编号。

| 簇 | 数量 | 起点 | 25% | 50% | 75% | 终点 | 时长中位数 | 代表 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 7.1 | 46.9 | 45.0 | 60.1 | 6.5 | 7.40 s | 20 |
| 1 | 21 | 1.0 | −17.3 | 19.6 | 28.5 | 1.0 | 7.17 s | 14 |
| 2 | 18 | 2.2 | −56.4 | −54.3 | 77.2 | 2.5 | 8.72 s | 41 |

起点与终点读数相对接近，早期进度出现较大差异。观察 20、14、41 号轨迹的前半段，重点检查积木起点、动作方向、是否发生抓取重试和演示速度。簇 0 中有 10 条样本是连续编号的 20 至 29，采集批次也可能影响结果。没有场景真值时，只能报告三组数值模式。K=2 和 K=3 的轮廓系数分别约为 0.326 和 0.339，不能据此认定机器人存在三种独立策略。

```python
import json
from pathlib import Path
r = json.loads(Path("so101.distribution.json").read_text())
for c in r["diversity"]["clusters"]:
    print(c["id"], c["representative"], round(c["seconds_p50"], 2),
          [round(row[0], 1) for row in c["state_p50"]])
```

### 8.3 三种验证回答不同问题

[调整兰德指数 ARI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) 比较两次分组对样本对的同簇判断，并校正随机一致性。重排簇编号不影响结果。完全一致为 1，接近 0 表示与随机一致性相近，可能出现负值。

1. **初始化稳定性**。固定特征和最终 K，用另外三个种子各重跑一次 K-means，与原标签比较后取平均。两份报告的 `stability_ari` 都为 1。这项验证没有更改数据或重新采样。
2. **参数敏感性**。`examples/sensitivity.py` 在 16、32、64 个对齐点和 90%、95%、99% 方差门槛上交叉运行。每次都重新选 K。相比默认分组，两个数据集各 9 次 ARI 均为 1。SO-101 轮廓系数范围约 0.317–0.366，合成实验约 0.850–0.894。
3. **独立标注一致性**。合成生成器用近侧、远侧以及两个移动方向组合成 4 种路线，每个任务内部等量出现。路线编号单独写入 `routes/robodatakit/known_modes.json`，分析函数不读取它。`examples/validate_modes.py` 最后按 episode 编号对齐比较，路线 ARI 为 1.000，主任务 ARI 约 −0.026。只能说明这批预设路线可被区分。对未标注的 SO-101，没有路线真值 ARI。

合成实验的任务与结果交叉表如下。每一列都是一种数值模式，每一行都是一种任务。

| 主任务 | 簇 0 | 簇 1 | 簇 2 | 簇 3 |
|---|---:|---:|---:|---:|
| 把积木放入收纳盒 | 10 | 10 | 10 | 10 |
| 将茶包移至托盘 | 6 | 6 | 6 | 6 |
| 把橡皮放进笔盒 | 2 | 2 | 2 | 2 |

如果目标是让三个任务拥有一样多的示范，可优先补采第三项任务，同时在四条路线间均分新增样本。若目标是扩大空间覆盖，先查未覆盖体素是否可达且与任务有关，再规划新的起点、放置点和搬运高度。仅重复原路线未必能增加空间覆盖率。

## 9　配置与工程边界

| 配置 | 默认值 | 作用 |
|---|---:|---|
| `bins` | 24 | 一维直方图格数，边界由观测范围生成 |
| `joint_units`、`action_units` | 原始单位 | 每通道显示标签，不执行换算 |
| `joint_limits`、`action_limits` | 无 | 每通道一对上下界，未知通道写 `null` |
| `saturation_margin` | 0.02 | 两端各占满量程的比例 |
| `workspace` | 空 | 指定 XYZ 或 DH、固定参考网格、可选可达掩码 |
| `length_steps` | 32 | 轨迹重采样点数 |
| `pca_variance` | 0.95 | PCA 累计解释方差门槛 |
| `umap`、`neighbors`、`min_dist` | true、10、0.15 | 投影开关、邻居数和最小距离参数 |
| `k_max`、`min_silhouette` | 8、0.2 | 候选上限与单组回退门槛 |
| `seed`、`tolerance` | 42、0.2 | 随机种子和相邻采样间隔相对容差 |

- **跨版本比较**。当前每次调用会重新拟合标准化、PCA、UMAP 和簇中心。不同报告中的簇 0 可能对应不同轨迹。比较新增数据时，可把来源作为外部标签，先确定共同参考空间。若涉及训练集与验证集，预处理和聚类应只在训练集拟合，再映射验证集以免泄漏。当前 CLI 未提供保存并复用拟合模型的接口。直方图边界也需固定后才能逐格比较。
- **多机器人与多任务**。状态单位、动作定义或通道顺序不同的机器人要分开分析。任务之间差异很大时，应再按任务分组，区分任务间差异和同一任务内的路线差异。`--episode` 可以传入指定样本编号。
- **资源用量**。本版按分片读取数值表，保留有效轨迹数组，再执行完整 SVD 与批量 K-means。适合个人探索与中小数据集。需要百万级轨迹时，考虑流式直方图、分位数摘要、IncrementalPCA、MiniBatchKMeans 与分层样本投影。不能把当前实现当成常数内存的流式分析器。
- **适用范围**。当前统计描述任务标签、状态、控制和位置。相机视角、背景、光照、物体外观、末端朝向、抓取成败和策略泛化能力仍需单独证据。尽量保留每条代表演示和原始数据出处。

## 10　验证命令

```bash
python -m pip install -c reference/analysis-py312.txt ".[analysis,clean]"
python -m unittest discover -s tests
```

可选的浏览器测试使用 Playwright。若已有 Chrome，可通过 `--chrome` 提供可执行文件路径并省略 Chromium 下载。

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_distribution.py routes.html so101.distribution.html
```

测试检查多任务比例、单步差分边界、退化输入、float32 指令取样、限位分母、DH 工具偏移、空间越界与掩码、重复访问去重、稀有簇抽样、合成标签隔离、报告写入及 CLI。不同平台的线性代数库与随机优化可能引起坐标翻转或轻微数值偏差。建议优先比较邻域、分组、计数和解释方差，保留参数与固定数据版本。
