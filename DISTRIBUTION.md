# RoboDataKit v0.7 · 用数据分布决定下一批示教采什么

在合成实验中，同一台机械臂完成了 72 次拾放。按任务分，有 40 次放积木、24 次移茶包、8 次放橡皮。按运动路线分，四组却各有 18 次。如果只能再采 16 次，哪一类最值得补？

[上一章](QUALITY.md)用质量分回答了单条示教有哪些风险。即使逐条合格，一批数据也可能集中在某几个任务或某段空间。这组示教恰好能分开考察任务和路线。我们再用 SO-101 机械臂的 50 次真实拾放做对照，看看同一个任务里能观察到多少种运动。分析分三个尺度。

| 尺度 | 每个样本是什么 | 适合回答的问题 |
|---|---|---|
| 帧 | 一次状态观测及对应动作 | 训练看到哪些数值，哪些指令经常贴近限位 |
| 轨迹 | 一次完整演示 | 演示有多长，动作顺序和形状有几种常见组合 |
| 空间 | 固定坐标系中的一个三维网格单元（体素） | 末端采样点去过哪些位置，哪些区域仍为空 |

这三个尺度对应不同的计数单位。例如夹爪在同一位置停留一秒，频率为每秒 20 帧的记录会多出 20 帧，路线数和覆盖的格子数却可能都不变。报告保留每条示教的编号，便于从总体统计回到[同步回放](REPLAY.md)核对具体动作。

## 1. 生成两份可复查的报告

在项目根目录创建 Python 3.12 环境。先生成上面的 72 次合成拾放，计算分布并核对程序能否从运动中分出四种路线。最后一条命令会改变分析参数，检验分组是否稳定。首次计算可能需要等待数值库编译。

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

打开 `routes.html`，先在同一张散点图上切换主任务和聚类两种着色方式。每个点代表一条示教。主任务取帧数最多的任务，聚类则把运动相近的示教归为一组，称为“簇”。点击某个簇可以定位到最接近该簇中心的一条真实轨迹。点“查看路径”观察末端在三个坐标平面上的投影。第 7 节会说明如何把整条演示画成一个点。

接着分析 [SO-101 公开拾放数据](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。这一组只有一个任务，观察重点转向任务内部的运动差异。分析只读取数值表。如果已经下载过完整版，请跳过下载，把下面的 `so101-numeric` 换成已有数据的目录名。

```bash
sh examples/fetch_so101.sh so101-numeric
robodatakit analyze so101-numeric --config examples/distribution_so101.json \
  --html so101.distribution.html --json so101.distribution.json
python examples/sensitivity.py so101-numeric examples/distribution_so101.json
```

报告路径应位于数据集外并使用新文件名。`--episode 20 --episode 14 --episode 41` 只对指定子集重新计算全部指标。要查看一条轨迹在全组中的位置，直接打开原报告。`--no-umap` 可以跳过非线性投影，保留线性投影、聚类和空间覆盖统计。

如果需要把这些结果传给其他程序，Python 接口与命令行返回相同的报告结构。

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

## 2. 一条示教从哪里开始，到哪里结束？

数据表用 `episode` 表示一次连续示教。两次拾放之间，机械臂通常会回到起始位置。若把这段复位也计入动作变化，分布中就会多出一次虚假的跳变。[LeRobot v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) 允许多条轨迹写入同一个文件，因此程序先读取每条轨迹的分片、全局起止索引和长度，再按轨迹编号 `episode_index` 分组检查。分片中数据行顺序错误可能影响整组轨迹。

一条轨迹有 `T` 帧，每帧包含 `Dq` 个状态读数和 `Du` 个动作分量。程序保留时间 `t[T]`、状态 `q[T,Dq]`、动作 `u[T,Du]` 和各任务的帧数。记采样频率为 `fps`，时间必须严格递增。相邻间隔和 `1/fps` 的差默认最多为标称间隔的 20% 加 1 微秒。

出现时间跳变、缺帧、重复索引、非有限值或不足两帧时，程序排除整条轨迹，将原因写入 `excluded`。清单损坏、任务词表冲突或没有有效轨迹时停止。命令行执行成功返回 `0`，有排除项时写出报告并返回 `1`，无法完成时返回 `2`。

任务、关节和空间统计使用所有有效原始帧。只有构建等长轨迹向量时才重采样。如果需要衡量清洗后的分布，请对 [v0.5 导出目录](CLEAN.md)运行上述命令，并通过来源表 `lineage.parquet` 核对哪些裁剪片段属于同一次原始示教。质量分留给后续筛选阶段使用。

## 3. 任务频次如何受轨迹长度影响

假设有两条轨迹。第一条含任务 A 和 B 各一帧，第二条的八帧全是 B。若随机抽一帧，抽到 A 的概率是 10%。若先等概率选一条轨迹，再从中抽一帧，概率就变成 25%。

把这个例子推广到 $E$ 条轨迹。第 $e$ 条含 $T_e$ 帧，其中任务 $j$ 占 $n_{ej}$ 帧。两种抽样方式分别对应

$$
p_j^{frame}=\frac{\sum_e n_{ej}}{\sum_e T_e},\qquad
p_j^{episode}=\frac1E\sum_e\frac{n_{ej}}{T_e}.
$$

左式给每帧相同的权重，右式给每条轨迹一票，按任务帧数分票。另一个常用指标是含有该任务的轨迹比例。上例中一半的轨迹包含 A。每条轨迹可以包含多个任务，因此这一比例跨任务求和可能超过 100%。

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

**轨迹究竟有多长？** 对一条等间隔记录的 T 帧序列，首尾跨度是 $(T-1)/fps$。按每帧展示一个周期计算，播放长度是 $T/fps$。报告用实际首尾时间差 `t[-1] - t[0]`，并单独统计帧数。下文用 P05、P50、P95 分别表示第 5、50、95 百分位数。SO-101 的 P50 为 230.5 帧，这是中间两条记录帧数的平均数，对应的首尾跨度中位数为 7.65 秒。

```python
def describe(x):
    x = np.asarray(x, dtype=float)
    counts, edges = np.histogram(x, bins=24)
    return np.percentile(x, [5, 50, 95]), x.mean(), x.std(ddof=0), counts, edges
```

按帧数据取样时，长演示有更高权重。若训练使用不补齐的 L 帧窗口，一条轨迹只产生 $\max(T-L+1,0)$ 个候选起点。要预测真实训练曝光量，还要使用训练器的补齐、采样和任务重加权规则。

## 4. 同样的任务用了哪些关节和动作？

任务相同，手臂的转动方向和夹爪动作仍可能不同。`observation.state` 记录传感器观测，`action` 记录控制指令。先核对每个通道的名称、顺序、单位和含义。合成实验的指令给出两帧后的绝对目标，末尾保持终点，第四通道是夹爪开度比例。下文按指令发出的时刻统计动作。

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

每条轨迹单独做差分，所以总步数等于有效帧数减有效轨迹数。单步变化量保留原单位，除以对应的时间差才得到速度。旋转关节若跨越 ±π，应先按角度定义消除回绕。夹爪等线性读数则保留原值。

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

两列完全线性相关的非常数指令只有一个变化方向，有效秩为 1。SO-101 六个动作通道的有效秩约 3.28，说明变化主要集中在少数线性方向。要确认这些变化带动机械臂到达了哪些位置，还需把关节读数换算为末端坐标。

## 5. 末端到过工作空间中的哪些位置？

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

若只有关节读数，可以根据各连杆的几何关系逐段推算工具点的位置，这一步称为正向运动学。这里采用[标准 Denavit–Hartenberg（DH）约定](https://petercorke.github.io/robotics-toolbox-python/arm_dh.html)，为每个转动关节指定零位、转动方向和比例。角度以弧度计，长度以米计。

$$
\theta_i=s_i q_{a_i}+b_i,\qquad
A_i=R_z(\theta_i)T_z(d_i)T_x(a)R_x(\alpha_i),\qquad
p=(A_1\cdots A_m)[t_x,t_y,t_z,1]^\top.
$$

这里 $a_i$ 是通道索引 `axis`，$a$ 是当前连杆的长度。$R$ 表示旋转，$T$ 表示平移，下标给出相应坐标轴。$d_i$ 为连杆偏距，$\alpha_i$ 为连杆扭角。`tool` 给出工具点相对最后一个连杆坐标系的三维平移。下列矩阵适用于采用标准 DH 参数的串联转动关节。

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

把工作空间切成规则的小立方体或长方体，每一格称为一个体素。给定固定参考盒的下界 $l$、上界 $h$ 及各轴格数 $b$，盒内点的索引为 $\lfloor (p-l)/(h-l)\odot b\rfloor$。乘除都按坐标逐项计算。各格左闭右开，最外层上界落到最后一格。先判越界，再处理上界，防止把盒外位置堆到边界体素。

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

设第 $e$ 条轨迹访问的格子集合为 $V_e$，有效格子集合为 $M$。覆盖率 $C=|(\cup_e V_e)\cap M|/|M|$，即所有轨迹访问过的有效格子数除以有效格子总数。默认 $M$ 包含参考盒的全部格子。也可以用独立标定的可达区域限定分母，将格子索引写入 `mask`，如 `[[0,0,0],[0,0,1]]`，列表必须非空、无重复且在网格内。

合成示例中参考盒分成 $9\times18\times8=1296$ 格，所有路线共访问 219 格。所以 16.90% 衡量的是参考盒占用率。要测量可达区域内的覆盖率，需要先固定可达区域掩码，再统计其中的命中数。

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

## 6. 如何保留路线的方向和动作顺序？

同一路线正向走和反向走，访问的体素集合可能完全相同。要区分这两次运动，可以按进度依次记录关节与指令，把整段轨迹展开成一个向量。这样每条轨迹在后续分析中只占一行，较长的示教也只贡献一个样本。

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

## 7. 如何把一条轨迹画成一个点？

### 7.1 用主成分分析保留主要变化方向

50 条 SO-101 轨迹各有 384 个特征。主成分分析（Principal Component Analysis，PCA）寻找一组相互垂直的方向，按各方向承载的变化量排序。前两个方向可以用来画图，后续方向则可能对区分相似轨迹很重要。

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

源码还检查数值秩、单条轨迹和完全相同的轨迹。只有一个主方向时，展示用的第二维补零。若有效轨迹不足两条或完全无差异，基础统计仍可用，投影与聚类返回原因。SO-101 的第一、第二主成分分别解释 44.81% 和 25.24%，合计 70.05%。第 16 维累计才达到 95.07%，因此图上相近的两个点在其余 14 维可能差很远。

### 7.2 用非线性投影观察局部邻域

如果关心的是一条示教与哪些示教相似，还可以用统一流形近似与投影（Uniform Manifold Approximation and Projection，UMAP）把保留的多个主成分映射到平面，尽量让原本接近的样本仍然相邻。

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

SO-101 的邻域可信度为 0.963，说明许多在图上靠近的轨迹在原始特征中也彼此接近。要判断是否确实存在不同运动模式，仍应在保留的主成分坐标 Z 上聚类。[二维投影可能扭曲密度和点团间距](https://umap-learn.readthedocs.io/en/latest/clustering.html)，因此本项目的聚类独立于 UMAP，关掉投影也会得到同样的簇标签。

## 8. 聚类找到的是任务还是路线？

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

最近中心的真实演示便于直接回放，虚拟均值不一定满足关节限制。`episodes[].distance` 衡量轨迹在保留的 PCA 坐标中离簇中心有多远，单位由标准化后的特征决定。令簇比例为 $p_c$，有效簇数同样用 $\exp(-\sum p_c\ln p_c)$，SO-101 为 2.90，合成数据为 4.00。这个数反映簇的均衡程度，也依赖分组方式。

### 8.2 从 SO-101 的三个簇回到可观测值

在关节页选择 `shoulder_pan.pos`，下表分别取每一条轨迹在指定进度的插值，然后在簇内求中位数。保留原始单位。每行最后一列是距中心最近的轨迹编号。

| 簇 | 数量 | 起点 | 25% | 50% | 75% | 终点 | 时长中位数 | 代表 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 7.1 | 46.9 | 45.0 | 60.1 | 6.5 | 7.40 s | 20 |
| 1 | 21 | 1.0 | −17.3 | 19.6 | 28.5 | 1.0 | 7.17 s | 14 |
| 2 | 18 | 2.2 | −56.4 | −54.3 | 77.2 | 2.5 | 8.72 s | 41 |

三组起点与终点读数接近，在四分之一进度处却分别为 46.9、−17.3 和 −56.4。回放 20、14、41 号轨迹的前半段，可以据此核对积木起点、运动方向和抓取重试。簇 0 里有 10 条样本来自连续编号 20 至 29，也值得对照采集批次。

分成两组和三组的平均轮廓系数分别约为 0.326 和 0.339，差距很小。要知道算法分出的组是否对应有意义的路线，可以在路线标签已知的合成实验上做一次独立检验。

```python
import json
from pathlib import Path
r = json.loads(Path("so101.distribution.json").read_text())
for c in r["diversity"]["clusters"]:
    print(c["id"], c["representative"], round(c["seconds_p50"], 2),
          [round(row[0], 1) for row in c["state_p50"]])
```

### 8.3 三种验证回答不同问题

[调整兰德指数（Adjusted Rand Index，ARI）](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) 比较两次分组对样本对的同簇判断，并校正随机一致性。重排簇编号不影响结果。完全一致为 1，接近 0 表示与随机一致性相近，可能出现负值。

1. **初始化稳定性**。固定特征和最终 K，用另外三个种子各重跑一次 K-means，与原标签比较后取平均。两份报告的 `stability_ari` 都为 1。这项验证没有更改数据或重新采样。
2. **参数敏感性**。`examples/sensitivity.py` 在 16、32、64 个对齐点和 90%、95%、99% 方差门槛上交叉运行。每次都重新选 K。相比默认分组，两个数据集各 9 次 ARI 均为 1。SO-101 轮廓系数范围约 0.317–0.366，合成实验约 0.850–0.894。
3. **独立标注一致性**。合成生成器用近侧、远侧以及两个移动方向组合成 4 种路线，每个任务内部等量出现。路线编号单独写入 `routes/robodatakit/known_modes.json`，分析函数不读取它。`examples/validate_modes.py` 最后按 episode 编号对齐比较，路线 ARI 为 1.000，主任务 ARI 约 −0.026。这组数值表明，四个簇与预设路线完全对应，和主任务标签的对应程度则接近随机水平。对未标注的 SO-101，适合用前两种方法检查分组稳定性。

合成实验的任务与结果交叉表如下。每一列都是一种数值模式，每一行都是一种任务。

| 主任务 | 簇 0 | 簇 1 | 簇 2 | 簇 3 |
|---|---:|---:|---:|---:|
| 把积木放入收纳盒 | 10 | 10 | 10 | 10 |
| 将茶包移至托盘 | 6 | 6 | 6 | 6 |
| 把橡皮放进笔盒 | 2 | 2 | 2 | 2 |

### 8.4 两份报告的结果对照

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

两个实验的机器人和任务设计各不相同。合成示教的路线变化集中在两个方向，SO-101 则需要 16 个方向才能保留相近比例的变化。比较新旧两批示教时，要先统一特征和坐标参照。

## 9. 如何比较两批数据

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

- **跨版本比较**。当前每次调用会重新拟合标准化、PCA、UMAP 和簇中心。不同报告中的簇 0 可能对应不同轨迹。比较新增数据时，可把来源作为外部标签，先确定共同参考空间。若涉及训练集与验证集，预处理和聚类应只在训练集拟合，再映射验证集以免泄漏。要逐格比较直方图，需要固定分箱边界。若要复用同一组拟合参数，可在分析脚本中保存模型。
- **多机器人与多任务**。状态单位、动作定义或通道顺序不同的机器人要分开分析。任务之间差异很大时，应再按任务分组，区分任务间差异和同一任务内的路线差异。`--episode` 可以传入指定样本编号。
- **资源用量**。分析器按分片读取数值表，保留所有有效轨迹，再做完整奇异值分解与批量 K-means。内存占用随帧数增加。扩大到百万条轨迹时，可考虑流式直方图、分位数摘要、增量主成分分析、小批量聚类和分层抽样投影。
- **回到画面核对**。用代表轨迹编号抽查相机视角、物体外观、背景、光照和抓取成败，确认数值模式与任务场景之间的关系。

### 实现位置

| 文件 | 分析步骤 |
|---|---|
| `robodatakit/distribution.py` | 配置、校验、组织 episode、调用各模块 |
| `robodatakit/quality_data.py` | 复用 v0.6 的分片读取、索引和帧检查 |
| `robodatakit/distribution_stats.py` | 任务计数、分位数、直方图、近限位比例、动作相关矩阵 |
| `robodatakit/workspace.py` | 位置来源、标准 DH 正向运动学、体素去重、掩码 |
| `robodatakit/diversity.py` | 对齐、标准化、PCA、UMAP、K-means 与诊断 |
| `robodatakit/reports.py`、`distribution.html` | 安全嵌入 JSON，离线绘图和联动 |
| `examples/make_distribution_demo.py` | 可复现的合成逆运动学、不同抓取路线 |
| `examples/validate_modes.py`、`sensitivity.py` | 外部标签验证、参数敏感性实验 |

## 10. 复核分析结果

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

测试覆盖任务比例、差分边界、退化输入、指令取样、近限位分母、末端位置、体素去重、稀有簇抽样、合成标签隔离及报告写入。跨平台核对结果时，优先比较邻域、分组、计数和解释方差。线性代数库与随机优化可能导致图轴翻转或坐标略有差异。

## 11. 下一批数据采什么？

回到开头的 16 个采集名额。如果目标是补足样本最少的任务，可把 16 次都用于放橡皮，在四种路线中各采 4 次。三个任务将从 40、24、8 次变为 40、24、24 次，四种路线仍各有 22 次。若目标是扩大空间覆盖，应优先选择任务相关且可达的空白位置，调整起点、放置点和搬运高度。

采集预算决定还能增加哪些示教。反过来，训练预算有限时，已有的示教该保留哪些？[v0.8 训练子集构建](CURATION.md)在这 72 条轨迹中加入复制、近重复与异常样本，用相同的 16 条训练预算比较六种选择方法。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
