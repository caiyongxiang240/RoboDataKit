# RoboDataKit v0.9 · 模仿学习中，怎样衡量示教的价值？

一台机器人要在平面上移动到目标点，停稳才算成功。为研究这个任务，我们独立生成 80 条到达目标的示教，沿用[上一章的分组方法](CURATION.md)，留出 16 条用于验证，剩下 64 条作为训练候选。如果只能选 8 条来训练，怎样选才能让机器人在更远的目标前也停得住？

一种做法是随机抽取。另一种做法是每次挑出离已选集合最远的轨迹，让 8 条示教尽量覆盖不同的运动方式。这就是本章使用的 K-Center 贪心选样。把目标移到训练区域以外后，用这种方法选出的 8 条示教训练三次，模型平均成功率为 **90.63%**。随机抽取 10 组，每组各训练三次，平均成功率为 **81.82%**，其中两组超过了 K-Center。要解释这组差异，得分清换一批示教和用同一批示教重新训练分别带来多少波动。

衡量效果也有两种方式。把专家走过的路径交给模型，逐帧比较它和专家发出的指令，得到**离线误差**。让模型自己发指令，观察运动结果，再决定下一步，形成**闭环**。在二维到达任务中可以同时测量两者。对于 SO-101 机械臂的真实抓放记录，我们用前一种方法比较各模型对关节指令的预测。

## 1. 用八条示教训练一个模型

在仓库根目录打开 Bash 或 zsh。参考环境使用 Python 3.12、PyTorch 2.8.0、NumPy 1.26.4，处理器按单线程运行。安装依赖后，下面的实验可以离线完成。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/training-py312.txt ".[train,curate,dev]"
python -m pip check
python examples/make_reach_demo.py lab09
robodatakit train lab09/subsets --config examples/train_reach.json --output runs/first
```

打开 `runs/first/report.html`。在「训练对比」中，先看每个决策时刻预测的第一条指令与专家相差多少，再看模型控制下的两条路径。路径图各展示一组测试的第一个场景，成功率和平均终点距离则覆盖该组全部场景。「单次分析」按预测步数和动作轴拆解误差，并列出轨迹编号。

本次训练固定选用 K-Center 的 8 条示教。为了让同一组数据可以反复比较，请把每次运行的结果放进数据集以外的新目录。

| 文件 | 如何使用 |
|---|---|
| `history.jsonl` | 训练时逐行追加评估结果，可跟踪误差变化 |
| `latest.pt` | 保存恢复训练所需的检查点，先写临时文件再替换上一个完整版本 |
| `report.json`、`report.html` | 分别用于程序分析与浏览器阅读。复评只生成这两份报告 |

### 用同一批场景做对照

一条路径可以说明机器人怎样错过目标。要判断失败与选样方法还是训练过程有关，需要固定其中一个因素，单独改变另一个。下面的三条命令依次比较模型、比较示教数量和选样方法、测量随机抽样的波动。

```bash
robodatakit benchmark lab09/subsets --plan examples/bench_reach.json --output runs/Reach
robodatakit benchmark lab09/subsets --plan examples/bench_budget.json --output runs/Budget
python examples/random_sensitivity.py lab09/subsets > random_sensitivity.json
```

另一组实验比较真实机械臂记录上的动作预测。这里直接使用[筛选教程](CURATION.md)生成的 `curated-so101`，其中的 `curation.json` 记录了训练和验证数据的来源。第二条命令给出一个便于比较的基准，假定接下来六步都保持当前关节位置。

```bash
robodatakit benchmark curated-so101 --plan examples/bench_so101.json --output runs/SO101
python examples/copy_state_baseline.py curated-so101 --horizon 6
```

三份训练计划 `bench_reach.json`、`bench_budget.json` 和 `bench_so101.json` 分别运行 12、36、12 次。随机抽样实验另取 10 组示教，每组用三个训练随机种子重复训练。种子决定一次运行中的随机序列，控制它就能重复相同的抽样或初始化。抽样种子 101 对应主实验中的随机组，两份报告共享这组样本。脚本保留各组的来源编号与分数，退出时清理临时权重。

### 从报告定位实现

下面按一条示教从进入程序到产生评估结果的顺序列出入口。

| 文件 | 应先读的函数 | 职责 |
|---|---|---|
| `robodatakit/offline.py` | `_load` | 校验两个物理分区、帧级来源、机器人和数值重复 |
| `robodatakit/training_data.py` | `load_data`、`subset`、`fit_stats` | 读取 v0.8 子集，确定本轮训练轨迹编号，拟合标准化参数 |
| 同上 | `Windows.indices`、`SequenceReplay.draw` | 以决策帧为锚点，返回历史观测、未来动作和有效掩码 |
| `robodatakit/bc_models.py` | `build_model`、各模型的 `_loss` 和 `_predict` | 用同一接口比较四种预测专家动作的模型 |
| `robodatakit/training.py` | `_one`、`benchmark`、`_load` | 优化器、配对实验、保存和恢复训练 |
| `robodatakit/training_eval.py` | `offline_metrics`、`ChunkPolicy`、`rollout` | 原单位误差、在线策略接口和闭环入口 |
| `robodatakit/reach.py` | `demonstrations`、`step_reach`、`evaluate_reach` | 专家示教、二维动力学和两组新场景 |
| `robodatakit/training.html` | `renderOverview`、`renderSummary` | 查看曲线、分组均值和样本标准差 |
| `examples/` | `train_reach.json`、`bench_*.json` | 复现实验的明确配置 |

## 2. 怎样防止未入选的示教影响训练？

先确定轨迹边界。[LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) 把多条轨迹写进同一个 Parquet 分片，训练器依据来源记录恢复每条轨迹。对于自己的数据，先用 [`robodatakit curate`](CURATION.md) 生成训练和验证两个分区。二维示例已自动完成这一步。

```text
lab09/
├── raw/                         80 条专家示教
└── subsets/                     训练命令传入此目录
    ├── curation.json            分区、评分、方法顺序和固定动作尺度
    ├── train/                   64 条，共 2,048 帧
    │   ├── meta/
    │   ├── data/
    │   └── robodatakit/lineage.parquet
    └── validation/              16 条，共 512 帧，目录结构同上
```

训练和验证目录都可能含有 `episode_index=0`。这个编号只在各自的目录中有效。读取器先把每帧映射回原始轨迹编号，再检查共同祖先、采集组、时间轴、机器人类型、帧率、通道定义和分区声明。

即使一条轨迹换了编号和时间戳，整段关节读数与动作也可能完全相同。读取器为两侧的数值序列重新计算内容指纹，发现整段复制就停止训练。对于局部重叠或非常相似的轨迹，[筛选阶段的分组](CURATION.md)负责把它们留在同一侧。

### 固定候选池，再按预算选样

| 配置 | 如何从已导出的 `train/` 中选样 |
|---|---|
| `method=full` | 使用全部已导出的训练轨迹。二维实验有 64 条，SO-101 有 10 条 |
| `method=random` | 用 `selection_seed` 生成一次排列，取前 N 条 |
| 其他方法 | 读取 `curation.json` 中相应的 `methods[].ids`，取前 N 条 |

比较多个方法时先导出完整的去重候选池，避免某个方法需要的轨迹缺失。确定集合后，程序按来源编号排序。这样，两种选择顺序只要产生相同的集合，训练器就能按相同的次序读取它。

### 每个预算单独拟合标准化

给定本次选中的训练数据，对于每个状态轴和动作轴独立计算总体均值与总体标准差。标准差小于 `1e-7` 时改用 1。

$$
z_{td}=(x_{td}-\mu_{d,\mathrm{train}})/\sigma_{d,\mathrm{train}}.
$$

如果先用 64 条示教计算均值，剩余 56 条的信息已经进入了 8 条示教的实验。为此，程序先选样，再对入选的每个真实帧统计一次，最后才把相邻帧切成重叠的时间窗口。这个顺序还避免了中间帧和重复填充的起始帧得到更大权重。验证和推理沿用同一组统计量。

以下代码为每个决策点取 4 帧历史、6 步动作，再随机抽取 64 个决策点组成一批。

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

本例应得到来源编号 `[0, 5, 31, 35, 46, 55, 57, 59]`、256 个训练起点和 512 个验证起点。

## 3. 怎样把一条示教变成训练样本？

用专家的动作作为监督信号来学习控制策略，称为**行为克隆**。在决策时刻 t，机器人先获得观测 `q_t`，再下发指令 `u_t`。如果硬件在动作执行后才把指令写入记录，应先按控制时钟恢复这一对应关系。

对长度为 L 的轨迹，输入是截至 t 的 T 帧历史，目标是从 t 开始的 H 个动作，合称一个**动作块**。用掩码 m 标出轨迹中确实存在的动作，偏移 h 从零开始。

$$
X_t=[q_{t-T+1},\ldots,q_t], \qquad
Y_t=[u_t,\ldots,u_{t+H-1}], \qquad
m_{t,h}=\mathbf 1[t+h<L].
$$

以 L=5、T=4、H=6 为例，历史不足时重复首帧。`—` 表示无标签，模型损失不会统计该位置。

| 决策点 | 输入状态编号 | 目标动作编号 | 有效掩码 |
|---|---|---|---|
| 0 | 0, 0, 0, 0 | 0, 1, 2, 3, 4, — | 111110 |
| 2 | 0, 0, 1, 2 | 2, 3, 4, —, —, — | 111000 |
| 4 | 1, 2, 3, 4 | 4, —, —, —, —, — | 100000 |

实现先把数值帧连续拼接，另存每条轨迹起点和长度。索引先在局部坐标中裁到合法范围，再加轨迹起点。无效动作在归一化空间填零。即使训练数据恰好分到同一个分片，下一条轨迹的首帧也不会被读入。

```python
import torch

def local_indices(t, length, first, history, horizon):
    # t、length、first 均为 [B, 1] 的局部时刻、轨迹长度、全局起点
    past = (t + torch.arange(1 - history, 1)).clamp_min(0)
    future = t + torch.arange(horizon)
    valid = future < length
    return first + past, first + torch.minimum(future, length - 1), valid
```

**为什么每次预测六条指令，却只执行一条？** 预测一段动作，让模型学习变化趋势。执行第一条指令后立即重新观测，模型就能根据实际位置修正下一步。报告因此分开记录首步误差和整块误差。

### 哪些决策点更常进入训练？

序列回放器从已有示教中抽取决策点。它决定哪些状态更常进入一批训练样本，所有模型都可以共用同一个回放器。

| `replay` | 抽样机制 | 适用场景 |
|---|---|---|
| `frame` | 从所有真实帧均匀有放回抽样 | 希望每个时间点权重相等 |
| `episode` | 均匀选轨迹，再均匀选其帧 | 长短差异大，希望每条示教同权 |
| `shuffle` | 一轮遍历所有帧，耗尽后重新打乱 | 需要检查每轮样本覆盖率 |

两条长度为 10 和 90 的示教，用 `frame` 抽到第一条的概率为 10%，用 `episode` 是 50%。训练采样方式可换，验证固定遍历所有真实起点。

## 4. 四个可替换的 PyTorch 模型

先固定输入输出的含义。B 是批量大小，T 是历史长度，H 是预测长度，Dq 和 Da 分别是状态与动作的维数。模型读取 `[B,T,Dq]` 的历史，调用 `predict(obs)` 得到 `[B,H,Da]` 的标准化动作。训练时 `loss(obs, actions, valid)` 还接收专家动作和掩码，返回能反向传播的标量。新增模型可继承 `ChunkModel`，在 `build_model` 和配置检查中登记名称。

### 直接预测动作的两种网络

多层感知机（MLP）把历史展平，依次通过两层各含 64 个单元的隐藏层，用高斯误差线性单元（GELU）提供非线性，最后输出 `H×Da` 个标量。

Transformer 保留时间顺序。它把每帧投影到 32 维，加入可学习的位置编码，用一层四头自注意力汇总历史，再从最后一个观测位置预测整个动作块。所有输入都来自决策时刻及以前，所以历史中的各帧可以互相参考。

两者都最小化有效位置上的均方误差（MSE）。

$$
\mathcal{L}_{\mathrm{MSE}}=
\frac{\sum_{b,h,d} m_{b,h}(\hat y_{b,h,d}-y_{b,h,d})^2}
{D_a\sum_{b,h}m_{b,h}}.
$$

若两行样本分别有 6、2 个有效时刻，每步有 2 轴，分母是 16。直接对含零填充的整块求平均会把 24 个位置算入分母，缩小短轨迹的损失。

### 怎样表示同一状态下的不同动作选择？

[动作分块 Transformer（ACT）](https://arxiv.org/abs/2304.13705) 用一个潜变量表示示教之间的差异。这里用条件变分自编码器实现这一思路。训练时，一个小型 MLP 根据历史、填充后的专家动作和掩码估计潜变量的分布。掩码帮助它区分真实的零指令和缺失标签。

令均值为 μ，对数方差为 ℓ。训练时从该分布采样 z。损失的第一项是有效动作的平均绝对误差（MAE），第二项约束潜变量分布接近标准正态分布。

$$
z=\mu+\exp(\ell/2)\epsilon,\quad
\epsilon\sim\mathcal N(0,I),\qquad
\mathcal L=\operatorname{MAE}_{m}+
\frac{\beta}{2B}\sum_{b,j}\left(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}\right).
$$

这里使用 8 维潜变量（`latent_dim=8`），第二项的权重 β 为 0.01（`kl_weight=0.01`）。一层 Transformer 解码器为每个预测时距设置一个可学习的查询，从状态序列和潜变量中读取信息。执行时，策略只需历史观测，潜变量取先验均值 `z=0`。

### 从噪声逐步生成动作

[条件扩散策略](https://arxiv.org/abs/2303.04137)把历史观测当作已知条件，从随机噪声逐步生成动作块。训练时，从 1 到 K 均匀抽取一个时间步 k，默认 K=8。对标准化的专家动作块 x₀ 加入高斯噪声 ε，得到 xₖ。网络按 [v 参数化](https://arxiv.org/abs/2202.00512) 学习下面的组合量 vₖ。

$$
\alpha_k=\cos(\pi k/2K),\quad \sigma_k=\sin(\pi k/2K),\quad
x_k=\alpha_k x_0+\sigma_k\epsilon,\quad
v_k=\alpha_k\epsilon-\sigma_k x_0.
$$

MLP 读取状态历史、带噪动作和时间步的向量表示，在有效位置上最小化 v 的均方误差。推理从高斯噪声开始，用[去噪扩散隐式模型（DDIM）](https://arxiv.org/abs/2010.02502)的确定性更新逐步恢复动作。

$$
\hat x_0=\alpha_kx_k-\sigma_k\hat v,\quad
\hat\epsilon=\sigma_kx_k+\alpha_k\hat v,\quad
x_{k-1}=\alpha_{k-1}\hat x_0+\sigma_{k-1}\hat\epsilon .
$$

即使最后一层的 α 接近零，这个变换也可以直接计算。反向过程只在起点抽取一次随机噪声。评估固定随机种子，每个决策点采样一个动作块。

四种模型的优化目标不同。训练损失描述各自的收敛过程，横向比较则统一使用验证集上的指令误差和相同场景中的闭环成功率。

## 5. 怎样从中断的位置继续训练？

下面的最小循环承接第 2 节的 `train`、`val`、`stats`、`replay`，可在同一 Python 会话运行。把 `mlp` 改成 `transformer`、`act` 或 `diffusion` 即可切换模型。正式版本的 `_one` 还负责校验配置、记录日志、保存状态和调度评估。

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

这个演示的回放器在第 2 节已抽过一个批次。如需逐点对齐命令行，在循环前重新创建 `SequenceReplay(train, "episode", 43)`。训练损失来自这次更新前的一个批次，验证结果使用更新后的参数。默认记录第 1 步、每 50 步和末步。报告使用固定步数的最后一个检查点，避免用验证集反复挑最优轮次。

### 续训与复评命令

```bash
robodatakit train lab09/subsets --config examples/train_reach.json \
  --steps 200 --output runs/partial
robodatakit train lab09/subsets --resume runs/partial/latest.pt \
  --steps 600 --output runs/resumed
robodatakit evaluate lab09/subsets --checkpoint runs/resumed/latest.pt \
  --output runs/recheck
```

`--steps 600` 表示总共 600 次更新，200 步检查点之后还运行 400 步。续训从原配置出发，仅允许修改总步数且必须超过已完成步数。如果中断时的总步数恰好不在日志记录点上，程序会额外记录末步。续训会移除那一个临时评估点，以便和连续运行的曲线对齐。

[PyTorch 的检查点指南](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) 介绍了模型与优化器状态。这里再保存以下信息。

| 保存内容 | 遗漏后会发生什么 |
|---|---|
| `model`、`optimizer`、`step` | AdamW 的动量和方差估计重置 |
| `rng` | ACT 重参数化噪声和扩散噪声改变 |
| `replay.rng`、`order`、`cursor` | 下一批数据顺序不同，打乱模式最明显 |
| `stats`、`config`、`train_ids`、`validation_ids` | 新运行可能换用另一套尺度或轨迹 |
| `digest` | 原目录的状态、动作、时间或特征被改动却未察觉 |
| `trace` | 无法还原中断前的训练曲线 |

评估使用独立的随机序列，结束后恢复训练状态。回归测试让扩散模型按打乱顺序抽取样本，比较连续训练 7 步与先训练 4 步再续到 7 步的结果。在同一处理器和软件环境下，测试逐项比对权重、回放状态、训练曲线和指标。读取器用 `weights_only=True` 加载检查点，请选择来源可信的文件。

### 在 Python 中直接调用已训练策略

```python
import numpy as np
from robodatakit.training import load_policy
from robodatakit.reach import evaluate_reach

policy = load_policy("lab09/subsets", "runs/first/latest.pt")
state = np.array([[0, 0, 0, 0, 0.40, -0.25]], dtype=np.float32)
history = np.repeat(state[:, None, :], policy.history, axis=1)
chunk = policy.predict_chunk(history)
print(chunk.shape, chunk[0, 0])  # (1, 6, 2)，已还原为原单位
policy.reset()
print(policy(history))           # (1, 2)，只取第一步
policy.reset()
print(evaluate_reach(policy, history=policy.history)["shifted"]["rate"])
```

每条新轨迹开始时调用一次 `policy.reset()`，把策略的随机序列重置到起点。这样，各次试验可以使用相同的起始噪声，轨迹内部则每一步都能抽取新的噪声。模拟器单独重置。`load_policy` 从原分区核对通道、轨迹来源和标准化参数。

## 6. 怎样衡量离线指令误差？

一个动作块有六步，控制器只执行第一步。为了看清执行误差和长期预测误差之间的差别，先把模型输出乘以训练集的动作标准差，再加回均值，恢复为原始单位。

令 e 表示预测与专家指令的绝对差，偏移 h=0 对应决策时刻下发的指令。N 是验证集决策点数，D 是动作维数。直接平均首步误差得到 MAE。先除以筛选配置预先给定的每轴尺度，再平均，得到归一化平均绝对误差（nMAE）。

$$
\mathrm{MAE}_0=\frac1{ND}\sum_{i,d}e_{i,0,d},\qquad
\mathrm{nMAE}_0=\frac1{ND}\sum_{i,d}\frac{e_{i,0,d}}{s_d}.
$$

$$
\mathrm{nMAE}_{\rm chunk}=
\frac{\sum_{i,h,d}m_{i,h}e_{i,h,d}/s_d}{D\sum_{i,h}m_{i,h}}.
$$

- `mae_by_axis` 给出第一步每个动作轴的原单位 MAE。不同物理单位不能直接混成一个平均值解释。
- `nmae_by_offset` 给出第 h 步的归一化误差。若该偏移没有有效标签，值为 `null`。
- `valid_by_offset` 是有效起点数。二维任务中每条验证轨迹长 32 帧，偏移 0 至 5 的有效计数依次为 512、496、480、464、448、432。整块分母中的有效时刻总数为 2,832。
- 整块指标统计每个有效的「起点、偏移、轴」组合，同一真实动作可作为多个起点的标签。它不等于六个偏移误差的简单平均。所有起点使用专家历史，预测错误不会推进下一次输入。
- 二维指令范围为 [−1,1]，动作尺度为 2。SO-101 每轴尺度固定为 100 个记录单位。固定分母后，换一批训练轨迹仍可比较。nMAE 衡量相对尺度上的偏差，数值可以超过 1。

## 7. 如果下一步由模型自己的动作决定呢？

离线评估每一步都从专家到过的位置出发。要知道模型偏离专家路径后能否纠正方向，需要让它的指令改变下一次输入。

[`reach.py`](robodatakit/reach.py) 中的机器人在二维平面上运动。它观测当前位置 p、速度 v 和目标位置 g，给出两轴目标速度 u。专家根据剩余距离加速，并用速度反馈抑制过冲。每 0.1 秒更新一次，clip 把每个分量限制在给定区间内。

$$
u_t^*=\operatorname{clip}(2.8(g-p_t)-0.45v_t,-1,1),
$$

$$
v_{t+1}=0.65v_t+0.35\operatorname{clip}(u_t,-1,1),\qquad
p_{t+1}=\operatorname{clip}(p_t+0.1v_{t+1},-1,1).
$$

到达边界时朝外的法向速度归零。训练集与验证集由专家控制，闭环测试则每一步都使用模型给出的第一条指令。下一步状态来自上面的动力学。这样可以观察误差积累、过冲和修正。

1. 以独立随机流构造训练、离线验证、常规目标和外移目标。起点每轴在 ±0.45 m 内，初始速度为零，目标与起点相距至少 0.35 m。
2. 常规目标的最大坐标绝对值不超过 0.60 m。外移目标的最大坐标绝对值在 0.75 至 0.90 m 之间。两组任务保持相同动力学，检验的是目标位置变化。
3. 每组固定 64 个场景，每个场景执行 32 步。最后 3 个动作执行后的位置误差都不超过 0.06 m 且速度都不超过 0.12 m/s 才算成功。高速经过目标一次不能通过。
4. 分别记录成功次数、试验数、比率、平均终点距离和第一个场景的示例路径。专家策略在两组均为 64/64，零指令策略均为 0/64。成功率接近上限时，还需要看距离、误差和跨种子波动。

设置 `rollout=true` 时，程序核对二维任务的机器人标签、状态及动作通道顺序和帧率。这个任务把目标位置直接提供给策略。SO-101 的六个关节读数只描述机械臂本身，同一姿态下可能有不同的目标。两组实验要分别解释。

## 8. 给定训练预算，选样对结果有多大影响？

三份计划都用 600 次参数更新、批量 64、历史 4 帧、动作 6 步和训练种子 42、43、44。学习率 0.002，权重衰减 0.0001，梯度范数上限 1。数据选择种子默认 101，评估噪声种子 1234，闭环场景种子 1729。每个计划共用验证集，并要求各条件使用一致的评估随机种子和场景数。

```json
{
  "title": "示教预算对照",
  "common": {"model": "mlp", "steps": 600, "rollout": true},
  "seeds": [42, 43, 44],
  "cases": [
    {"method": "random", "budget": 8},
    {"method": "kcenter", "budget": 8},
    {"method": "hybrid", "budget": 8}
  ]
}
```

将配置保存为 `study.json`，执行 `robodatakit benchmark lab09/subsets --plan study.json --output runs/study`。完整的 [预算实验](examples/bench_budget.json) 还覆盖 16、32 和 64 条三档预算。扩大预算时，各种方法保留已入选的轨迹。固定更新次数后，小数据集中的每条示教平均参与更多次更新。

汇总页给出训练种子间的均值和样本标准差。每轮都在同一组 64 个场景中评估，所以三次训练反映训练过程的波动，场景总数仍为 64。若依据这些结果调参，最终评估应另留新场景或采集会话。

### 在真实记录上，模型比保持原位好多少？

使用 [SO-101 公开示教的固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) 和 v0.8 内部划分。10 条训练轨迹共 2,567 帧，10 条验证轨迹共 2,251 帧，30 Hz。原元数据的机器人类型标为 `so100_follower`。这里只使用数值流，六个轴均沿用原始单位。参见[数据来源与许可](reference/SO101-NOTICE.md)。

| 模型 | 参数量 | 首步 MAE，均值 ± 样本标准差 | 六步 nMAE |
|---|---:|---:|---:|
| 保持当前关节位置 | 0 | 2.9999 | 0.04549 |
| MLP | 8,100 | 2.5555 ± 0.2161 | 0.03398 |
| Transformer | 10,084 | 2.2450 ± 0.1941 | 0.03103 |
| ACT 风格 | 19,190 | 2.2727 ± 0.2311 | 0.03177 |
| 条件扩散 | 33,348 | 4.5413 ± 0.1704 | 0.05643 |

保持位置基线将 `q_t` 重复六次。它适用于状态和指令采用相同顺序、尺寸与单位的位置轴，脚本会核对 `.pos` 轴名和尺寸。Transformer 相对这一基线将首步误差降低约 **25.2%**。它与 ACT 的均值只相差约 0.028 个记录单位，小于各自的跨种子波动。条件扩散在这组训练条件下的首步预测误差高于保持原位。

### 在二维到达任务中，误差接近的模型也能同样稳定地停下吗？

固定 64 条训练轨迹，比较四种模型在常规目标和外移目标上的表现。

| 模型 | 首步 nMAE | 六步 nMAE | 常规目标成功率 | 外移目标成功率 | 各种子外移成功数，每组 64 |
|---|---:|---:|---:|---:|---|
| MLP | 0.00787 | 0.00554 | 100% | 100% | 64、64、64 |
| Transformer | 0.00991 | 0.00728 | 100% | 85.94% | 62、39、64 |
| ACT 风格 | 0.00989 | 0.00574 | 100% | 99.48% | 64、64、63 |
| 条件扩散 | 0.01602 | 0.01045 | 100% | 100% | 64、64、64 |

Transformer 的三次首步 nMAE 约为 0.00964、0.01040、0.00969，彼此接近。外移目标上，种子 43 的模型只成功 39 次，种子 44 的模型却成功 64 次。对照报告中的这两条记录，可以看到专家路径上的微小平均误差差异与自主运动中显著的成功率差距同时出现。

### 回到开头的八条示教

固定模型为 MLP，只改变示教数量和选择方式。下表对三个训练种子的外移成功率取平均。每次评估使用同一组 64 个目标。

| 训练轨迹数 | 固定随机排列 | K-Center | 混合筛选 |
|---:|---:|---:|---:|
| 8 | 70.83% | 90.63% | 90.63% |
| 16 | 96.88% | 100% | 100% |
| 32 | 100% | 100% | 100% |
| 64 | 100% | 100% | 100% |

预算为 8 条时，K-Center 和混合筛选恰好选中同一集合。预算达到 64 条时，三种方法用尽同一个候选池，按来源编号排序后，三个方法在同一训练种子下给出相同结果。

**随机抽样的波动有多大？** 上表的 70.83% 只对应一次随机选样。把 `selection_seed` 从 100 依次改到 109，得到 10 组各含 8 条示教的随机子集。每组先对三个训练种子取平均，再统计这 10 个平均值。

| 随机组均值 | 组间样本标准差 | 最低值 | 最高值 | 超过 K-Center 的组数 |
|---:|---:|---:|---:|---:|
| 81.82% | 9.61 个百分点 | 70.31% | 96.35% | 2/10 |

与单组随机样本相比，K-Center 领先约 19.8 个百分点。与 10 组随机样本的均值相比，差距缩小到约 8.8 个百分点。这个差别说明，评价筛选方法时，既要在固定子集上重复训练，也要更换随机对照中的示教。

## 9. 检验实验能否复现

```bash
python -m pip install -c reference/training-py312.txt ".[analysis,curate,dev,train]"
python -m unittest tests.test_training tests.test_reach tests.test_bc_models tests.test_copy_state_baseline -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

[`test_training.py`](tests/test_training.py) 用两个小改动检验比较是否仍然成立。第一项保留分区和来源编号，把训练集第一条状态和动作序列完整复制到验证集，读取器应识别内容重复。第二项只改动验证集的一条指令，复评应识别输入指纹变化并停止。

[自动化测试](.github/workflows/ci.yml)在 Python 3.12 下训练、恢复并复评，在 3.11 下检查可选依赖隔离。Ruff 单独检查代码和格式。

二维到达任务给了策略一个有利条件。它在第一步就知道目标坐标。换成桌面抓取，夹爪从同一位置出发，方块却可能在左边或右边。此时，模型从哪里获得方向信息？[下一章](VISION.md)把摄像头加入观测，检验图像能否帮助夹爪在第一步做出选择。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
