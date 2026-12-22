# RoboDataKit v0.9　模仿学习训练与数据价值评估

**筛选怎样才算有效？** 给定相同的模型、更新次数和测试场景，把 8 条随机示教换成 8 条 K-Center 示教，观察新目标上的成功率怎样变化。第二个问题是，离线动作误差更低的策略能否更稳定地完成任务。本版为这两个问题提供一条能复跑的实验路径。

所有网络都读低维状态。二维到达任务可推演下一状态，因而可以测闭环结果。SO-101 的演示提供观测与指令，但缺少模型自己执行后的反馈，只报告动作误差。两套实验的单位、任务难度和结论不能混用。

## 1　用几条命令得到第一份报告

在解压后的 `RoboDataKit` 根目录使用 Bash 或 zsh。示例运行环境为 Python 3.12、PyTorch 2.8.0、NumPy 1.26.4、单线程 CPU。首次安装依赖需要能访问软件源。生成示教、训练和阅读报告可离线完成。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/training-py312.txt ".[train,curate,dev]"
python -m pip check
python examples/make_reach_demo.py lab09
robodatakit train lab09/subsets --config examples/train_reach.json --output runs/first
```

打开 `runs/first/report.html`。先看验证集首步误差随训练步数的变化，再看两组闭环结果。「训练对比」中的两张路径图各展示第一个场景的轨迹，成功率及平均终点距离覆盖该组全部场景。切到「单次分析」查看各预测时距误差、动作轴误差与轨迹 ID。单次训练没有跨种子的标准差。

输出目录需位于输入数据集之外，并使用新名称。运行过程中 `history.jsonl` 逐条追加评估点，`latest.pt` 先写临时文件再替换上一个完整检查点。训练结束产生 `report.json` 和自包含的 `report.html`。只复评时输出两份报告，不再生成新权重。

### 重跑三组实验

```bash
robodatakit benchmark lab09/subsets --plan examples/bench_reach.json --output runs/Reach
robodatakit benchmark lab09/subsets --plan examples/bench_budget.json --output runs/Budget
python examples/random_sensitivity.py lab09/subsets > random_sensitivity.json
```

如已把 v0.8 的 SO-101 子集包解压到源码旁，下面的相对路径指向含 `curation.json` 的那一级。也可以直接传入这个目录的完整路径。

```bash
robodatakit benchmark ../subsets-SO101 --plan examples/bench_so101.json --output runs/SO101
python examples/copy_state_baseline.py ../subsets-SO101 --horizon 6
```

三份主计划包含 12、36、12 次训练。随机子集敏感性分析另外运行 10 组 × 3 个训练种子，记录各组来源 ID 与分数，临时权重在该脚本结束时清理。它包含主实验中抽样种子 101 的一组复跑。预算取满时各方法的数据和权重可能完全相同，不能按独立证据重复计数。

### 项目中的文件分工

| 文件 | 应先读的函数 | 职责 |
|---|---|---|
| `robodatakit/offline.py` | `_load` | 校验两个物理分区、帧级来源、机器人和数值重复 |
| `robodatakit/training_data.py` | `load_data`、`subset`、`fit_stats` | 读取 v0.8 子集，确定本轮训练 ID，拟合标准化参数 |
| 同上 | `Windows.indices`、`SequenceReplay.draw` | 以决策帧为锚点，返回历史观测、未来动作和有效掩码 |
| `robodatakit/bc_models.py` | `build_model`、各模型的 `_loss` 和 `_predict` | 四种行为克隆模型共用一个输入输出约定 |
| `robodatakit/training.py` | `_one`、`benchmark`、`_load` | 优化器、配对实验、保存和恢复训练 |
| `robodatakit/training_eval.py` | `offline_metrics`、`ChunkPolicy`、`rollout` | 原单位误差、在线策略接口和闭环入口 |
| `robodatakit/reach.py` | `demonstrations`、`step_reach`、`evaluate_reach` | 专家示教、二维动力学和两组新场景 |
| `robodatakit/training.html` | `renderOverview`、`renderSummary` | 离线筛选、曲线、分组均值和样本标准差 |
| `examples/` | `train_reach.json`、`bench_*.json` | 复现实验的明确配置 |

## 2　数据入口与泄漏检查

LeRobot v3 按分片保存多条轨迹。不能假设一个 Parquet 文件就是一条轨迹。v0.9 读取 [LeRobot v3 数据组织](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) 中的数值表，并要求项目 v0.8 导出的来源信息。已有普通 LeRobot 数据时，先根据 `CURATION.md` 完成 `robodatakit curate`。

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

训练和验证都可能有本地 `episode_index=0`。比较本地编号会误判。读取器先把每帧映射回原始轨迹 ID，再检查共同祖先、采集组、时间轴、机器人类型、帧率、通道定义和分区声明。最后重新比较整条状态与动作流的内容指纹，可以识别改了编号或时间戳的完整复制。局部重叠、近重复和跨会话相关性仍需依赖 v0.8 分组与原始记录。不要用这个检查代替人工数据审阅。

只有 `train/` 中实际存在的演示能进入训练。`method=full` 使用全部已导出的训练轨迹。`random` 用固定 `selection_seed` 生成一次排列并取前 N 个。其他方法从 `curation.json` 的 `methods[].ids` 取前 N 个。选好后按来源 ID 排序，防止不同排列改变相同集合的回放结果。若另一种方法需要尚未导出的轨迹，程序报错。跨方法比较时应先导出完整去重训练候选池。本次二维任务包含全部 64 条候选。SO-101 的 `full` 仅指已导出的 10 条示教。

### 每个预算单独拟合标准化

给定本次选中的训练数据，对于每个状态轴和动作轴独立计算总体均值与总体标准差。标准差小于 `1e-7` 时改用 1。

\[
z_{td}=(x_{td}-\mu_{d,\mathrm{train}})/\sigma_{d,\mathrm{train}}.
\]

统计量只遍历真实训练帧一次。若在切窗后计算，中间帧会反复计入，左侧填充也会改变均值。若先用 64 条训练示教拟合，再训练 8 条子集，剩余 56 条已向小预算实验泄露信息。验证和推理始终复用这一轮保存的统计量。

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

本例应得到来源 ID `[0, 5, 31, 35, 46, 55, 57, 59]`、256 个训练起点和 512 个验证起点。

## 3　行为克隆、动作块和序列回放

行为克隆（BC）把专家演示变成监督学习样本。观测 `q_t` 与同帧下发的指令 `u_t` 配对。若自己的硬件将动作记录在执行后的帧，需要先据控制时钟修正配对。记录时间相同不能证明物理同步。

在 t 时刻，模型只读真实已经发生的 T 帧，输出从 t 开始的 H 个动作。

\[
X_t=[q_{t-T+1},\ldots,q_t], \qquad
Y_t=[u_t,\ldots,u_{t+H-1}], \qquad
m_{t,h}=\mathbf 1[t+h<L].
\]

例子取长度 L=5、历史 T=4、预测 H=6。`—` 表示无标签，模型损失不会统计该位置。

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

**每一步都预测 6 个动作，为何只执行第一个？** 预测长一点使模型学习动作的变化趋势。执行一步就重新观测，能修正上一条指令引起的状态误差。这个设计允许直接比较各模型的第一步。连续执行完整动作块、跨块时间聚合是另外两种策略，需要分别测量控制延迟与误差累积。

三种回放机制只负责选决策点，不依赖网络结构。这里存的是离线专家示教，无在线探索、奖励或价值函数。

| `replay` | 抽样机制 | 适用场景 |
|---|---|---|
| `frame` | 从所有真实帧均匀有放回抽样 | 希望每个时间点权重相等 |
| `episode` | 均匀选轨迹，再均匀选其帧 | 长短差异大，希望每条示教同权 |
| `shuffle` | 一轮遍历所有帧，耗尽后重新打乱 | 需要检查每轮样本覆盖率 |

两条长度为 10 和 90 的示教，用 `frame` 抽到第一条的概率为 10%，用 `episode` 是 50%。训练采样方式可换，验证固定遍历所有真实起点。

## 4　四个可替换的 PyTorch 模型

模型只需提供两个接口。`loss(obs, actions, valid)` 返回可反向传播的标量。`predict(obs)` 返回 `[B,H,Da]` 的标准化预测，禁止读取未来标签。添加新模型时可继承 `ChunkModel`，在 `build_model` 和配置检查中登记名称，复用训练和评估代码。

### MLP 与 Transformer

MLP 将 `[B,T,Dq]` 展平，经过两层宽度为 64 的 GELU 隐层，一次输出 `H×Da` 个标量。Transformer 把每步状态投影到 32 维，加可学习的位置编码，经过一层四头自注意力，再取最后一个观测位置回归整块动作。所有输入都位于当前时刻及以前，因此历史内部允许双向关注。若把一整条未来轨迹放进编码器就会破坏这个前提。

两者最小化标准化动作空间中的掩码均方误差。

\[
\mathcal{L}_{\mathrm{MSE}}=
\frac{\sum_{b,h,d} m_{b,h}(\hat y_{b,h,d}-y_{b,h,d})^2}
{D_a\sum_{b,h}m_{b,h}}.
\]

若两行样本分别有 6、2 个有效时刻，每步有 2 轴，分母是 16。直接对含零填充的整块求平均会把 24 个位置算入分母，缩小短轨迹的损失。

### ACT 风格的条件变分自编码器

[ACT 论文](https://arxiv.org/abs/2304.13705) 用动作分块和潜变量刻画示教。这里采用轻量后验 MLP 和一层 Transformer 解码器。训练时后验读取历史状态、已掩码的专家动作与掩码，输出均值和对数方差。掩码帮助区分「真实零指令」与「没有标签」。

\[
z=\mu+\exp(\ell/2)\epsilon,\quad
\epsilon\sim\mathcal N(0,I),\qquad
\mathcal L=\operatorname{MAE}_{m}+
\frac{\beta}{2B}\sum_{b,j}\left(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}\right).
\]

`latent_dim=8`，`kl_weight=0.01`。解码器的 H 个可学习查询从状态序列和潜变量读取信息。部署式评估时只有观测，代码直接取先验均值 `z=0`，不调用后验网络。这里没有视觉骨干、跨块时序集成或双臂真实控制。

### 条件扩散

[Diffusion Policy](https://arxiv.org/abs/2303.04137) 的核心思想是在观测条件下生成动作序列。本版使用时间嵌入加 MLP，采用 [v 参数化](https://arxiv.org/abs/2202.00512) 和 [DDIM](https://arxiv.org/abs/2010.02502) 的确定性反向步。在 k=1…K 中采样时间步，K 默认为 8。

\[
\alpha_k=\cos(\pi k/2K),\quad \sigma_k=\sin(\pi k/2K),\quad
x_k=\alpha_k x_0+\sigma_k\epsilon,\quad
v_k=\alpha_k\epsilon-\sigma_k x_0.
\]

训练时模型输入状态历史、带噪动作和时间步，最小化预测 v 与目标 v 的掩码均方误差。v 是扩散过程中的参数，和机械臂关节速度没有对应关系。推理从高斯噪声开始，每步执行下列变换。

\[
\hat x_0=\alpha_kx_k-\sigma_k\hat v,\quad
\hat\epsilon=\sigma_kx_k+\alpha_k\hat v,\quad
x_{k-1}=\alpha_{k-1}\hat x_0+\sigma_{k-1}\hat\epsilon .
\]

该形式在最后一个加噪步无需除以零。反向更新不再引入新噪声，但初始噪声仍是随机的。报告固定评估随机种子且每个起点只采一个动作块。多次采样择优会引入新的比较条件。

四类模型的训练目标、参数量和推理成本不同。训练 loss 用来检查本模型优化过程，横向比较使用相同验证集的动作误差和闭环结果。

## 5　训练与断点续训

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

这个演示的回放器在第 2 节已抽过一个批次。如需逐点对齐命令行，在循环前重新创建 `SequenceReplay(train, "episode", 43)`。训练 loss 来自这次更新前的一个批次，验证结果使用更新后的参数。默认记录第 1 步、每 50 步和末步。报告使用固定步数的最后一个检查点，避免用验证集反复挑最优轮次。

### 续训与复评命令

```bash
robodatakit train lab09/subsets --config examples/train_reach.json \
  --steps 200 --output runs/partial
robodatakit train lab09/subsets --resume runs/partial/latest.pt \
  --steps 600 --output runs/resumed
robodatakit evaluate lab09/subsets --checkpoint runs/resumed/latest.pt \
  --output runs/recheck
```

`--steps 600` 表示总共 600 次更新，200 步检查点之后还运行 400 步。续训从原配置出发，仅允许修改总步数且必须超过已完成步数。训练到非日志间隔时会额外保留末步。续训会移除那一个临时评估点，以便和连续运行的曲线对齐。

[PyTorch 的检查点指南](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) 介绍了模型与优化器状态。这里再保存以下信息。

| 保存内容 | 遗漏后会发生什么 |
|---|---|
| `model`、`optimizer`、`step` | AdamW 的动量和方差估计重置 |
| `rng` | ACT 重参数化噪声和扩散噪声改变 |
| `replay.rng`、`order`、`cursor` | 下一批数据顺序不同，打乱模式最明显 |
| `stats`、`config`、`train_ids`、`validation_ids` | 新运行可能换用另一套尺度或轨迹 |
| `digest` | 原目录的状态、动作、时间或特征被改动却未察觉 |
| `trace` | 无法还原中断前的训练曲线 |

评估时用独立的随机状态，评估结束恢复训练状态。单元测试以打乱回放的扩散模型为例，比较连续 7 步与先 4 步再续到 7 步的逐个权重张量、回放状态、曲线与指标。复现范围是相同软件和 CPU 环境，跨处理器与数学库不承诺逐位一致。只加载来源可信的检查点，读取显式使用 `weights_only=True`。指纹用于输入一致性检查，并不验证文件发布者身份。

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

`reset()` 只重置策略私有的采样随机流，不会重置模拟器。扩散策略的每次调用使用新的初始噪声。在一次任务内部不要每步重置。`load_policy` 要求原分区可读，以便对齐通道、来源与标准化参数。这个接口用于研究和离线仿真，没有真机安全控制与设备驱动。

## 6　离线动作误差怎样计算

模型先输出标准化指令，再乘训练集动作标准差并加回均值。令 `e` 为原单位下的绝对误差，`s_d` 为在筛选配置中事先给定的每轴尺度。第一个偏移 h=0 对应当前指令。N 是全部验证决策起点数，D 是动作维数。

\[
\mathrm{MAE}_0=\frac1{ND}\sum_{i,d}e_{i,0,d},\qquad
\mathrm{nMAE}_0=\frac1{ND}\sum_{i,d}\frac{e_{i,0,d}}{s_d}.
\]

\[
\mathrm{nMAE}_{\rm chunk}=
\frac{\sum_{i,h,d}m_{i,h}e_{i,h,d}/s_d}{D\sum_{i,h}m_{i,h}}.
\]

- `mae_by_axis` 给出第一步每个动作轴的原单位 MAE。不同物理单位不能直接混成一个平均值解释。
- `nmae_by_offset` 给出第 h 步的归一化误差。若该偏移没有有效标签，值为 `null`。
- `valid_by_offset` 是有效起点数。二维任务中每条验证轨迹长 32 帧，偏移 0 至 5 的有效计数依次为 512、496、480、464、448、432。整块分母中的有效时刻总数为 2,832。
- 整块指标统计每个有效的「起点、偏移、轴」组合，同一真实动作可作为多个起点的标签。它不等于六个偏移误差的简单平均。所有起点使用专家历史，预测错误不会推进下一次输入。
- 二维指令范围为 [−1,1]，动作尺度为 2。SO-101 每轴尺度固定为 100 个记录单位。nMAE 无量纲，不代表成功概率，也没有天然的 1 上界。不要用各预算子集自己的标准差作横向比较的分母。

## 7　闭环评估怎样测得泛化能力

`reach.py` 定义一个可重放的二维点运动任务。观测含位置、速度、目标位置，动作是两个方向的目标速度。目标显式可见，避免把识别图像和控制性能混为一谈。生成示教时使用比例反馈和速度阻尼。每 0.1 秒更新一次。

\[
u_t^*=\operatorname{clip}(2.8(g-p_t)-0.45v_t,-1,1),
\]
\[
v_{t+1}=0.65v_t+0.35\operatorname{clip}(u_t,-1,1),\qquad
p_{t+1}=\operatorname{clip}(p_t+0.1v_{t+1},-1,1).
\]

到达边界时朝外的法向速度归零。训练集与验证集由专家控制，闭环测试则每一步都使用模型给出的第一条指令。下一步状态来自上面的动力学。这样可以观察误差积累、过冲和修正。

1. 以独立随机流构造训练、离线验证、常规目标和外移目标。起点每轴在 ±0.45 m 内，初始速度为零，目标与起点相距至少 0.35 m。
2. 常规目标的最大坐标绝对值不超过 0.60 m。外移目标的最大坐标绝对值在 0.75 至 0.90 m 之间。两组任务保持相同动力学，检验的是目标位置变化。
3. 每组固定 64 个场景，每个场景执行 32 步。最后 3 个动作执行后的位置误差都不超过 0.06 m 且速度都不超过 0.12 m/s 才算成功。高速经过目标一次不能通过。
4. 分别记录成功次数、试验数、比率、平均终点距离和第一个场景的示例路径。专家策略在两组均为 64/64，零指令策略均为 0/64。成功率接近上限时，还需要看距离、误差和跨种子波动。

`rollout=true` 必须匹配二维任务的机器人标签、状态及动作通道顺序、帧率。SO-101 不满足这些条件。它的状态只有六个关节读数，没有物体位置和相机输入，同一个姿态可能对应不同的下一步目标。

## 8　怎样比较数据价值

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

保存为 `study.json`，执行 `robodatakit benchmark lab09/subsets --plan study.json --output runs/study`。完整的 `examples/bench_budget.json` 还包含 16、32 和 64 条三档预算。每种方法在更大预算下保留此前的轨迹。固定更新次数意味着小预算样本被重复使用得更多，比较的是给定优化预算下的数据效率。各网络速度与参数量不同，固定步数不能代表相同计算成本。

汇总页给出均值和训练种子之间的样本标准差，只有一次运行时标准差留空。各模型复用了场景，三次训练结果不能当作 192 个不同任务。验证集用于观察变化，不作最终独立测试集。固定这组实验后若继续调参，应再保留新场景或新的采集会话做最终评估。

### 实测 A　SO-101 动作预测

使用 [SO-101 公开示教的固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) 和 v0.8 内部划分。10 条训练轨迹共 2,567 帧，10 条验证轨迹共 2,251 帧，30 Hz。原元数据的机器人类型标为 `so100_follower`。这里只使用数值流，六个轴均沿用原始单位。来源与许可见 `reference/SO101-NOTICE.md`。

| 模型 | 参数量 | 首步 MAE，均值 ± 样本标准差 | 六步 nMAE |
|---|---:|---:|---:|
| 保持当前关节位置 | 0 | 2.9999 | 0.04549 |
| MLP | 8,100 | 2.5555 ± 0.2161 | 0.03398 |
| Transformer | 10,084 | 2.2450 ± 0.1941 | 0.03103 |
| ACT 风格 | 19,190 | 2.2727 ± 0.2311 | 0.03177 |
| 条件扩散 | 33,348 | 4.5413 ± 0.1704 | 0.05643 |

**先检查模型是否超过简单基线。** 当前关节位置与同帧位置指令通常有相关性。保持位置基线将 `q_t` 重复六次，不训练参数。脚本要求状态和指令有相同的有序 `.pos` 轴与尺寸，实际应用还需确认单位一致。Transformer 的首步误差相较保持位置下降约 25.2%。其与 ACT 的平均差仅约 0.028 个记录单位，远小于两者各自的跨种子波动。当前实验不足以确定稳定排名。扩散模型在此设置下弱于基线，应检查数据规模、训练步数和采样策略，无法据此评价完整视觉扩散策略的能力。

### 实测 B　二维到达，64 条训练轨迹

| 模型 | 首步 nMAE | 六步 nMAE | 常规目标成功率 | 外移目标成功率 | 各种子外移成功数，每组 64 |
|---|---:|---:|---:|---:|---|
| MLP | 0.00787 | 0.00554 | 100% | 100% | 64、64、64 |
| Transformer | 0.00991 | 0.00728 | 100% | 85.94% | 62、39、64 |
| ACT 风格 | 0.00989 | 0.00574 | 100% | 99.48% | 64、64、63 |
| 条件扩散 | 0.01602 | 0.01045 | 100% | 100% | 64、64、64 |

Transformer 在三个种子下的首步 nMAE 约为 0.00964、0.01040、0.00969，均较接近。外移目标上，种子 43 只成功 39 次。可以打开报告，选择 43 并点击 Transformer，再切回 44 查看差异。该例说明离线误差不能替代闭环评估。单条示例路径也不能解释全部失败原因。

### 实测 C　固定 MLP，改变示教预算

下表为外移目标成功率，使用同一组 64 个目标，对三个训练种子的比率取均值。

| 训练轨迹数 | 固定随机排列 | K-Center | 混合筛选 |
|---:|---:|---:|---:|
| 8 | 70.83% | 90.63% | 90.63% |
| 16 | 96.88% | 100% | 100% |
| 32 | 100% | 100% | 100% |
| 64 | 100% | 100% | 100% |

8 条时后两种方法恰好选中同一集合，所以结果一致。取满 64 条时三种方法的每个训练种子都产生同一结果，可以用来检查子集映射和采样实现。

**随机抽样的波动有多大？** 再用 `selection_seed=100…109` 取 10 组各 8 条的随机子集，每组仍用三个训练种子。先对每组取均值，再统计 10 个均值，得到 81.82%，组间样本标准差 9.61 个百分点，最低 70.31%，最高 96.35%。有两组随机子集超过了 90.625%。因此可以说 K-Center 在本次固定候选池中高于随机子集平均值，尚不能保证换一批演示仍有优势。

## 9　维护与验收

```bash
python -m pip install -c reference/training-py312.txt ".[analysis,curate,dev,train]"
python -m unittest tests.test_training tests.test_reach tests.test_bc_models tests.test_copy_state_baseline -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

`tests/test_training.py` 包含一个有代表性的维护案例。保留原始分区和来源编号，将训练集第一条状态与动作整体拷入验证集，再用加载器读取。旧版只检查报告和来源，可能接受这种导出后发生的污染。新版对两侧当前内容重新计算指纹并在相同数值流出现时拒绝加载。另一个用例修改验证集的单个指令值，验证旧检查点复评会因指纹改变而停止。

GitHub Actions 在 Python 3.12 的任务中加入 CPU PyTorch、训练、恢复和复评，在 3.11 路径检查可选依赖隔离。Ruff 独立执行。代码包带有工作流、PR 和问题模板。可在仓库的 Actions 页面查看持续集成结果。

本版面向可审计的小规模实验。载入时把状态和动作放在内存中，不解码视频，不连接实际设备。扩展到视觉策略时，第一步应检查相机时间戳与当前决策时刻的关系，并保留本版状态基线作为消融对照。若要评价现实抓取能力，需要独立场景、对象、明确的成功判据与实际执行记录。
