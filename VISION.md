# RoboDataKit v1.0　视觉模仿学习与抓取评估

先看一个实测现象。同一个 MuJoCo 任务中，状态 ACT 在专家验证轨迹上的首步误差为 1.70 mm，双视角 ACT 为 2.60 mm。但放手让策略连续控制 24 步，状态策略抓稳 9/20，双视角策略抓稳 19/20。为什么？在专家轨迹里，夹爪的位置已经透露了目标在哪儿。自主执行的第一步，所有试验的夹爪从同一位置出发，状态中没有方块坐标。

本文用这个问题串起时间同步、视觉特征、模态融合、动作生成、物理仿真和评估。所有结果都可在本地复查。主实验采用小型网络、CPU 和 64×64 RGB。真实 SO-101 只做离线预测，MuJoCo 使用单独训练的笛卡尔平行夹爪，两套检查点不能互换。

## 1　先运行完整流程

### 安装与启动

克隆仓库后，进入 `RoboDataKit` 文件夹。参考环境使用 Python 3.12、PyTorch 2.8.0、torchvision 0.23.0、MuJoCo 3.3.7、PyAV 15.1.0。以下为 macOS 或 Linux 的 Bash 命令。安装需要软件源，默认主实验不下载模型权重。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/vision-py312.txt ".[vision,sim,curate,dev]"
python -m pip check
robodatakit grasp-demo --output lab10
robodatakit vision-train lab10 --plan examples/vision_grasp.json --output runs/grasp
```

直接打开 `runs/grasp/report.html`，选择实验 03，切换「常规场景」与「偏移场景」。点击高度曲线或拖进度条，对照两路摄像头、接触与保持时长。回放固定显示每组的第一场，不挑最好的一场。每组 20 次试验的统计结果和全部失败记录另列。

渲染依赖可用的 OpenGL 上下文。macOS 的本地实验使用 MuJoCo 离屏 Renderer。无显示器 Linux 可以安装系统的 OSMesa 与 GLFW，在启动 Python 前设置 `MUJOCO_GL=osmesa` 和 `PYOPENGL_PLATFORM=osmesa`。已配置 EGL 的机器也可选择对应后端。只有训练缓存且不开启闭环时可以跳过实时渲染。实现参考 [MuJoCo Python 接口](https://mujoco.readthedocs.io/en/3.3.7/python.html)。

### SO-101 双摄像头

原始数据来自 [LeRobot SO-101 Pick & Place 固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。按[筛选教程](CURATION.md)的 SO-101 示例生成 `curated-so101`，其中应包含分区、视频时钟和帧级来源。结构参考 [LeRobot v3 文档](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)。

```bash
robodatakit vision-prepare curated-so101 --size 64 --output lab10-so
robodatakit vision-train lab10-so --plan examples/vision_so.json --output runs/so
```

已有实验快照时，也可以直接使用本地的 `lab-so` 和 `lab-grasp` 目录。它们已经包含预处理后的图像和数值，省去重新解码或生成示教。输出目录必须使用新路径，不能写入输入数据集。

### 复评已经训练的策略

```bash
robodatakit vision-eval lab10 \
  --checkpoint runs/grasp/03-resnet_tiny-act-concat.pt \
  --output runs/recheck

robodatakit vision-eval lab10 \
  --checkpoint runs/grasp/03-resnet_tiny-act-concat.pt \
  --trials 50 --trial-seed 4000000 --output runs/fresh
```

复评重新计算离线指标，并在指定场景重新运行策略。生成的新目录含报告，不会重新训练。`.pt` 含模型、编码器、标准化量、配置、训练记录和数据指纹。仅加载可信检查点，读取使用 `weights_only=True`。v1.0 视觉检查点用于推理和复评，未保存优化器，不能直接用 v0.9 的状态训练续训命令。

## 2　代码地图

| 层 | 文件 | 关键职责 |
|---|---|---|
| 入口 | `vision_cli.py` | 注册 `grasp-demo`、`vision-prepare`、`vision-train`、`vision-eval` |
| 原始数据 | `vision_data.py` | 逐分片解码、时钟核对、失效检查、RGB 等比缩放 |
| 快照 | `vision_corpus.py` | 统一真实与仿真的读数、图像顺序、分区 ID 和指纹 |
| 序列 | `training_data.py` | 构造不跨轨迹的历史和动作窗口，按轨迹或按帧采样 |
| 视觉 | `vision_models.py` | 残差块、ViT、预训练骨干、视角拼接、状态查询注意力 |
| 预训练与缓存 | `vision_features.py` | 单帧动作监督、冻结、视角级标准化、首帧特征 |
| 策略 | `bc_models.py`、`visual.py` | MLP、Transformer、ACT、条件扩散，保存模型与运行记录 |
| 推理 | `vision_inference.py` | 滚动历史、动作反标准化、第一动作反馈 |
| 仿真 | `grasp.py`、`vision_rollout.py` | XML、接触动力学、两路相机、试验与成功判定 |
| 交互 | `vision.html` | 轨迹回放、离线预测、接触诊断、训练曲线 |
| 实验 | `examples/paired_grasp.py`、`temporal_ensemble.py`、`probe_backbones.py` | 多种子配对、时序集成、标准预训练特征验证 |

数据快照采用 `manifest.json` 与 `dataset.npz`。后者保存 `train_q`、`train_u`、`train_images`、`train_lengths` 和验证侧对应数组，以及元数据。NPZ 是训练中间产物。它不替代可交换的原始 LeRobot 数据，也不包含 HDF5、RLDS 或 ROS 2 转换器。

## 3　多摄像头数据怎样对齐

### 决策时刻与可用信息

令控制器在时刻 t 取得关节状态 q，摄像头 v 有一组按 PTS 排序的图像。若决策在 99 ms，画面在 67 ms 与 100 ms，按绝对时间差会选到 100 ms。训练时这给了模型一张尚未出现的图像。本版选 67 ms，并检查它是否超过允许的陈旧时间。

v0.8 导出视频时可能按新的固定帧率重写了 PTS。每条选中的图像需要同时满足两个条件。

\[
j_v(t)=\max\{j:p^{out}_{v,j}\le t^{out}+\epsilon,\quad
p^{src}_{v,j}\le t^{src}+\epsilon\}.
\]

两套时间分别来自当前视频和导出时保留的上一级来源记录。容差 \(\epsilon=1\,\mu s\) 仅用于时间表示误差。按轨迹切出独立的左闭右开区间后，可以对两个单调数组分别二分查找，取两个上界中的较小值。

```python
import numpy as np

def past_frame(out_pts, src_pts, out_t, src_t, max_age_ms):
    eps = 1e-6
    a = np.searchsorted(out_pts, out_t + eps, side="right") - 1
    b = np.searchsorted(src_pts, src_t + eps, side="right") - 1
    j = min(a, b)
    if j < 0:
        raise ValueError("当前轨迹没有可用的历史画面")
    age = max(out_t - out_pts[j], src_t - src_pts[j], 0)
    if age > max_age_ms / 1000 + eps:
        raise ValueError("画面过旧")
    return j
```

实际 `_causal_indices` 一次处理整条轨迹，并检查时间戳单调性。`_clip` 按解码后的呈现时间匹配来源表，去掉关键帧预读部分。首帧无历史、缺少时钟记录、帧过旧或分片边界冲突都会报错。默认允许的最大帧龄为一个相机周期。复用、丢弃和原始时钟超前分别计数。

SO-101 的上方、侧面摄像头均为 30 Hz。640×480 的视频等比缩至 64×48，上下各填 8 像素。训练 2,567 帧，验证 2,251 帧，总计 9,636 张 RGB。两路均无丢弃、丢失或复用。记录中的最大舍入残差约 0.445 微秒。这个结果验证了文件内时钟的一致性，无法证明真实曝光时刻和电机采样在硬件层面同步。

### 数据形状和窗口边界

| 变量 | 形状 | 约定 |
|---|---|---|
| 离线 RGB | `[N,V,S,S,3]` | uint8，帧在轨迹内顺序排列 |
| 编码器输入 | `[B×T×V,3,S,S]` | 先把视角与时间放进批量维 |
| 历史状态 | `[B,T,Dq]` | 观测截至 t |
| 相机特征 | `[B,T,V,F]` | 每台相机一个向量，视角顺序固定 |
| 目标动作 | `[B,H,Da]` | 从当帧动作开始 |
| 有效掩码 | `[B,H]` | 只对真实目标计入损失 |

实验的历史 T=3，预测 H=4。若轨迹只剩两步，目标掩码为 `[1,1,0,0]`，末尾不从下一条轨迹补动作。历史不足时重复本轨迹首帧。在 SO-101 中 Dq=Da=6。仿真状态为 x、y、z、夹爪开度、已知控制阶段 t/24，动作是四个绝对位置目标。

## 4　ResNet 与 ViT 如何提取视觉特征

### 4.1 共享编码器

两路摄像头共用同一套参数。共享参数能节约计算图和存储，视角身份通过拼接位置或相机嵌入保留。

```python
import torch
from robodatakit.vision_models import build_encoder

torch.manual_seed(13)
rgb = torch.randint(256, (8, 3, 2, 3, 64, 64), dtype=torch.uint8)
encoder = build_encoder("resnet_tiny", size=64).eval()
with torch.no_grad():
    features = encoder(rgb.flatten(0, 2))
    features = features.reshape(8, 3, 2, encoder.out_dim)
print(features.shape)  # [8, 3, 2, 448]
```

### 4.2 残差分支

[ResNet](https://arxiv.org/abs/1512.03385) 的关键是给卷积分支增加捷径。空间尺寸或通道数变化时，需要让两条路径输出形状完全一致。

\[
y=\operatorname{GELU}(F(x)+W_s x).
\]

`ResidualBlock` 在主分支使用 3×3 卷积、GroupNorm、GELU 和第二次卷积，捷径用 1×1、步幅 2 的投影。`TinyResNet` 经过入口卷积和三次残差下采样，保留 `16×4×4` 特征。抓取需要位置，直接全局平均可能抹掉方块在左边还是右边的线索。

### 4.3 视觉 Transformer

[ViT](https://arxiv.org/abs/2010.11929) 把图像分块并保留位置信息。64×64 输入按 16×16 分块，每张图有 16 个 token。本项目用卷积的 `kernel_size=stride=16` 一次完成分块和线性投影。

```python
from torch import nn
import torch

patches = nn.Conv2d(3, 16, kernel_size=16, stride=16)
x = patches(torch.rand(8, 3, 64, 64))
tokens = x.flatten(2).transpose(1, 2)  # [8, 16, 16]
position = nn.Parameter(torch.randn(1, 16, 16) * 0.02)
block = nn.TransformerEncoderLayer(
    16, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True
)
tokens = block(tokens + position)
```

轻量实现保留全部位置 token，恢复为 `16×4×4`。两种轻量编码器都附加 `3×8×8` 的 RGB 缩略特征，总维数 256+192=448。位置敏感的像素旁路对固定视角有帮助，也可能让策略依赖背景。若研究纯骨干贡献，可以在 `build_encoder` 传入 `rgb_skip=False` 进行单独对照。

### 4.4 标准 ImageNet 骨干

已实现 [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 和 [ViT-B/16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html) 的本地权重入口。先严格加载含分类头的 state dict，随后把分类头替换成 `Identity`。图像插值到 224×224，并应用 ImageNet 均值与标准差。放大 64×64 不会恢复已经丢失的纹理。

在 8 个等间隔的真实验证时刻上，两台相机共 16 张图，实际载入官方 ImageNet-1K V1 权重并执行前向计算。输出如下。

| 编码器 | 张量形状 | 同一时刻两台相机特征的平均余弦相似度 |
|---|---|---:|
| ResNet-18 | `[8,2,512]` | 0.7882 |
| ViT-B/16 | `[8,2,768]` | 0.4965 |

余弦值仅描述这两个视角在各自表示空间里的接近程度，不能据此对抓取能力排名。主实验用轻量网络。完整骨干只验证了上述真实图像特征提取，附带的可选训练配置没有把大模型成绩混入主表。

可选复跑需要本地权重。下列两条下载命令使用 torchvision 官方模型地址。探针会核对完整 SHA-256。程序默认不下载，主实验和快照包无需这两份文件。

```bash
mkdir -p weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o weights/resnet18.pth
curl -fL https://download.pytorch.org/models/vit_b_16-c867db91.pth -o weights/vit.pth
python examples/probe_backbones.py lab10-so --resnet18 weights/resnet18.pth --vit-b-16 weights/vit.pth
robodatakit vision-train lab10-so --plan examples/vision_pretrained.json \
  --resnet18 weights/resnet18.pth --vit-b-16 weights/vit.pth --output runs/large
```

## 5　融合、训练与防泄漏

### 5.1 先训练视觉表征，再训练策略

主实验分两个阶段，方便在同一批图像特征上比较不同策略。

1. 在训练分区中随机抽 32 个时刻，每个时刻从启用的视角随机选一台相机。编码器加临时线性头，仅从当前图像回归当前标准化专家动作。训练 220 次更新。单视角实验从这一步起就看不到第二台相机。
2. 丢弃临时头，冻结编码器，进入 `eval()`。分别提取训练、验证特征。每个相机、每一维特征单独计算训练集均值和标准差。标准差下限为 0.01，标准化后裁到 [−5,5]。验证侧全程不参与拟合。
3. 使用同样的轨迹窗口和回放接口，优化视角融合层及动作头。SO-101 训练 600 步，仿真训练 900 步。默认批量 64、AdamW、学习率 0.001、梯度范数上限 1。主表采用固定末步，未按验证结果挑检查点。

状态和动作统计量也只从训练分区真实帧计算。快照指纹覆盖相机顺序、元数据、像素、状态、动作和边界。修改任何一个验证像素都会使已有检查点拒绝复评。这是输入一致性检查，不是来源认证。此小型方案将图像和数值加载入内存，大型数据仓库需改为分片缓存。

### 5.2 拼接融合与交叉注意力

拼接方式按固定的相机顺序组织特征，再映射到 32 维并附加关节状态。

\[
z_t=[\tilde q_t\,;\,\operatorname{GELU}(W[f_t^{top};f_t^{side}]+b)].
\]

注意力方式以关节状态产生查询，以每个相机的特征和相机身份嵌入形成 token。每个决策时刻分别执行四头注意力。

\[
Q=W_q\tilde q_t,\quad X_v=W_f f_{t,v}+e_v,\quad
c_t=\operatorname{softmax}(QK^\top/\sqrt{d_k})V,\quad
z_t=[\tilde q_t;c_t].
\]

`VisualPolicy.fuse` 把 B 和 T 合成批量，让注意力只在视角维交流。历史序列由后面的动作模型处理。相机顺序在特征标准化和相机编号中都有含义，部署时不能对调。

仿真实验另有 `anchor=true`。把当前相机特征与本轨迹第 0 帧特征拼接。接近物体后夹爪会遮挡目标，第一帧提供了原场景的历史信息。每个视角的输入由 448 增至 896。首帧只在当前 episode 内取，执行 `reset()` 时必须清空。真实 SO-101 实验未使用首帧锚点。

### 5.3 可选端到端训练

如果研究端到端反向传播，使用 `ImagePolicy`。下面的最小例子直接从原始训练图像反传一次，示范如何联合更新视觉骨干与动作头。它省去了冻结缓存和首帧锚点，与主实验配置不同。

```python
import torch
from robodatakit.vision_corpus import read_corpus
from robodatakit.training_data import fit_stats, Windows, SequenceReplay
from robodatakit.vision_models import build_encoder, VisualPolicy, ImagePolicy

data = read_corpus("lab10")
stats = fit_stats(data.train)
windows = Windows(data.train, stats, history=3, horizon=4)
indices = SequenceReplay(windows, "episode", seed=43).draw(8)
past, _, _ = windows.indices(indices)
q, y, valid = windows.batch(indices)
rgb = torch.from_numpy(data.images)[past].permute(0, 1, 2, 5, 3, 4)
backbone = build_encoder("resnet_tiny", size=64)
policy = VisualPolicy(backbone.out_dim, 2, q.shape[-1], y.shape[-1],
                      3, 4, model="act", fusion="attention")
model = ImagePolicy(backbone, policy)
opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
opt.zero_grad(set_to_none=True)
loss = model.loss(q, rgb, y, valid)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
print(float(loss.detach()), model.predict(q, rgb).shape)
```

## 6　视觉 ACT 与 Diffusion Policy

### 6.1 ACT 风格的动作分块

目标是用最近三帧融合观测预测从当帧起的四条指令。真实任务的指令包含六个位置通道，仿真指令含四个控制量。把多个动作共同建模，可以让模型学习短期的变化趋势。动作分块与潜变量参考 [ACT 论文](https://arxiv.org/abs/2304.13705)。

训练时，`ACTChunk._loss` 将历史特征、填零后的动作和有效掩码送进后验 MLP，得到 8 维高斯分布的均值与对数方差。无效标签在进入后验前就被置零。重参数化及损失为

\[
z=\mu+\exp(\ell/2)\odot\epsilon,\quad \epsilon\sim\mathcal N(0,I),
\qquad
L=\frac{\sum m\lvert\hat a-a\rvert}{D_a\sum m}
+\frac{\beta}{2B}\sum_{b,j}(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}).
\]

其中 \(\beta=0.01\)。历史状态经投影并加时间位置编码，潜变量再作为一个额外 token。四个可学习的动作查询经过一层 Transformer Decoder，从这些 token 中读出各自时距的动作。

```python
import torch

def act_objective(posterior, decode, obs, actions, valid, beta=0.01):
    clean = actions.masked_fill(~valid[..., None], 0)
    data = torch.cat([obs.flatten(1), clean.flatten(1), valid.float()], dim=1)
    mu, logvar = posterior(data).chunk(2, dim=-1)
    logvar = logvar.clamp(-12, 8)
    z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
    err = (decode(obs, z) - clean).abs()
    reconstruction = err.masked_fill(~valid[..., None], 0).sum()
    reconstruction = reconstruction / (valid.sum() * clean.shape[-1])
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
    return reconstruction + beta * kl
```

在线推理没有专家标签，`_predict` 使用先验均值 `z=0`，不调用后验。默认仅执行动作块第一条，下一次根据新图像重新推理。当前模型使用低维融合特征和轻量后验，未复现原论文的完整视觉架构、双臂硬件或训练规模。

### 6.2 条件扩散策略

[Diffusion Policy](https://arxiv.org/abs/2303.04137) 将动作序列作为条件生成目标。这里的条件是关节读数与两路图像的融合历史。给定标准化专家动作块 \(x_0\)，在 k=1…8 中均匀采一个扩散步。采用余弦日程和 [v 参数化](https://arxiv.org/abs/2202.00512)。

\[
\alpha_k=\cos(\pi k/16),\quad \sigma_k=\sin(\pi k/16),
\quad x_k=\alpha_k x_0+\sigma_k\epsilon,\quad v_k=\alpha_k\epsilon-\sigma_k x_0.
\]

时间嵌入、观测历史和带噪动作输入同一个 MLP，回归 v。训练用有效动作位置上的 MSE。这里的 v 是噪声参数化，和关节速度是两种量。动作块中无效位置的干净动作和噪声均置零。

推理从高斯噪声开始，使用 [DDIM](https://arxiv.org/abs/2010.02502) 的无额外噪声反向步。由旋转关系反解干净动作与噪声，无需在最后一层除以零。

```python
import torch

@torch.no_grad()
def sample(velocity, obs, x, alpha, sigma):
    for k in range(len(alpha) - 1, 0, -1):
        step = torch.full((len(x),), k, device=x.device, dtype=torch.long)
        v = velocity(obs, x, step)
        x0 = alpha[k] * x - sigma[k] * v
        noise = sigma[k] * x + alpha[k] * v
        x = alpha[k - 1] * x0 + sigma[k - 1] * noise
    return x
```

`VisionController` 维护独立随机流。每个试验重置到相同的评估种子 1234，试验内部每个决策步用新初始噪声。相同场景和相同权重可以做配对比较。闭环的区间只反映这套固定噪声方案下的场景波动。训练目标不同，不能拿 ACT 的 L1 加 KL 与扩散模型的 v-MSE 直接排名。

### 6.3 重叠动作块的时序集成

同一时刻 t 的命令可以由当下动作块第 0 项、上一块第 1 项、再上一块第 2 项共同预测。把不同起点的第 0 项直接平均会把多个时刻混起来。正确对齐方式是

\[
\bar a_t=
\frac{\sum_{k=0}^{\min(t,H-1)} e^{-0.25k}\,\hat a_{t-k}[k]}
{\sum_{k=0}^{\min(t,H-1)}e^{-0.25k}}.
\]

`examples/temporal_ensemble.py` 用长度为 H 的队列保存预测块。只使用当前和过去的预测。每次 reset 清空队列。权重偏向较新的预测，这个权重是本项目的一个选项。时序集成可能平滑小幅变化，也可能延迟快速开合，需要观测实际接触。

## 7　MuJoCo 双视角抓取怎么实现

### 7.1 场景、动作与示教

完整 XML 内嵌于 `grasp.py`，无需下载外部网格。横向、纵向和竖直方向各一个滑动关节，夹爪左右各一个滑动关节，物体是带自由关节的 4 cm 方块，质量 32 g。位置伺服器驱动五个关节。策略输出四维目标 `[x,y,z,width]`，控制器将开度拆成两个对称的半开度。

```python
import numpy as np
from robodatakit.grasp import LOW, HIGH

def to_actuator_targets(action):
    x, y, z, width = np.clip(action, LOW, HIGH)
    return [x, y, z, width / 2, width / 2]
```

控制周期 100 ms，物理步长 2 ms，每次控制推进 50 个物理子步。方块在 reset 时放置，之后通过桌面接触、摩擦和夹爪运动改变位置。代码没有在抓取时焊接方块或将它直接搬到夹爪上。摄像头为俯视 top 与斜视 oblique，连续渲染同一物理状态，中间不调用 `mj_step`。

专家知道初始方块位置，用途是生成示教和提供上界对照。夹爪初始位姿为 `[0,-0.10,0.145,0.092]` 米。通过一组关键时刻线性插值形成 24 个目标。

| 控制结束步 | 操作 | z 目标 | 开度目标 |
|---:|---|---:|---:|
| 5 | 平移到物体正上方 | 145 mm | 92 mm |
| 10 | 垂直下降 | 24 mm | 92 mm |
| 13 | 两指闭合 | 24 mm | 30 mm |
| 19 | 保持夹紧并抬起 | 145 mm | 30 mm |
| 24 | 稳定保持 | 145 mm | 30 mm |

命令为 30 mm 的内间距和 40 mm 的方块形成夹持压力，物理接触使实际开度不必等于目标开度。状态输入读取实际关节值。方块位置、接触布尔值、抬升高度和成功标签只供专家与评估器使用。所有学习策略共享阶段 t/24，这个固定时间先验使任务比未知时序的真实抓取容易。

### 7.2 一条真正的闭环试验

```python
from robodatakit.grasp import GraspEnv, HORIZON
from robodatakit.vision_corpus import timed_state
from robodatakit.visual import load_visual_policy

policy = load_visual_policy("lab10", "runs/grasp/03-resnet_tiny-act-concat.pt")
with GraspEnv(size=64) as env:
    q = env.reset(seed=2_000_000, shifted=False)
    policy.reset()
    for t in range(HORIZON):
        images = env.observe()
        command = policy(timed_state(q, t), images)
        q, info = env.step(command)
    print(info["success"], info["height"], info["held"])
```

示教与推理都在执行动作之前取当前图像。报告中的回放为了对齐「动作导致的结果」，展示的是执行该动作后取得的图像和高度。即第 1 条控制命令的回放时间是 0.1 秒。离线 SO-101 界面展示决策时刻的原图与同帧指令。需要切换这两个时间约定时，请先检查图下的步号和单位。

### 7.3 成功判定

令 \(h_t=z_{\mathrm{cube},t}-z_{\mathrm{cube},0}\) 为相对稳定初值的高度变化。只看末帧高度可能把抛起、撞飞和瞬时擦过误记为抓取成功。当前实现检查以下条件。

1. 从 MuJoCo 接触几何体对中确认左右两个夹垫同时接触方块，不能把与桌面的接触算进去。
2. 第一次双侧接触后，一旦丢失该接触便记录 `lost=True`。即便之后再次夹住，该试验也未通过此项严格判据。
3. 每个控制周期内 50 个物理子步都要保持双侧接触和至少 0.08 m 的抬升，周期末再核对一次。满足时连续周期计数加 1，否则清零。
4. 只在第 24 个控制周期结束时计算成功。必须连续完成至少 4 个合格周期，且未发生上述接触丢失。合计至少 200 个物理子步，持续 0.4 秒。

```python
def final_success(t, held, lost):
    return t == 24 and held >= 4 and not lost
```

可视化中的接触条描述控制周期末的接触。中途曾短暂失去接触也会触发 `lost`，因此看到末帧接触并不一定合格。该标准衡量稳定夹持抬升，没有检验搬运到指定位置、放置、碰撞安全或接触力是否适合真实设备。

## 8　怎样计算和解释实验结果

### 实验设计

- 仿真 96 条专家轨迹训练、16 条独立轨迹验证，每条 24 帧。常规场景方块 x、y 各在 ±7 cm 内均匀采样。外移场景在 ±10 cm 的正方形内采样，要求至少一个轴的绝对值达到 8 cm。测试 ID 与示教分开。域内与域外使用独立随机子流。
- 对照使用相同的 20 个场景编号，每个域共 20 场。主训练种子为 42，视觉编码器种子为 13，回放随机种子为训练种子加一。不同策略看到相同初始场景，方便逐场统计胜、负、平。
- 真实数据 10 条训练、10 条验证，分区按原始轨迹 ID 和采集关系锁定。原始机器人元数据标签为 `so100_follower`。姿态和动作沿用数据源单位。没有真实执行的动作反馈。
- 首步 MAE 在原单位上计算，每个验证起点、每个动作通道等权。归一化时仿真各轴除以固定目标范围 `[0.29,0.29,0.15,0.07]` 米，SO-101 六轴各除以 100。完整动作块误差只统计存在真实标签的「起点、偏移、动作轴」。单个视角实验也在界面展示两台相机供人检查，只有标记为策略输入的相机进入网络。

### 主结果，训练种子 42

每一行在真实和仿真数据上分别训练，不能把其中一个模型权重装到另一套任务上。

| 配置 | SO-101 首步 MAE ↓ | 仿真首步 MAE，毫米 ↓ | 常规成功 | 外移成功 |
|---|---:|---:|---:|---:|
| 状态 ACT | 2.233 | 1.703 | 9/20 | 0/20 |
| 单顶视残差 ACT | 3.118 | 2.112 | 19/20 | 6/20 |
| 双视角残差 ACT，拼接 | 3.134 | 2.602 | 19/20 | 3/20 |
| 双视角残差 ACT，交叉注意力 | 2.904 | 2.104 | 18/20 | 4/20 |
| 双视角残差扩散 | 5.573 | 4.095 | 1/20 | 0/20 |
| 双视角残差 MLP | 3.627 | 2.128 | 20/20 | 5/20 |
| 双视角轻量 ViT ACT | 3.126 | 2.306 | 17/20 | 4/20 |

专家两组各 20/20，保持张开的对照两组各 0/20。双摄像头 ACT 的常规 19/20 对应 Wilson 95% 区间约 76.4%–99.1%。20/20 的下界也只有约 83.9%。报告采用 [Wilson 比例置信区间](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)。对成功数 k、试验数 n，令 \(\hat p=k/n\)、\(z=1.96\)，计算

\[
CI = \frac{\hat p+z^2/(2n) \pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
\]

这些区间描述固定策略在给定场景分布中的成功率。不能把它们当成跨训练种子的误差条，也不能把相同 20 个场景的反复执行算成全新场景。

### 配对复验，训练种子 42、43、44

```bash
python examples/paired_grasp.py lab10 > paired.json
python examples/temporal_ensemble.py lab10 \
  --checkpoint runs/grasp/05-resnet_tiny-diffusion-concat.pt > temporal.json
```

对 ACT 固定每个变体的编码器种子和评估场景，只改变动作模型初始化和训练采样。表中为 3 次成功比例的均值与样本标准差，标准差以百分点计。

| ACT 输入 | 常规均值 ± 标准差 | 外移均值 ± 标准差 | 三次外移成功数，每次 20 场 |
|---|---:|---:|---|
| 关节状态与阶段 | 21.7% ± 22.5 | 0% ± 0 | 0、0、0 |
| 状态与顶视 | 93.3% ± 2.9 | 40.0% ± 13.2 | 6、11、7 |
| 状态与双视角拼接 | 95.0% ± 0 | 25.0% ± 17.3 | 3、3、9 |

双视角相对单视角在外移场景的逐对胜、负、平依次为 1/4/15、1/9/10 和 5/3/12。差异方向随种子变化。可以说本任务中图像能补足状态里没有的目标位置信息，无法断言增加摄像头一定能提升泛化。若要定位原因，应把斜视单摄像头、遮挡强度、相机位姿变化和像素旁路分别作为消融变量。

### 为什么关注扩散策略的丢失接触次数

首轮常规任务中，扩散模型 19 场曾双侧接触，其中 18 场之后失去接触，最终只成功 1 场。接触记录把问题缩小到稳定夹持阶段，但未直接证明某个网络结构是原因。

补充实验复用原扩散检查点，改变控制器的时序集成方式，换成场景编号 3,000,000…3,000,019。两个域上，直接执行首条动作各成功 0/20，集成后各成功 6/20，均为 6 胜、0 负、14 平。常规场景中曾接触的 20 场里，失去接触的次数从 20 降至 14。集成后依然只有 30% 成功，95% Wilson 区间约 14.5%–51.9%。这个结果来自一份固定权重和噪声序列，不能外推为算法的普遍提升。

### SO-101 的结论边界

在这 10 条真实训练轨迹、64 像素图像和固定训练预算下，视觉模型没有超过状态 ACT 的首步指令预测精度。可能的原因包括当前动作与当前关节读数高度相关、图像分辨率有限或视觉特征过拟合。当前对照没有分离这些原因。若要声称提高了真实抓取成功率，需要在独立物体、光照和初始位置上进行真机闭环测试。

## 9　复现、维护与排错

```bash
python -m pip install -c reference/vision-py312.txt ".[analysis,curate,train,vision,sim,dev]"
python -m pip check
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

本地运行已覆盖未来图像拦截、当前与源时钟错位、跨分片窗口、隐藏相机隔离、编码器反向传播、验证像素变更、检查点复评、重新抓取判定、释放和负对照。视觉与物理依赖缺失时部分测试会跳过。主实验中的每个检查点都重新加载验证过。不同 CPU、渲染后端或库版本可能导致像素和浮点数变化，必要时请用实验包附带的快照复评。

| 现象 | 优先检查 |
|---|---|
| `missing video clock lineage` | 确认传入的是含 `curation.json`、`train`、`validation` 的导出根目录，视频来源字段完整 |
| `no causal image` 或 `stale image` | 检查相机起始时间、源 PTS、控制时钟和重编码顺序，不要向前借用未来帧 |
| `dataset fingerprint differs` | 使用训练时的同一份快照，核对相机顺序、分区和图像字节 |
| 末帧够高却失败 | 查看双侧接触是否曾中断、最后四个周期中的每个物理子步是否合格 |
| 状态模型离线误差小却抓不到 | 区分专家轨迹里隐含的目标信息与模型自己造成的状态分布，核对首步可观测性 |

后续的格式转换、VLM 和工程化计划见 `ROADMAP.md`。可在仓库的 Actions 页面查看持续集成结果。真实机械臂部署和生产级数据服务均不在本实验范围。
