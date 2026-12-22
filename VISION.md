# RoboDataKit v1.0 · 预测得更准，为什么反而抓得更少？

把方块放在夹爪左侧，做一次抓取。把方块移到右侧，让夹爪回到原位。两次试验开始时，夹爪的坐标、开度和动作阶段完全相同。它该往哪边走？

[二维到达任务](TRAINING.md)直接告诉控制器目标坐标。这一次，只有生成示教的专家能直接读取方块坐标。专家一旦开始移动，夹爪走过的路径就透露了目标方向。因此，模型可以沿着专家走过的路径，准确预测下一条指令。可当它自己控制夹爪时，第一步就要选方向。

我们在物理模拟器 MuJoCo 中训练三种策略。策略根据当前观测及其历史决定下一条指令。三种策略都能读到夹爪位置、开度和已用时间占整个试验的比例，合称**状态**。其中两种还能看到摄像头画面。所有策略学习同一批 96 条示教，再接受两种检验。

- **离线预测**。给定 16 条独立示教，在每个决策时刻，比较模型与专家对三个位置坐标和开度的下一条指令，取绝对误差的平均值。
- **闭环抓取**。让策略连续控制 24 步，每一步都观察自己上一步造成的结果。在训练区域内外各选 20 个方块位置，所有策略面对相同的场景。两指一旦同时夹住方块，就要保持接触，并在最后 0.4 秒内始终将方块抬高至少 8 厘米。

| 策略观察到的信息 | 指令平均绝对误差 | 训练区域内成功率 | 训练区域外成功率 |
|---|---:|---:|---:|
| 夹爪状态 | **1.64 毫米** | 21.7% | 0.0% |
| 状态和俯视图 | 2.03 毫米 | 93.3% | **40.0%** |
| 状态、俯视图和斜视图 | 2.52 毫米 | **95.0%** | 25.0% |

表中列出三次训练的平均值。**三次训练中，预测专家指令最准的策略在自主抓取时成功率都最低。** 俯视图在夹爪移动前就提供了目标位置线索。加入这一路画面后，常规场景的平均成功率从 21.7% 升至 93.3%。第二台相机的作用则随测试位置和训练过程而变。

这组差异把问题引向数据本身。模型做决定时究竟能看到哪一帧？画面中哪些信息能保留到动作预测阶段？当夹爪真的动起来，怎样判断它抓稳了方块？

## 1. 复现一次抓取

### 准备模拟器与训练环境

在仓库根目录运行以下 Bash 命令。参考环境使用 Python 3.12、PyTorch 2.8.0、torchvision 0.23.0、MuJoCo 3.3.7 和 PyAV 15.1.0。主实验用处理器训练轻量模型，摄像头生成 64×64 像素的彩色图像。

MuJoCo 通过 OpenGL 绘制相机画面。macOS 可使用本地离屏渲染。无显示器的 Linux 机器可安装 OSMesa 和 GLFW，在运行命令前设置 `export MUJOCO_GL=osmesa` 与 `export PYOPENGL_PLATFORM=osmesa`。已配置 EGL 的机器也可使用对应后端。详见 [MuJoCo 渲染接口](https://mujoco.readthedocs.io/en/3.3.7/python.html)。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/vision-py312.txt ".[vision,sim,curate,dev]"
python -m pip check
robodatakit grasp-demo --output lab10
robodatakit vision-train lab10 --plan examples/vision_grasp.json --output runs/grasp
```

打开 `runs/grasp/report.html`，选择实验 03。点击高度曲线，观察同一时刻的两幅图像、手指接触状态和持续抬升时间。切换「常规场景」与「偏移场景」，比较方块在训练区域内外的表现。回放展示每组第一场试验，成功率和失败明细则覆盖整组 20 场。

![同一时刻的俯视图、斜视图与方块高度曲线。橙色虚线标出 8 厘米的抬升要求。](docs/grasp-evaluation.png)

这份交互报告对应一次训练，随机种子为 42。随机种子决定模型初始化和训练抽样。开篇表格来自第 8 节的配对实验，三次训练分别使用 42、43 和 44。

### 用真实机械臂的双相机记录预测指令

在模拟器中，我们可以观察策略执行后的新状态。对于 SO-101 机械臂的真实记录，我们使用其中的图像和关节读数，检验模型对专家指令的预测。

原始数据来自 [LeRobot SO-101 Pick & Place 固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。按[筛选教程](CURATION.md)的 SO-101 示例生成 `curated-so101`，其中应包含分区、视频时钟和帧级来源。结构参考 [LeRobot v3 文档](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)。

```bash
robodatakit vision-prepare curated-so101 --size 64 --output lab10-so
robodatakit vision-train lab10-so --plan examples/vision_so.json --output runs/so
```

`lab10` 和 `lab10-so` 各保存一份数据快照，包含处理好的图像和数值。后续训练可以复用相应的快照。每次请为报告选择输入目录以外的新路径。

### 把训练好的策略放进新场景

先复评原来的场景，再更换试验种子，比较每组 50 个新场景中的表现。下面加载实验 03 保存的模型文件，即检查点。

```bash
robodatakit vision-eval lab10 \
  --checkpoint runs/grasp/03-resnet_tiny-act-concat.pt \
  --output runs/recheck

robodatakit vision-eval lab10 \
  --checkpoint runs/grasp/03-resnet_tiny-act-concat.pt \
  --trials 50 --trial-seed 4000000 --output runs/fresh
```

`vision-eval` 读取检查点里的模型、图像编码器、标准化参数、配置、训练记录和数据指纹，生成新的评估报告。程序用 `weights_only=True` 读取文件，请选择来源可信的检查点。视觉检查点保存推理和复评所需的数据。第 0.9 版的状态模型还保存了优化器，因此可以续训。

## 2. 一条指令怎样从画面中产生？

先按时间找出决策时刻可用的画面，再把每张图像变成一组数值特征。策略把不同视角的特征与关节读数合并，预测一小段指令。控制器执行第一条，接收下一帧，重新开始。这条路径也决定了各模块的分工。

| 层 | 文件 | 关键职责 |
|---|---|---|
| 入口 | `vision_cli.py` | 注册 `grasp-demo`、`vision-prepare`、`vision-train`、`vision-eval` |
| 原始数据 | `vision_data.py` | 逐分片解码、核对时钟、检查帧龄、等比缩放彩色图像 |
| 快照 | `vision_corpus.py` | 统一真实与仿真的读数、图像顺序、分区编号和指纹 |
| 序列 | `training_data.py` | 构造不跨轨迹的历史和动作窗口，按轨迹或按帧采样 |
| 视觉 | `vision_models.py` | 提取图像特征，合并相机视角与关节状态 |
| 预训练与缓存 | `vision_features.py` | 单帧动作监督、冻结、视角级标准化、首帧特征 |
| 策略 | `bc_models.py`、`visual.py` | 根据融合后的历史预测动作，保存模型与运行记录 |
| 推理 | `vision_inference.py` | 滚动历史、动作反标准化、第一动作反馈 |
| 仿真 | `grasp.py`、`vision_rollout.py` | 搭建场景、模拟接触、渲染两路画面、判定抓取结果 |
| 交互 | `vision.html` | 轨迹回放、离线预测、接触诊断、训练曲线 |
| 实验 | `examples/paired_grasp.py`、`temporal_ensemble.py`、`probe_backbones.py` | 多种子配对、时序集成、标准预训练特征验证 |

数据快照由清单 `manifest.json` 和 NumPy 数组文件 `dataset.npz` 组成。后者保存训练集的状态 `train_q`、动作 `train_u`、图像 `train_images`、轨迹长度 `train_lengths`，以及验证集的对应数组和元数据。要让一行图像和同一行关节读数描述同一次决策，首先要对齐时钟。

## 3. 该把哪一帧交给策略？

### 同时检查原始视频和导出视频的时钟

假设机器人在第 99 毫秒做决定，摄像头在第 67 和 100 毫秒各有一帧。后一帧只相差 1 毫秒，决策时却还没有出现。训练器应选择第 67 毫秒的画面，再判断 32 毫秒的延迟是否在允许范围内。

视频用呈现时间戳（PTS）标记每一帧的播放时间。按新的固定帧率导出视频会重新分配这些时间戳。一帧在新视频里可能排在指令之前，在原始记录里却出现在指令之后。因此，[导出器](CURATION.md)保留了原始时钟。

记相机 v 第 j 帧的呈现时间为 p，决策时间为 t。上标 out 对应当前视频，src 对应原始记录。选择两套时钟都允许的最新一帧。

$$
j_v(t)=\max\{j:p^{out}_{v,j}\le t^{out}+\epsilon,\quad
p^{src}_{v,j}\le t^{src}+\epsilon\}.
$$

容差 $\epsilon=1\,\mu s$ 仅用于时间表示误差。按轨迹切出独立的左闭右开区间后，可以对两个单调数组分别二分查找，取两个上界中的较小值。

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

[`_causal_indices`](robodatakit/vision_data.py) 同时处理整条轨迹，并检查时间戳的单调性。`_clip` 对照来源表核实解码后的呈现时间，去掉从关键帧开始预读的部分。程序默认允许一帧相机周期的延迟。如果首帧缺少历史、时钟记录不全、画面过旧或分片边界冲突，程序会指出问题并停止。报告分别统计复用、丢弃和源时钟超前的帧数。

SO-101 的上方和侧面摄像头都以 30 Hz 拍摄。两路各有 2,567 个训练时刻和 2,251 个验证时刻，共 9,636 张图像。两路记录均无丢弃、丢失或复用，文件内时间戳的最大舍入残差约 0.445 微秒。若要进一步测量曝光和电机采样之间的实际时差，还需要硬件时钟记录。

### 从单帧组成时间窗口

每张 640×480 的图像等比缩至 64×48，上下各填 8 像素。每个像素有红、绿、蓝三个通道（RGB）。下表用 N 表示帧数，V 表示相机数，S 表示图像边长，F 表示特征维数。一批 B 个样本各含 T 帧历史和 H 步目标，状态和动作的维数分别为 Dq 和 Da。

| 变量 | 形状 | 约定 |
|---|---|---|
| 离线 RGB | `[N,V,S,S,3]` | uint8，帧在轨迹内顺序排列 |
| 编码器输入 | `[B×T×V,3,S,S]` | 先把视角与时间放进批量维 |
| 历史状态 | `[B,T,Dq]` | 观测截至 t |
| 相机特征 | `[B,T,V,F]` | 每台相机一个向量，视角顺序固定 |
| 目标动作 | `[B,H,Da]` | 从当帧动作开始 |
| 有效掩码 | `[B,H]` | 只对真实目标计入损失 |

实验的历史 T=3，预测 H=4。若轨迹只剩两步，目标掩码为 `[1,1,0,0]`，末尾不从下一条轨迹补动作。历史不足时重复本轨迹首帧。在 SO-101 中 Dq=Da=6。仿真状态为 x、y、z、夹爪开度、已知控制阶段 t/24，动作是四个绝对位置目标。

## 4. 怎样保留方块在画面里的位置？

### 4.1 两台相机共用一个编码器

编码器把每幅图像变成固定长度的向量。两路画面共享参数，融合时再用固定顺序或相机编号区分视角。下面把 8 个样本、3 个时刻、2 个视角合成 48 张图一次编码，再恢复原来的组织方式。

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

### 4.2 保留空间网格的残差网络

[残差网络（ResNet）](https://arxiv.org/abs/1512.03385) 把卷积分支 F 的输出与输入的投影相加，再经过高斯误差线性单元（GELU）激活。投影矩阵让两条路径的输出形状一致。

$$
y=\operatorname{GELU}(F(x)+W_s x).
$$

`ResidualBlock` 在主分支依次使用 3×3 卷积、分组归一化、GELU、第二次卷积和分组归一化。捷径用步幅为 2 的 1×1 卷积。`TinyResNet` 经过入口卷积和三次残差下采样，保留 `16×4×4` 特征。抓取需要位置，直接全局平均可能抹掉方块在左边还是右边的线索。

### 4.3 视觉 Transformer

[视觉 Transformer（ViT）](https://arxiv.org/abs/2010.11929) 先把图像切成小块，为每块生成一个向量，再加入位置编码。64×64 的图像按 16×16 分块，得到 16 个向量，称为图像标记（token）。本项目用卷积的 `kernel_size=stride=16` 一次完成分块和线性投影。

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

轻量实现保留全部位置 token，恢复为 `16×4×4`。两种轻量编码器都附加 `3×8×8` 的 RGB 缩略特征，总维数 256+192=448。这条直接保留缩略图的像素旁路能提供空间线索，也可能让策略依赖背景。若研究纯骨干贡献，可以在 `build_encoder` 传入 `rgb_skip=False` 进行单独对照。

### 4.4 比较在 ImageNet 图像集上预训练的编码器

已实现 [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 和 [ViT-B/16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html) 的本地权重入口。先载入含分类层的完整参数，随后用 `Identity` 替换分类层，直接读取分类前的向量。图像插值到 224×224，并应用 ImageNet 均值与标准差。放大 64×64 不会恢复已经丢失的纹理。

在 8 个等间隔的真实验证时刻上，两台相机共 16 张图，实际载入官方 ImageNet-1K V1 权重并执行前向计算。输出如下。

| 编码器 | 张量形状 | 同一时刻两台相机特征的平均余弦相似度 |
|---|---|---:|
| ResNet-18 | `[8,2,512]` | 0.7882 |
| ViT-B/16 | `[8,2,768]` | 0.4965 |

余弦相似度衡量同一时刻两个视角的特征方向有多接近。要比较这些特征对动作的帮助，还需把它们送进策略。主实验用轻量编码器，下列可选实验则用 torchvision 提供的预训练参数，在 SO-101 上训练和验证。探针脚本会检查下载文件的完整性。

```bash
mkdir -p weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o weights/resnet18.pth
curl -fL https://download.pytorch.org/models/vit_b_16-c867db91.pth -o weights/vit.pth
python examples/probe_backbones.py lab10-so --resnet18 weights/resnet18.pth --vit-b-16 weights/vit.pth
robodatakit vision-train lab10-so --plan examples/vision_pretrained.json \
  --resnet18 weights/resnet18.pth --vit-b-16 weights/vit.pth --output runs/large
```

## 5. 怎样把图像特征和关节状态放在一起？

### 5.1 固定视觉表示，比较不同策略

如果每种策略都同时改变图像编码器，就很难单独解释动作模型的贡献。主实验先训练图像编码器，再固定它的参数，供使用相同视角和编码器的策略共享。

1. 每次更新从训练分区随机抽 32 个时刻，每个时刻从启用的视角随机选一台相机。编码器加临时线性头，仅从当前图像回归当前标准化专家动作。训练 220 次更新。单视角实验从这一步起就只用俯视图。
2. 丢弃临时头，冻结编码器，进入 `eval()`。分别提取训练、验证特征。每个相机、每一维特征单独计算训练集均值和标准差。标准差下限为 0.01，标准化后裁到 [−5,5]。验证侧全程不参与拟合。
3. 使用同样的轨迹窗口和回放接口，优化视角融合层及动作头。SO-101 训练 600 步，仿真训练 900 步。默认批量 64、AdamW、学习率 0.001、梯度范数上限 1。主表采用固定末步的模型。

状态和动作统计量也只从训练分区真实帧计算。快照指纹覆盖相机顺序、元数据、像素、状态、动作和边界。修改任何一个验证像素都会使已有检查点拒绝复评。本实验把图像和数值一起放入内存。数据量超过内存时，可以按分片缓存特征，并逐片核对来源。

### 5.2 拼接融合与交叉注意力

现在，每个时刻有标准化状态和各台相机的特征。最直接的方法是按固定顺序拼接图像特征，映射到 32 维，再与状态拼接。下式用分隔符表示向量拼接。

$$
z_t=[\tilde q_t\,;\,\operatorname{GELU}(W[f_t^{top};f_t^{side}]+b)].
$$

另一种方法是让关节状态决定关注哪台相机。模型把状态变成查询 Q，给每台相机的图像向量加上身份编码，得到 X。每个注意力头把 X 投影为键 K 和值 V，先用查询与键的相似度计算权重，再对值加权求和。下式写出单头计算，实际模型合并四个头的结果。

$$
Q=W_q\tilde q_t,\quad X_v=W_f f_{t,v}+e_v,\quad
c_t=\operatorname{softmax}(QK^\top/\sqrt{d_k})V,\quad
z_t=[\tilde q_t;c_t].
$$

`VisualPolicy.fuse` 把 B 和 T 合成批量，让注意力只在视角维交流。历史序列由后面的动作模型处理。相机顺序在特征标准化和相机编号中都有含义，部署时不能对调。

仿真实验另有 `anchor=true`。把当前相机特征与本轨迹第 0 帧特征拼接。接近物体后夹爪会遮挡目标，第一帧提供了原场景的历史信息。每个视角的输入由 448 增至 896。首帧只在当前轨迹内取，执行 `reset()` 时必须清空。真实 SO-101 实验未使用首帧锚点。

### 5.3 可选端到端训练

如果希望动作预测误差直接改变图像编码器，可以使用 `ImagePolicy`。下面用 8 个窗口联合更新一次编码器和动作模型。模型采用动作分块 Transformer（ACT），一次预测连续四条指令。这个示例直接读取图像，省去特征缓存和首帧锚点。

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

## 6. 怎样把融合后的观测变成连续指令？

### 6.1 ACT 风格的动作分块

目标是用最近三帧融合观测预测从当帧起的四条指令。真实任务的指令包含六个位置通道，仿真指令含四个控制量。把多个动作共同建模，可以让模型学习短期的变化趋势。动作分块与潜变量参考 [ACT 论文](https://arxiv.org/abs/2304.13705)。

训练时，`ACTChunk._loss` 将历史特征、填零后的动作和有效掩码送进多层感知机（MLP），得到 8 维高斯分布的均值与对数方差。无效标签在进入后验前就被置零。下式中的 ℓ 表示对数方差。训练先从这个分布采样潜变量 z，再计算动作重建误差和潜变量分布偏离标准正态分布的代价。

$$
z=\mu+\exp(\ell/2)\odot\epsilon,\quad \epsilon\sim\mathcal N(0,I),
\qquad
L=\frac{\sum m\lvert\hat a-a\rvert}{D_a\sum m}
+\frac{\beta}{2B}\sum_{b,j}(\mu_{bj}^2+e^{\ell_{bj}}-1-\ell_{bj}).
$$

其中 $\beta=0.01$。历史状态经投影并加时间位置编码，潜变量再作为一个额外 token。四个可学习的动作查询经过一层 Transformer Decoder，从这些 token 中读出各自时距的动作。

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

执行时，`_predict` 使用先验均值 `z=0`。控制器默认只执行动作块的第一条指令，随后观察夹爪的新位置，根据新画面再预测四条。

### 6.2 条件扩散策略

[Diffusion Policy](https://arxiv.org/abs/2303.04137) 将动作序列作为条件生成目标。这里的条件是关节读数与两路图像的融合历史。给定标准化专家动作块 $x_0$，在 k=1…8 中均匀采一个扩散步。采用余弦日程和 [v 参数化](https://arxiv.org/abs/2202.00512)。

$$
\alpha_k=\cos(\pi k/16),\quad \sigma_k=\sin(\pi k/16),
\quad x_k=\alpha_k x_0+\sigma_k\epsilon,\quad v_k=\alpha_k\epsilon-\sigma_k x_0.
$$

时间嵌入、观测历史和带噪动作输入同一个 MLP，回归 v。训练计算有效动作位置上的均方误差。这里的 v 是由噪声和原始动作构成的训练目标。动作块中无效位置的干净动作和噪声均置零。

推理从高斯噪声开始，使用[去噪扩散隐式模型（DDIM）](https://arxiv.org/abs/2010.02502)的确定性更新。利用旋转关系反解干净动作与噪声，即使最后一层的余弦系数趋近于零，也能直接计算。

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

`VisionController` 维护独立随机流。每个试验重置到相同的评估种子 1234，试验内部每个决策步用新初始噪声。相同场景和相同权重可以做配对比较。闭环的区间只反映这套固定噪声方案下的场景波动。ACT 和扩散模型分别优化重建与去噪目标。为比较两者，评估器统一测量原单位下的指令误差和抓取成功率。

### 6.3 重叠动作块的时序集成

既然每次预测四条指令，过去的预测也能参与当前决策。同一时刻 t 的命令可以由当下动作块第 0 项、上一块第 1 项、再上一块第 2 项共同预测。把不同起点的第 0 项直接平均会把多个时刻混起来。正确对齐方式是

$$
\bar a_t=
\frac{\sum_{k=0}^{\min(t,H-1)} e^{-0.25k}\,\hat a_{t-k}[k]}
{\sum_{k=0}^{\min(t,H-1)}e^{-0.25k}}.
$$

`examples/temporal_ensemble.py` 用长度为 H 的队列保存预测块。只使用当前和过去的预测。每次 reset 清空队列。权重偏向较新的预测，这个权重是本项目的一个选项。平滑动作也可能推迟闭合时刻。要知道手指是否及时夹稳方块，下一步需要观察接触过程。

## 7. 从指令到接触，怎样判定一次抓取？

### 7.1 场景、动作与示教

[`grasp.py`](robodatakit/grasp.py) 内嵌了模拟器所需的全部场景描述。横向、纵向和竖直方向各一个滑动关节，夹爪左右各一个滑动关节，物体是带自由关节的 4 cm 方块，质量 32 g。位置伺服器驱动五个关节。策略输出四维目标 `[x,y,z,width]`，控制器将开度拆成两个对称的半开度。

```python
import numpy as np
from robodatakit.grasp import LOW, HIGH

def to_actuator_targets(action):
    x, y, z, width = np.clip(action, LOW, HIGH)
    return [x, y, z, width / 2, width / 2]
```

控制周期 100 ms，物理步长 2 ms，每次控制推进 50 个物理子步。方块在 reset 时放置，之后通过桌面接触、摩擦和夹爪运动改变位置。摄像头为俯视 top 与斜视 oblique，连续渲染同一物理状态，中间不调用 `mj_step`。

专家知道初始方块位置，用途是生成示教和提供上界对照。夹爪初始位姿为 `[0,-0.10,0.145,0.092]` 米。通过一组关键时刻线性插值形成 24 个目标。

| 控制结束步 | 操作 | z 目标 | 开度目标 |
|---:|---|---:|---:|
| 5 | 平移到物体正上方 | 145 mm | 92 mm |
| 10 | 垂直下降 | 24 mm | 92 mm |
| 13 | 两指闭合 | 24 mm | 30 mm |
| 19 | 保持夹紧并抬起 | 145 mm | 30 mm |
| 24 | 稳定保持 | 145 mm | 30 mm |

命令为 30 mm 的内间距和 40 mm 的方块形成夹持压力，物理接触使实际开度不必等于目标开度。状态输入读取实际关节值。方块位置、接触布尔值、抬升高度和成功标签只供专家与评估器使用。所有学习策略共享阶段 t/24，这个固定时间先验使任务比未知时序的真实抓取容易。

### 7.2 让夹爪自主执行 24 步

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

令 $h_t=z_{\mathrm{cube},t}-z_{\mathrm{cube},0}$ 为相对稳定初值的高度变化。只看末帧高度可能把抛起、撞飞和瞬时擦过误记为抓取成功。当前实现检查以下条件。

1. 从 MuJoCo 接触几何体对中确认左右两个夹垫同时接触方块，不能把与桌面的接触算进去。
2. 第一次双侧接触后，一旦丢失该接触便记录 `lost=True`。即便之后再次夹住，该试验也未通过此项严格判据。
3. 每个控制周期内 50 个物理子步都要保持双侧接触和至少 0.08 m 的抬升，周期末再核对一次。满足时连续周期计数加 1，否则清零。
4. 只在第 24 个控制周期结束时计算成功。必须连续完成至少 4 个合格周期，且未发生上述接触丢失。合计至少 200 个物理子步，持续 0.4 秒。

```python
def final_success(t, held, lost):
    return t == 24 and held >= 4 and not lost
```

可视化中的接触条描述控制周期末的接触。中途曾短暂失去接触也会触发 `lost`，因此看到末帧接触并不一定合格。因此，报告同时保留每个周期结束时的接触状态与整次试验的丢失接触记录，便于解释末帧高度相近的两次试验为什么得到不同判定。

## 8. 预测误差与抓取结果如何对应？

### 两项任务各测什么

- 仿真 96 条专家轨迹训练、16 条独立轨迹验证，每条 24 帧。常规场景方块 x、y 各在 ±7 cm 内均匀采样。外移场景在 ±10 cm 的正方形内采样，要求至少一个轴的绝对值达到 8 cm。测试场景使用独立于示教的编号。常规与外移场景分别使用独立的随机序列。
- 对照使用相同的 20 个场景编号，每组共 20 场。主训练种子为 42，视觉编码器种子为 13，回放随机种子为训练种子加一。不同策略看到相同初始场景，方便逐场统计胜、负、平。
- 真实数据 10 条训练、10 条验证，分区按原始轨迹编号和采集关系锁定。原始机器人元数据标签为 `so100_follower`。关节状态和动作沿用数据源单位，用于离线比较。
- 首步指每个决策点预测的动作块中的第一条指令。首步平均绝对误差（MAE）在原单位上计算，每个验证起点、每个动作通道等权。归一化时仿真各轴除以固定目标范围 `[0.29,0.29,0.15,0.07]` 米，SO-101 六轴各除以 100。完整动作块误差只统计存在真实标签的「起点、偏移、动作轴」。单个视角实验也在界面展示两台相机供人检查，只有标记为策略输入的相机进入网络。

### 主结果，训练种子 42

每一行都对应两个独立训练的模型。左侧误差来自真实机械臂记录，右侧误差和两列抓取结果来自仿真。这里的单次结果可以直接对照第 1 节的交互报告。

| 配置 | SO-101 首步 MAE ↓ | 仿真首步 MAE，毫米 ↓ | 常规成功 | 外移成功 |
|---|---:|---:|---:|---:|
| 状态 ACT | 2.233 | 1.703 | 9/20 | 0/20 |
| 俯视单相机残差 ACT | 3.118 | 2.112 | 19/20 | 6/20 |
| 双视角残差 ACT，拼接 | 3.134 | 2.602 | 19/20 | 3/20 |
| 双视角残差 ACT，交叉注意力 | 2.904 | 2.104 | 18/20 | 4/20 |
| 双视角残差扩散 | 5.573 | 4.095 | 1/20 | 0/20 |
| 双视角残差 MLP | 3.627 | 2.128 | 20/20 | 5/20 |
| 双视角轻量 ViT ACT | 3.126 | 2.306 | 17/20 | 4/20 |

专家两组各 20/20，保持张开的对照两组各 0/20。双视角拼接 ACT 的常规 19/20 对应 Wilson 95% 区间约 76.4%–99.1%。20/20 的下界也只有约 83.9%。报告采用 [Wilson 比例置信区间（CI）](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)。对成功数 k、试验数 n，令 $\hat p=k/n$、$z=1.96$，计算

$$
CI = \frac{\hat p+z^2/(2n) \pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

这个区间反映固定模型面对不同场景时的抽样波动。若想知道更换模型初始化和训练样本顺序后，预测误差与抓取结果的关系是否依然成立，还需要重新训练。

### 三次配对实验，训练种子 42、43、44

[配对脚本](examples/paired_grasp.py)固定图像编码器的随机种子和评估场景，用三个种子分别训练三种 ACT 策略。每个种子下，同一个方块位置都有三个可直接比较的结果。

```bash
python examples/paired_grasp.py lab10 > paired.json
```

下表的成功率取三次训练的均值，± 后为样本标准差，单位为百分点。最后一列按训练种子顺序列出每次在外移场景中的成功次数。

| ACT 输入 | 常规均值 ± 标准差 | 外移均值 ± 标准差 | 三次外移成功数，每次 20 场 |
|---|---:|---:|---|
| 关节状态与阶段 | 21.7% ± 22.5 | 0% ± 0 | 0、0、0 |
| 状态与俯视图 | 93.3% ± 2.9 | 40.0% ± 13.2 | 6、11、7 |
| 状态与双视角拼接 | 95.0% ± 0 | 25.0% ± 17.3 | 3、3、9 |

开篇的表格同时列出了这三次训练的平均成功率和平均指令误差。以下代码从结果文件重算每一行。仿真指令以米为单位，乘以 1,000 后得到毫米。`state`、`single`、`dual` 分别表示只用状态、加入俯视图、加入两个视角。

```python
import json
from pathlib import Path
from statistics import mean

runs = json.loads(Path("paired.json").read_text(encoding="utf-8"))["per_seed"]
for policy in ("state", "single", "dual"):
    error_mm = 1000 * mean(r["offline"][policy]["mae"] for r in runs)
    inside = mean(r["in_domain"]["rates"][policy] for r in runs)
    outside = mean(r["shifted"]["rates"][policy] for r in runs)
    print(f"{policy}: {error_mm:.2f} mm, {inside:.1%}, {outside:.1%}")
```

只看状态的策略在三次常规测试中分别成功 9、4、0 次。第 1 节报告中的 9/20（45%）来自第一次训练，开篇的 21.7% 则是三个比例的均值。这里始终只有 20 个常规测试位置。

### 第二台摄像头带来了什么？

在外移场景中，逐个位置比较双视角和单视角。只有双视角成功记一胜，只有单视角成功记一负，其余记平。三次训练的胜、负、平分别为 1/4/15、1/9/10 和 5/3/12。双视角前两次落后，第三次领先。相较之下，加入第一台俯视相机在三次训练中都提高了两组场景的成功率。

### 如果夹爪已经碰到方块，为什么仍会失败？

在种子 42 的常规场景中，扩散策略有 19 场实现双侧接触，其中 18 场随后失去接触，最终只有 1 场成功。接触记录把问题定位到夹稳和抬升阶段。我们因此固定扩散模型的权重，比较直接执行首条指令与第 6 节介绍的时序集成。

```bash
python examples/temporal_ensemble.py lab10 \
  --checkpoint runs/grasp/05-resnet_tiny-diffusion-concat.pt > temporal.json
```

两种执行方式共用一组新场景，编号为 3,000,000 至 3,000,019，并固定推理噪声。在常规和外移两组中，直接执行首条动作各成功 0/20，集成后各成功 6/20，逐对比较都是 6 胜、0 负、14 平。常规场景中曾接触的 20 场里，失去接触的次数从 20 降至 14。集成后的成功率为 30%，Wilson 95% 区间约为 14.5%–51.9%。

### 换成真实机械臂，预测结果怎样？

SO-101 的 10 条训练轨迹使用 64×64 的图像。在相同训练预算下，只用关节状态的 ACT 首步误差最低，为 2.233 个记录单位。这个结果衡量的是沿专家路径预测位置指令的能力。要评价真实抓取，还需在不同物体、光照和初始位置下让策略自主执行，并记录夹持与抬升过程。

## 9. 如何复核一条实验记录？

```bash
python -m pip install -c reference/vision-py312.txt ".[analysis,curate,train,vision,sim,dev]"
python -m pip check
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

测试沿着数据流检查三个环节。输入端验证图像时间、跨分片窗口和隐藏视角隔离。训练端检查编码器反向传播、验证像素变更和检查点复评。模拟端用释放、重新抓取和始终张开的夹爪检查成功判据。

复查同一次实验时，保留训练使用的数据快照、配置和检查点。不同处理器、渲染后端和库版本可能改变像素或浮点运算结果。若测试显示跳过，先核对视觉与物理依赖。

| 现象 | 优先检查 |
|---|---|
| `missing video clock lineage` | 确认传入的是含 `curation.json`、`train`、`validation` 的导出根目录，视频来源字段完整 |
| `no causal image` 或 `stale image` | 检查相机起始时间、源 PTS、控制时钟和重编码顺序，不要向前借用未来帧 |
| `dataset fingerprint differs` | 使用训练时的同一份快照，核对相机顺序、分区和图像字节 |
| 末帧够高却失败 | 查看双侧接触是否曾中断、最后四个周期中的每个物理子步是否合格 |
| 状态模型离线误差小却抓不到 | 区分专家轨迹里隐含的目标信息与模型自己造成的状态分布，核对首步可观测性 |

回到最初的两个方块位置。沿着专家轨迹预测下一步时，模型已经看到了专家选定的方向。轮到夹爪自己选择方向，俯视图让它在第一步之前就能看见方块。再往后，即使方向正确，接触也可能中断。把决策前的画面、发出的指令和动作后的接触放在同一条时间线上，才能分清机器人究竟在哪一步错过了方块。

如果相机和控制器把这条时间线分开记录，怎样保证模型看到的仍是决策前的画面？[下一章用一条双相机示教，在 HDF5 与 LeRobot 之间做一次往返](CONVERSION.md)。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
