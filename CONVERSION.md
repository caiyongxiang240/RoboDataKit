# RoboDataKit v1.1 · 换一种格式，机器人看到的还是同一帧吗？

在[上一章的抓取实验](VISION.md)里，夹爪要先看见方块，再决定往哪里移动。现在把同一次示教交给两个记录器。控制器在 **5.000 秒**发出第一条指令，俯视相机在 **4.970 秒**和 **5.020 秒**各拍了一张照片。哪张照片应该和指令放在同一行？

第二张更近，但拍摄时指令已经发出。若用这张图教机器人预测第一步，它就能从画面里找到做决定时还没有的线索。第一张早了 30 毫秒，却是机器人当时能看到的最新画面。

这道选择题决定了格式转换的顺序。我们先找出一次决策需要的状态、画面和指令，再决定它们在文件中的位置。写完以后，还要能从新文件追溯到 4.970 秒的那张照片。

## 1. 先做一次往返

实验从一份 HDF5 文件开始。HDF5 把多维数组放在有路径的分组中，采集程序可以把关节读数、动作和每台相机的图像分别写入不同路径。训练端使用 [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)，把数值写进 Parquet 列式表，把画面写进视频，再用轨迹清单把两者联系起来。

在仓库根目录打开终端。下面用 Python 3.12 和 macOS 或 Linux 的命令。已有虚拟环境时，从安装 `.[convert]` 开始。视频导出使用 PyAV 提供的 `libx264rgb` 编码器。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[convert]"
python examples/make_conversion_demo.py lab11
robodatakit convert lab11/source.h5 --mapping lab11/mapping.json \
  --to lerobot --output lab11/robot --report lab11/causal.json
robodatakit convert lab11/robot --to hdf5 --output lab11/aligned.h5
robodatakit verify-conversion lab11/source.h5 lab11/aligned.h5 \
  --mapping lab11/mapping.json
```

[示例脚本](examples/make_conversion_demo.py)生成一条双相机示教和一份字段表 `mapping.json`。第一条 `convert` 按字段表找到各个数组，选出每次决策需要的观测，生成 `robot/`。第二条从该目录重建 HDF5。最后一条命令重新打开最初和最终的文件，独立计算应该保留哪些观测。三次检查应当都显示同一行。

```text
VERIFIED  episodes=1  frames=6  images=12  alignment=causal
```

这里的 `frames=6` 指六次决策。每次决策有两张图，所以 `images=12`。原文件里俯视相机拍了 12 张，侧视相机拍了 6 张，共 18 张。**往返验证的对象是六组配对好的训练样本。** 要研究另外六张俯视图，仍需保留原始采集文件。

`convert` 每次都在目标旁边的临时目录写入和回读，检查通过后才把结果移到指定路径。输出和报告请用尚未占用的路径，父目录应已存在。复现实验时换一个练习目录即可保留上一次结果。

## 2. 先确定每一列代表什么

双关节机械臂有两个长度相同的向量。在第一条指令附近，传感器读到肩关节和肘关节的位置是 `[0.0, 0.8]`，控制器给出的目标位置是 `[0.1, 0.75]`。交换两个向量后，形状检查依然会通过，模型学到的输入和目标却对调了。

所以先由采集方声明两个向量的含义。打开 `lab11/mapping.json`，可以看到如下映射。`rad` 代表弧度，`position` 表示动作给出目标位置。`intrinsics` 是俯视相机的内参矩阵，描述相机怎样把空间点投影到图像。

```json
{
  "fps": 10,
  "robot_type": "demo-arm",
  "source_episode": 7,
  "task": "抓取方块",
  "control_mode": "position",
  "timestamp": "/timestamp",
  "state_timestamp": "/state_time",
  "state": "/observations/qpos",
  "action": "/action",
  "state_names": ["shoulder", "elbow"],
  "action_names": ["shoulder", "elbow"],
  "state_units": ["rad", "rad"],
  "action_units": ["rad", "rad"],
  "cameras": {
    "observation.images.up": {
      "rgb": "/observations/images/top",
      "timestamp": "/time/top"
    },
    "observation.images.side": {
      "rgb": "/observations/images/side",
      "timestamp": "/time/side"
    }
  },
  "calibration": {
    "observation.images.up": {
      "intrinsics": [[60, 0, 31.5], [0, 60, 23.5], [0, 0, 1]]
    }
  }
}
```

`fps` 在这里表示控制器每秒发出的指令数。两台相机各有一列拍摄时刻，可以按自己的频率采样。图像采用红、绿、蓝三个通道的顺序，简称 RGB。下面把文件里的位置和训练时的含义一一对应起来。

| 采集文件或配置 | 统一记录中的值 | LeRobot v3 中的位置 |
|---|---|---|
| `/action` 和 `/timestamp` | `action` 和指令时刻 `time` | 表中 `action`，原时刻另存为 `source_timestamp` |
| `/observations/qpos` 和 `/state_time` | `state` 和测量时刻 `state_time` | 表中 `observation.state`，测量时刻另存为 `state_time` |
| `/observations/images/top` 和 `/time/top` | `cameras["observation.images.up"]` | 俯视视频、每帧的采集时间与偏差 |
| `/observations/images/side` 和 `/time/side` | `cameras["observation.images.side"]` | 侧视视频、每帧的采集时间与偏差 |
| `task`、`source_episode` | 任务词表、每帧的任务编号、来源轨迹号 | `meta/tasks.parquet`、`task_index` 和来源记录 |
| 名称、单位、控制方式、相机标定 | 数据集共享的 `meta` | `meta/info.json` 与 `robodatakit/conversion_meta.json` |

迁移自己的单条示教时，先填写 `state`、`action`、`task` 和 `fps` 四个必需项。两个数值数组的形状都是 `[采样数, 通道数]`，类型可以分别选 `float32` 或 `float64`。名称与单位按原始列序填写。程序保留这个顺序和数值，标签写成 `rad` 并不会把角度换算成弧度。外部文件只导入映射选中的数据，未映射的传感器记录仍留在原文件里。

如果各路时钟共用一个起点，`time_unit` 可以统一指定为 `s`、`ms`、`us` 或 `ns`，默认为秒。不同设备各自从零开始计时的记录，需要先用同步信号估计时钟偏移。把毫秒除以一千只能统一时间单位。

缺省时钟也有明确含义。省略 `timestamp` 会按 `i / fps` 生成从零开始的指令时刻。省略状态或相机的时间列表示它和指令逐行同步，样本数必须相同。不同频率的设备要提供自己的时间列。只有数值的记录可以省略 `cameras`。

从 LeRobot 目录开始时，v1.1 读取标准 v3.0 布局中的状态、动作、时间、索引、任务和可选的无音轨 RGB 视频。带有额外特征的表会在导入时给出提示。比如表示下一步是否结束的 `next.done`，需要先约定它与轨迹边界的关系，才能安全地转换。

## 3. 用同一套对象表达两种文件

知道数组的含义之后，就可以把文件路径留给读写模块处理。[统一模型](robodatakit/conversion_model.py)只保留做决策时需要的关系。

- `Dataset` 保存共享元数据和有序的示教列表。任务名按编号排列，训练和验证分区按轨迹编号划分。
- 每个 `Episode` 表示一段连续运动。它保存原始轨迹号、源帧号、动作、状态、任务编号和各自的时间。对齐前，状态行数可以和动作行数不同。
- 每个 `Camera` 给出单张图的形状和 `frames()`。调用一次就获得一条按时间排列的 `(采集时刻, RGB 数组)` 序列。再次调用会重新打开图像源，因此写入和验证可以各读一次。

用下面的代码只读第一张俯视图。教程中的 Python 代码块可以在仓库根目录的同一个 Python 会话中依次运行。

```python
import json
from pathlib import Path

from robodatakit.convert_hdf5 import read_hdf5

lab = Path("lab11")
mapping = json.loads((lab / "mapping.json").read_text(encoding="utf-8"))
recording = read_hdf5(lab / "source.h5", mapping)
ep = recording.episodes[0]
up = "observation.images.up"
stamp, rgb = next(ep.cameras[up].frames())
print(ep.source_episode, ep.time[0], ep.state_time[0], stamp, rgb.shape)
# 7 5.0 4.99 4.97 (48, 64, 3)
```

[HDF5 读取器](robodatakit/convert_hdf5.py)的 `_mapped` 读取各路时间和数值，`_camera` 把逐帧取图的操作留到调用 `frames()` 时。相机数组必须是 `[帧数, 高, 宽, 3]` 的 `uint8` 数据。压缩成字节串的 JPEG 需要先解码成 RGB 数组。数值和时间列常驻内存，视频按帧处理。

这里保留了**原始轨迹号 7**，尽管它在新数据集里排在第 0 位。同理，稍后我们会把第一条指令的播放时间写成 0 秒，同时保留采集时刻 5.000 秒。

## 4. 以指令时刻选择观测

先看前两次决策。图中的竖线表示发出指令的时刻。每行时间共享同一个采集起点，单位为秒。

```text
俯视图     4.970          5.020       5.070          5.120
关节状态          4.990                      5.090
侧视图             4.995                      5.095
动作                  | 5.000                    | 5.100
```

记第 $i$ 条指令的时刻为 $t_i$，某一路观测的采集时刻为 $s_j$。默认的因果对齐 `causal` 选指令发出时已经采到的最新观测。最近邻对齐 `nearest` 选时间差绝对值最小的观测，等距时选较早的那张。

$$
j_{\mathrm{causal}}(i)=\max\{j:s_j\le t_i\},\qquad
j_{\mathrm{nearest}}(i)=\arg\min_j |s_j-t_i|.
$$

把选中时刻减去指令时刻，得到带符号的偏差 $\Delta_i=1000(s_j-t_i)$，单位为毫秒。负值表示观测在先，正值表示观测在后。由此可以逐项验算第一条训练样本。表里的 ms 表示毫秒。

| 观测 | `causal` | 偏差 | `nearest` | 偏差 |
|---|---|---:|---|---:|
| 关节状态 | 4.990 秒 | −10 ms | 4.990 秒 | −10 ms |
| 俯视图 | 4.970 秒 | −30 ms | 5.020 秒 | +20 ms |
| 侧视图 | 4.995 秒 | −5 ms | 4.995 秒 | −5 ms |

### 4.1 只保留相邻的两个候选

为了看清选择过程，可以先在时间数组上手算。`searchsorted` 找到一个时刻插入有序数组时的位置。右侧插入点减一，就是不晚于指令的最后一个候选。下面的六条指令左右各有一张照片，因此可以直接比较两侧。

```python
import h5py
import numpy as np

with h5py.File(lab / "source.h5") as raw:
    t = raw["timestamp"][:]
    s = raw["time/top"][:]

right = np.searchsorted(s, t, side="right")
left = right - 1
closest = np.where(s[right] - t < t - s[left], right, left)
print(left.tolist())     # [0, 2, 4, 6, 8, 10]
print(closest.tolist())  # [1, 3, 5, 7, 9, 11]
```

实际视频按顺序解码。[`_matches`](robodatakit/conversion_model.py)让两个候选随指令向前移动。只要右侧样本已经到达，就把它移到左侧，再读一个新样本。每个输入最多前进一次，处理 $N$ 条指令和 $M$ 个观测需要 $O(N+M)$ 次遍历。即使最后一条指令已经配对成功，读取器仍会检查余下的时间戳和图像。

这个过程还有三道检查。

1. 各路时间必须有限且严格递增。动作要能写成匀速播放的时间轴。频率为 $f$ 时，实际相对时间与 $i/f$ 之差最多为 $\min(0.001,0.05/f)$ 秒。明显丢拍的动作序列需要先检查采集记录。
2. 每个观测只能用一次。若没有合格候选、下一条指令会重复使用同一张图，或绝对偏差超过阈值，转换在对应轨迹和帧停止。默认阈值是半个控制周期，即 $500/f$ 毫秒。10 Hz 对应 50 毫秒。
3. 程序用双精度秒做时间运算，为浮点舍入保留 1 微秒容差。等距比较也考虑大数值时钟的表示精度。以纳秒记录的绝对时间转换为秒以后，验收精度依然是微秒。

### 4.2 检查更近的照片来自哪一侧

```bash
robodatakit convert lab11/source.h5 --mapping lab11/mapping.json \
  --alignment nearest --to lerobot --output lab11/nearest --report lab11/nearest.json
```

```python
for name in ("causal", "nearest"):
    report = json.loads((lab / f"{name}.json").read_text())
    cam = report["details"][0]["cameras"][up]
    print(name, cam["available"], cam["selected"], cam["unused"],
          round(cam["max_abs_skew_ms"]), cam["future_frames"])
# causal 12 6 6 30 0
# nearest 12 6 6 20 6
```

两种策略都用了六张图。最近邻把最大绝对偏差从 30 毫秒降到 20 毫秒，却让六条指令都配上了未来画面。离线检查两个时钟的距离时可以比较这两组结果。训练要模拟机器人当时的可见信息，优先使用 `causal`。复核最近邻产物时，给 `verify-conversion` 传入相同的 `--alignment nearest` 和所用阈值。

把默认模式的阈值收紧到 `--max-skew-ms 25` 就能检验另一种情况。第一张俯视图早了 30 毫秒，下一张又在未来。转换会指出 `episode 0 observation.images.up frame 0`，保留源文件，目标路径不会出现半份数据集。

## 5. 让播放时间和采集时间各有用途

### 5.1 从 HDF5 写到 LeRobot

配好六组样本之后，播放器希望第一张图从 0 秒开始，训练代码也需要知道第二条指令在第一条之后 0.1 秒出现。[`_piece`](robodatakit/convert_lerobot.py)为每条轨迹重新编号。设前面的轨迹一共有 $b$ 行，当前轨迹的局部帧号为 $i$，则全局行号为 $b+i$。数值表的 `timestamp` 是 $i/f$，同一台相机拼接后的视频播放时刻是 $(b+i)/f$。

视频帧的**显示时间戳**通常简写为 PTS。它以整数刻度计时，将这个数乘以每个刻度的秒数，就能得到播放时间。[`_write_camera`](robodatakit/convert_lerobot.py)把每帧写成全局行号对应的刻度，指定每个刻度为 `1 / fps` 秒。封装到 MP4 时刻度单位可能变化，回读时按[实际时间基准](https://pyav.org/docs/develop/api/time.html)换算成秒。

新视频使用 `libx264rgb` 的无损模式，输入为逐像素的 RGB 值。这样可以解码后逐像素核对，代价是视频通常更大。对原本已经压缩过的视频，比较的起点是解码得到的 RGB 画面。

[`write_tables`](robodatakit/clean_tables.py)写入轨迹边界、任务词表和统计量，同时生成一张来源对照表。它把播放时刻与采集时刻放在同一行，避免把二者混为一谈。运行下面的代码读取第一行。

```python
import pyarrow.parquet as pq

rows = pq.read_table(lab / "robot/robodatakit/lineage.parquet")
first = rows.slice(0, 1).to_pylist()[0]
for key in ("episode_index", "frame_index", "timestamp", "output_pts_s",
            "source_episode", "source_frame", "source_timestamp", "state_time",
            f"{up}/source_pts_s", f"{up}/skew_ms"):
    print(key, round(first[key], 6))
```

| 从第一行回答的问题 | 字段 | 数值 |
|---|---|---|
| 播放器从哪里开始？ | `episode_index`、`frame_index`、`timestamp`、`output_pts_s` | 都是 0 |
| 回到哪一次采集？ | `source_episode`、`source_frame` | 第 7 条示教的第 0 帧 |
| 指令和关节测量相差多久？ | `source_timestamp`、`state_time` | 5.000 秒和 4.990 秒 |
| 俯视相机拍到了哪一刻？ | `observation.images.up/source_pts_s`、`observation.images.up/skew_ms` | 4.970 秒，早 30 毫秒 |

移动数据集时保留整个 `robot/` 目录。标准表格和视频供 LeRobot 读取，`robodatakit/` 中的对照表和元数据供反向转换使用。后续[清洗和筛选](robodatakit/conversion_lineage.py)会根据输入行号找回采集时间，并核对重编码时选中的画面。否则一张晚到 20 毫秒的图可能在重新从零计时后被误判为准时。RoboDataKit 的训练端也会检查状态的测量时刻，拒绝把未来读数当作当前输入。

### 5.2 从 LeRobot 还原 HDF5

现在从 `robot/` 反向读取。[`read_lerobot`](robodatakit/convert_lerobot.py)按轨迹清单找数值分片和每台相机的视频区间。读一段从 $a$ 秒开始、到 $b$ 秒结束的视频时，只接收 $[a,b)$ 内的画面。即使两条轨迹共用一个视频文件，右边界上的第一张图也归下一条轨迹。

对 v1.1 生成的目录，读取器先核对播放时间和帧号，再从对照表恢复采集时间。普通 LeRobot v3 数据若只有播放时间，就以轨迹内的数值时间和视频相对片段起点的时间配对。此时能验证文件里的对应关系，硬件曝光延迟仍需从采集端测量。

对于没有来源表的单精度时间列，还有一个容易忽略的舍入问题。10 Hz 的第 321 帧应当出现在 32.1 秒。单精度浮点数可能把它记成 32.099998474 秒，足以让准时到达的图像看起来晚了超过 1 微秒。`_clocks` 只有在整条时间列逐项等于 `i / fps` 的单精度结果时才用双精度重建这条规则时间轴。若任意一行带有真实抖动，程序保留整列实测值。

[`write_hdf5`](robodatakit/convert_hdf5.py)将每条连续轨迹写入独立的组。生成的文件遵循项目约定 `robodatakit.hdf5/1`，根属性 `meta_json` 保存共享元数据。再次读取这种文件时，程序通过版本标记识别布局，可以省略 `--mapping`。

```text
aligned.h5
└── episodes/000000                         source_episode = 7
    ├── source_frame, task_index            [6] int64
    ├── timestamp, state_timestamp          [6] float64
    ├── state                               [6, 2] float64
    ├── action                              [6, 2] float32
    └── cameras
        ├── observation.images.up
        │   ├── timestamp                   [6] float64
        │   └── rgb                         [6, 48, 64, 3] uint8
        └── observation.images.side
            ├── timestamp                   [6] float64
            └── rgb                         [6, 48, 64, 3] uint8
```

`_write_camera` 让每张图独占一个 [HDF5 数据块](https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage)，用 gzip 压缩。读取第 3 张图时只需解压该图所在的块。轨迹较多时，目录依次增加 `000001`、`000002` 等组，每组的 `source_episode` 单独记录它来自哪条原始轨迹。

## 6. 怎样证明转换前后对应的是同一次决策？

只看六行和十二张图，无法区分因果对齐与最近邻对齐。把俯视图整体换成下一张，行数、形状甚至帧率都会保持不变。我们需要一份由输入独立推导出的答案。

[`convert` 与 `verify_conversion`](robodatakit/conversion.py)都调用同一组比较逻辑。前者在交付前回读临时产物，后者从磁盘重新读取源和目标。比较时只对**源记录**执行约定的对齐，**目标记录**按实际存储顺序逐行核对。若对目标再选一次帧，就可能跳过一张多写的照片。

| 核对层次 | 必须成立的条件 | 能发现的错误 |
|---|---|---|
| 数据集 | 任务词表、轴名与顺序、单位、控制方式、标定、频率和分区一致 | 交换关节名或把验证轨迹划进训练集 |
| 轨迹 | 轨迹数、来源轨迹号、源帧号、任务编号和行数一致 | 剪口两侧被拼成一条轨迹 |
| 数值 | 状态和动作形状、浮点类型与每项数值相同 | 精度降级、列交换或某条指令变化 |
| 时间 | 动作、状态和相机的采集时刻误差至多 1 微秒，播放索引与时间轴一致 | 视频播放正常，来源时钟偏移 |
| 图像 | 逐路比较图像数量、尺寸、类型和每个 RGB 值 | 画面对调、颜色通道互换或单个像素变化 |

LeRobot 回读还会核对各轨迹的统计量和合并后的 `meta/stats.json`。数值统计由表格重算，颜色统计由解码时累计的通道直方图重算。统计量能帮助发现描述文件过期，同一批照片换了顺序却可能得到完全相同的直方图，因此仍需逐帧比较。

### 6.1 用已知答案检验选择算法

在这个小实验中，俯视图的正确答案恰好是第 0、2、4、6、8、10 张。可以绕开选择算法，直接对照原始数组。下面的 `[::2]` 只适用于当前示例，两台相机的频率或起点一变，就要重新从时间戳推导。

```python
with h5py.File(lab / "source.h5") as raw, h5py.File(lab / "aligned.h5") as out:
    group = out["episodes/000000"]
    assert group.attrs["source_episode"] == 7
    for key in ("state", "action", "timestamp", "state_timestamp"):
        before = raw[mapping[key]]
        assert group[key].dtype == before.dtype
        np.testing.assert_array_equal(group[key][:], before[:])
    top = group[f"cameras/{up}"]
    np.testing.assert_array_equal(top["timestamp"][:], raw["time/top"][::2])
    np.testing.assert_array_equal(top["rgb"][:], raw["observations/images/top"][::2])
```

### 6.2 只改一处，确认检查能定位到它

先复制一份数据，只改动副本中侧视图最后一帧第一个像素的红色通道。原来的 `aligned.h5` 始终以只读方式打开。

```python
from robodatakit import verify_conversion

with h5py.File(lab / "aligned.h5", "r") as src, h5py.File(lab / "changed.h5", "x") as dst:
    for key, value in src.attrs.items():
        dst.attrs[key] = value
    src.copy("episodes", dst)
    pixels = dst["episodes/000000/cameras/observation.images.side/rgb"]
    pixels[5, 0, 0, 0] ^= 1

try:
    verify_conversion(lab / "robot", lab / "changed.h5")
except ValueError as exc:
    print(exc)
    assert "observation.images.side frame 5: RGB mismatch" in str(exc)
else:
    raise AssertionError("Expected the modified pixel to be detected")
```

验证会指出 `episode 0 observation.images.side frame 5: RGB mismatch`。这个定位可以直接拿去查原图。换成真实数据时，也可以在 Python 里完成转换，按轨迹检查报告，再把经过验证的目录交给训练脚本。

```python
from robodatakit import convert

result = convert(lab / "aligned.h5", lab / "rebuilt", to="lerobot")
assert result["verified"] and result["images_checked"] == 12
print(result["details"][0]["cameras"][up]["future_frames"])  # 0
```

## 7. 回到 SO-101 的剪切点

[清洗教程](CLEAN.md)对一条 266 帧的真实示教做了模拟审核，去掉第 124 至 127 帧，保留两个片段。这个例子比六次决策多了一道考题。第二段开头的第 0 帧来自原轨迹的第 128 帧。两段共享来源，训练时的动作窗口却必须在剪口处断开。

已经按清洗教程生成 `so101-trim/` 后，可以在同一目录运行以下命令。

```bash
robodatakit convert so101-trim --to hdf5 --output lab11/so101.h5
robodatakit convert lab11/so101.h5 --to lerobot --output lab11/so101-robot
robodatakit verify-conversion so101-trim lab11/so101-robot
```

在这份[固定版本的样例](reference/SO101-NOTICE.md)上，两段分别保留 124 和 138 个动作。两路相机合计核对 524 张图。还可以切换到[清洗教程配置的官方 LeRobot 0.4.4 环境](CLEAN.md)，从训练代码的角度检查输出。

```bash
python tests/verify_lerobot.py lab11/so101-robot --all
```

[独立读取脚本](tests/verify_lerobot.py)用 PyAV 解码每张图，逐行查询前一条、当前和后一条动作。实测 262 行均可读取，统计量通过检查。第一段末尾查询下一条指令时得到边界填充，第二段开头查询上一条时也得到填充。这样，原第 123 帧与第 128 帧在文件里紧挨着，模型仍能辨认两段运动的边界。

回到 5.000 秒的第一条指令。现在可以从一行训练数据追溯到 4.990 秒的关节状态、4.970 秒的俯视图和 4.995 秒的侧视图。如果 4.970 秒拍下的照片直到 5.012 秒才写进录包，应该用哪个时间给指令配图？[下一章从这张晚写入的照片出发，读懂 RLDS 的步骤和 ROS 2 的消息](INTEROP.md)。

[返回中文指南](GUIDE.zh-CN.md) · [项目路线图](ROADMAP.md) · [转换测试](tests/test_conversion.py)
