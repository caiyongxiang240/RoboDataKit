# RoboDataKit v1.2 · 31 条消息，7 个步骤，为什么只有 6 个动作？

[上一章](CONVERSION.md)里，机械臂在 5.000 秒发出第一条指令。俯视相机在 4.970 秒拍下方块。现在打开录包，按写入顺序往下读，先看到指令，直到 **5.012 秒**才找到这张图。相机到底拍早了，还是拍晚了？

把目光移到示教的另一端。控制器一共发出六条指令，训练文件却有七个步骤。最后一步的动作栏甚至写着 `[999, 999]`。如果直接把这一列交给训练代码，模型就会学到一条机器人从未执行过的指令。

这两个问题都需要回到一次决策。开始时要知道指令发出前采集了什么，结束时要知道最后一张图后面还有没有指令。下面用两份可复现的记录，沿着同一段抓取动作，把起点和终点分别查清楚。

## 1. 先数清楚三种记录里的内容

**ROS 2** 是机器人软件框架。不同设备把消息发送到不同的主题，例如俯视相机发到 `/cam/top`。录包工具 [rosbag2](https://github.com/ros2/rosbag2) 把这些消息和记录时间写到磁盘。相机拍得比控制器快，就会产生更多消息。

**RLDS** 是强化学习数据集规范（Reinforcement Learning Datasets）。它把一次示教称为一条轨迹（episode），再把轨迹组织成有序的步骤（steps）。[最后一步保存末次观测](https://github.com/google-research/rlds)，它后面的动作、奖励和折扣字段没有有效的转移含义。

**LeRobot v3** 把数值表、视频和轨迹清单分开存储。在本章的[训练数据布局](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)里，一次有效决策占一行。拿第一条示教来对照，三个数字就都解释得通了。

| 记录方式 | 第一条示教中能数到什么 | 怎样得到 6 次决策 |
|---|---|---|
| rosbag2 | 6 条指令、6 条关节状态、12 张俯视图、6 张侧视图、1 条备注，共 31 条消息 | 以 6 条指令为准，逐路选出观测 |
| RLDS | 6 个含动作的步骤，另有 1 个只含有效观测的末步 | 保留末次观测，把前 6 步的动作写入训练表 |
| LeRobot | 6 行数值，两个视频各有 6 幅画面 | 每行能追溯到同一次决策选中的状态和两幅画面 |

两份示例由不同脚本生成。录包刻意留下异步画面和一条备注，RLDS 样例另有真实末步，并多放一条轨迹来比较两种结束方式。它们共享动作设计，分别考查不同的信息。

### 准备本地实验

在仓库根目录打开终端，以下命令适用于 Python 3.12 和 macOS 或 Linux。安装命令中的 `convert` 提供表格与视频依赖，`rosbag2` 安装离线读写库，`rlds` 安装 TensorFlow 和 TensorFlow Datasets，后者下文简称 TFDS。只处理录包与 LeRobot 时，安装 `.[convert,rosbag2]` 即可。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[convert,rosbag2,rlds]"
python -m pip check
python examples/make_interop_demo.py lab12
python examples/make_rlds_demo.py lab12/records
```

[录包脚本](examples/make_interop_demo.py)生成 `lab12/bag/` 和主题映射 `bag.json`。[RLDS 脚本](examples/make_rlds_demo.py)将两条示教写成 TFDS 可读的二进制记录，文件格式叫 TFRecord。指定输入时，要进入实际含有 `dataset_info.json` 和 `features.json` 的版本目录 `lab12/records/capture/1.0.0/`。它的字段表放在 `lab12/records/mapping.json`。

后面的命令按顺序运行。输出目录和报告使用新路径，重复实验时可把 `lab12` 换成新的目录名。所有 Python 代码块都可以从仓库根目录单独运行。

## 2. 从录包找回指令发出前的画面

```bash
robodatakit convert lab12/bag --mapping lab12/bag.json \
  --to lerobot --output lab12/robot --report lab12/bag-report.json
robodatakit check lab12/robot
```

`convert` 会重新打开输出，逐帧比较数据，最后显示 `episodes=1  frames=6  images=12`。`check` 则可以单独核对生成的 LeRobot 数值表和轨迹清单。要解释这十二张图为什么入选，先从主题映射看起。

### 2.1 先给每个数字找对关节

下面是能直接使用的精简映射。示例脚本生成的完整文件还记录了设备型号、弧度单位和相机内参。第一轮实验使用完整文件，便于反向导出时核对这些信息。

```json
{
  "fps": 10,
  "task": "抓取方块",
  "source_episode": 7,
  "control_mode": "position",
  "end": "truncated",
  "state": "/arm/state",
  "action": "/arm/command",
  "state_names": ["shoulder", "elbow"],
  "action_names": ["shoulder", "elbow"],
  "cameras": {
    "observation.images.up": "/cam/top",
    "observation.images.side": "/cam/side"
  }
}
```

这份录包用同一种 [JointState 消息](https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/JointState.msg)记录测得的位置和期望的位置。两者的用途由主题区分。`name[j]` 给出 `position[j]` 所属的关节，消息的发送者可以调整关节顺序。示例故意在奇数帧先写肘关节。

例如第二条状态消息写的是 `["elbow", "shoulder"]` 和 `[0.75, 0.1]`。读取器先按名字建索引，再按映射要求的顺序取值。这样，第一列始终代表肩关节。

```python
import numpy as np
import pyarrow.parquet as pq

names = ["elbow", "shoulder"]
positions = [0.75, 0.1]
by_name = dict(zip(names, positions))
expected = [by_name[k] for k in ("shoulder", "elbow")]
table = pq.read_table("lab12/robot/data").sort_by("index")
np.testing.assert_allclose(table["observation.state"][1].as_py(), expected)
print(expected)  # [0.1, 0.75]
```

[`_vectors`](robodatakit/convert_rosbag.py)还要拒绝重名、漏关节和额外关节。若未提供顺序，读取器用该主题按采集时间排列的首条消息确定顺序。`control_mode` 在这个接口中支持位置控制，可以省略。速度与力矩需要各自的控制约定。已映射消息中未使用的非空速度、力矩和坐标系标识会进入 `unmapped_fields`，未选的主题会进入 `unmapped_topics`。

### 2.2 把不同相机的颜色和行宽统一起来

两路相机发送的都是未压缩的 [Image 消息](https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/Image.msg)。侧视图按红、绿、蓝顺序存储，称为 `rgb8`。俯视图调换了红蓝通道，称为 `bgr8`。两者的每个通道都占一个字节。

图像消息的 `step` 指一整行的字节数，可能包含行尾填充。这里的 `step` 与 RLDS 中的一步含义不同。下面用一行两个像素、末尾补两个字节的例子复现 [`_pixels`](robodatakit/convert_rosbag.py) 的处理顺序。

```python
import numpy as np

height, width, stride = 1, 2, 8
data = np.array([74, 96, 248, 54, 34, 18, 0, 0], dtype=np.uint8)
rows = data.reshape(height, stride)
bgr = rows[:, :3 * width].reshape(height, width, 3)
rgb = np.ascontiguousarray(bgr[:, :, ::-1])
assert rgb[0, 0].tolist() == [248, 96, 74]
```

颜色和行宽统一后，代码就可以把原始画面和新视频解码出的像素逐项比较。接下来决定每条指令究竟应该选哪一张图。

### 2.3 采集和记录发生在两个时刻

[录包读取器](https://ternaris.gitlab.io/rosbags/api/rosbags.rosbag2.html)返回主题连接、以纳秒表示的记录时间和消息字节。程序根据消息类型，按 ROS 2 使用的公共数据表示格式（CDR）解码这些字节。解码后才能读取消息头 `header.stamp`，得到设备标出的采集时间。

假设这台设备的消息头和记录器共用时钟。把第一条指令附近的消息按记录时间排好，先看到的是关节读数。

| 消息 | 采集或发令时刻 | 录包时刻 | 两者之差 |
|---|---:|---:|---:|
| 关节状态 | 4.990 s | 4.991 s | 1 ms |
| 侧视图 | 4.995 s | 4.998 s | 3 ms |
| 第一条指令 | 5.000 s | 5.002 s | 2 ms |
| 第一张俯视图 | **4.970 s** | **5.012 s** | **42 ms** |
| 第二张俯视图 | 5.020 s | 5.062 s | 42 ms |

用下面的代码直接读录包，可以独立核对第一张俯视图的两个时刻。

```python
from pathlib import Path
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

store = get_typestore(Stores.ROS2_HUMBLE)
with Reader(Path("lab12/bag")) as bag:
    top = [c for c in bag.connections if c.topic == "/cam/top"]
    conn, record_ns, payload = next(bag.messages(connections=top))
    msg = store.deserialize_cdr(payload, conn.msgtype)
    stamp = msg.header.stamp
    header_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
    print(header_ns, record_ns)  # 4970000000 5012000000
    assert record_ns - header_ns == 42_000_000
```

记发令时刻为 $t_i$，第 $j$ 条观测的采集时刻为 $s_j$，记录时刻为 $r_j$。默认的因果对齐 `causal` 在每个主题里找出已采集的最新观测。

$$
j(i)=\max\{j:s_j\leq t_i\}.
$$

选中一张图以后，有三个不同的时间差。第一张俯视图相对指令的偏差是 $s_j-t_i=-30$ 毫秒，从拍摄到记录的间隔是 $r_j-s_j=42$ 毫秒，记录时刻相对指令则是 $r_j-t_i=12$ 毫秒。三个数满足 $-30+42=12$。

[`_index` 和 `_camera`](robodatakit/convert_rosbag.py)按主题建立时间索引。遇到后拍的画面先写入的情况，读取器暂存乱序图像，等缺少的前一张出现后再按采集顺序交付。[`_message_selection`](robodatakit/conversion_model.py)用同一组选中下标取图像和时间对。它在整数纳秒上比较先后，避免把很大的绝对时间先转成浮点秒后，丢掉相邻时间之间的细微差别。

```python
import json
from pathlib import Path

report = json.loads(Path("lab12/bag-report.json").read_text())
ep = report["details"][0]
up = "observation.images.up"
print(ep["cameras"][up]["future_frames"])              # 0
print(ep["messages"][up]["recorded_after_command"])   # 6
print(ep["messages"][up]["max_abs_record_lag_ms"])    # 42.0
print(report["unmapped_topics"])                       # ['/notes']
```

六张俯视图都在指令前拍摄，也都在指令后才被记录。要判断在线控制器当时能否利用它们，还要看控制器实际收到图像的时间。若设备时钟没有共同起点，应先用同步信号校准，再解释这些时间差。

在同一录包上选择最近邻模式 `--alignment nearest`，时间距离最小的第一张图变成了 5.020 秒的那张。六次决策都会选中未来画面。默认容许偏差为半个控制周期，10 Hz 对应 50 毫秒。`--max-skew-ms` 可以收紧阈值，程序也会拒绝用同一幅画面补足相邻两条指令。

## 3. 从第七步找回动作之后的结果

已经知道第一条指令前发生了什么，现在来看最后一条指令之后。打开另一份示例，用 TFDS 自己的读取接口检查原始步骤。

```python
import tensorflow_datasets as tfds

builder = tfds.builder_from_directory("lab12/records/capture/1.0.0")
for split in ("train", "validation"):
    episode = next(iter(tfds.as_numpy(builder.as_dataset(split=split))))
    steps = list(episode["steps"])
    decisions = [step for step in steps if not step["is_last"]]
    print(split, len(steps), len(decisions), bool(steps[-1]["is_terminal"]))
    assert steps[0]["is_first"] and steps[-1]["is_last"]
    assert steps[-1]["command"].tolist() == [999.0, 999.0]
# train 7 6 True
# validation 7 6 False
```

[`builder_from_directory`](https://www.tensorflow.org/datasets/api_docs/python/tfds/builder_from_directory) 打开本地已生成的版本目录。外层每条记录是一条示教，其中 `steps` 是一个[嵌套的数据集](https://www.tensorflow.org/datasets/api_docs/python/tfds/features/Dataset)。`train` 和 `validation` 分别表示训练分区和验证分区。每个分区各有一条示教。

### 3.1 分清最后一步和自然终止

`is_first` 只在第 0 步为真，`is_last` 只在第 6 步为真。两条示教都录到了第 6 步，因此它们都有最后一步。区别在于环境是否到达终止状态，`is_terminal` 用来记录这个事实。

| 分区 | 最后一步 | 最后一个有效动作的奖励 | 最后一个有效动作的折扣 | 统一记录的 `end` |
|---|---|---:|---:|---|
| `train` | 环境进入终止状态 | 1 | 0 | `terminal` |
| `validation` | 记录在环境仍可继续时结束 | 0 | 1 | `truncated` |

奖励 `reward` 是这一步动作得到的反馈，折扣 `discount` 决定后续回报在当前转移中的权重。表中两组数字由示例设定。判定结束方式时，程序读取末步标记。即使一次抓取失败，环境也可能终止，因此不能从 `terminal` 推断抓取成功。外部示教若没有 `is_terminal`，报告会把结束方式列为 `unknown`。

控制器在 5.500 秒发出最后一条指令。示例保留了 5.600 秒的下一次观测，方便检查执行结果。最后一步依然需要遵守固定的数组形状，脚本特意用容易发现的 `[999, 999]` 填满动作栏。读取器依据 `is_last` 排除这一栏，换成零或其他数也会得到同样的六条指令。

### 3.2 把嵌套路径映射到统一记录

同一种观测，在录包中按主题查找，在 RLDS 中按步骤内的嵌套路径查找。字段表里的 `observation/joints` 对应 Python 表达式 `step["observation"]["joints"]`。本例通过 `time_unit="ms"` 指定所有时间列使用毫秒，`fps=10` 指定控制频率。

| 含义 | 外部 RLDS 的字段 | 录包的主题或字段 | 统一模型中的位置 |
|---|---|---|---|
| 指令及发令时间 | `command`、`control_ms` | `/arm/command` 的位置与消息头 | `action`、`time` |
| 关节位置及测量时间 | `observation/joints`、`observation/state_ms` | `/arm/state` 的位置与消息头 | `state`、`state_time` |
| 俯视图及拍摄时间 | `observation/top`、`observation/top_ms` | `/cam/top` 的像素与消息头 | `cameras["observation.images.up"]` |
| 侧视图及拍摄时间 | `observation/side`、`observation/side_ms` | `/cam/side` 的像素与消息头 | `cameras["observation.images.side"]` |
| 原始录包时间 | 此示例没有 | 读取器随消息返回的纳秒时间 | `events["messages"]` 中每对时间的第二项 |
| 轨迹结束方式 | 末步的 `is_terminal` | 外部映射中可选的 `end` | `events["end"]` |
| 最后一次动作的结果 | `is_last` 步的观测及各路时间 | 这份录包没有单独的末次观测 | `events["final"]` |

外部 RLDS 的映射需要 `fps`、`task`、`state` 和 `action`。摄像头映射为每个视角指定 `rgb` 和可选的 `timestamp` 路径。时间单位支持秒、毫秒、微秒和纳秒，分别写作 `s`、`ms`、`us` 和 `ns`。缺少指令时钟时按步骤号除以控制频率生成，省略某路采集时钟表示该路与指令同步。外部映射中的 `task` 用于整份输入。若自有数据按任务分开存放，请为每份映射填写对应的任务名。

```bash
robodatakit convert lab12/records/capture/1.0.0 \
  --mapping lab12/records/mapping.json --to lerobot \
  --output lab12/from-rlds --report lab12/rlds-report.json
```

[`_episode`](robodatakit/convert_rlds.py)先检查首尾标记。若一条示教被标记为无效、末步缺失、出现两个起点或在中间步骤提前标记终止，读取器会停止。在有效步骤中，状态、动作和任务编号按行排列，奖励和折扣各保留一个数。走到末步时，只把状态、图像和对应的采集时间放进 `final`。因此两条轨迹合计 **12 行动作、24 张决策图像、4 张末步图像**。

## 4. 把同一条决策写进三种格式

到这里，两份输入已经具有[统一的轨迹结构](robodatakit/conversion_model.py)。读写器只需要回答两个问题。哪些数据要交给模型作为当前输入？哪些信息需要另存，才能在回读时还原事件发生的顺序？

```text
rosbag2  ── 按主题解码，保留两种时刻 ──┐
RLDS     ── 按步骤读取，单独取出末步 ──┼─→ Episode ─→ 以指令时刻对齐 ─→ 目标格式
LeRobot  ── 按轨迹清单解码表格和视频 ──┘                                  │
                             逐条比较预期样本 ←── 重新打开目标文件 ────────┘
```

### 4.1 写成 LeRobot 时，哪些内容跟着动作走？

[LeRobot 写入器](robodatakit/convert_lerobot.py)把训练行写入 `data/`，把各视角逐帧编码到 `videos/`。每条轨迹的局部播放时间从零开始，`robodatakit/lineage.parquet` 保存源帧号、指令时刻、状态时刻和图像偏差。因而第一行的播放时间是 0，原始指令时刻仍为 5.000 秒。

末次观测没有对应的下一条指令。为了避免多造一行训练数据，[`write_events`](robodatakit/conversion_events.py)另外写一张按轨迹编号索引的表 `robodatakit/episode_events.parquet`。每一行的 `events_json` 保存该轨迹具备的信息。末步图像按原始 RGB 字节编码成 Base64 文本，解码后按对应相机的高、宽和通道数还原。来自录包的每条消息则保留一对整数 `[采集纳秒, 记录纳秒]`。

```python
import json
import pyarrow.parquet as pq

def events(directory):
    rows = pq.read_table(f"{directory}/robodatakit/episode_events.parquet")
    return [json.loads(s) for s in rows["events_json"].to_pylist()]

a, b = events("lab12/from-rlds")
assert (a["end"], b["end"]) == ("terminal", "truncated")
assert a["reward"][-1] == 1 and a["discount"][-1] == 0
assert a["final"]["time"] == 5.6
commands = pq.read_table("lab12/from-rlds/data")["action"].to_pylist()
assert len(commands) == 12 and [999.0, 999.0] not in commands

bag = events("lab12/robot")[0]
assert bag["messages"]["observation.images.up"][0] == [4970000000, 5012000000]
assert "final" not in bag
```

把 `lab12/robot` 交给其他工具时，应复制整个目录。标准表格与视频提供训练输入，额外的记录让转换器能找回录包时刻或末次观测。[清洗与筛选模块](robodatakit/conversion_lineage.py)也沿用这组关系。举例说，原轨迹含六条动作，裁剪后仅保留前四条，程序会取前四项奖励、折扣和消息时间，把片段标为截断，并移除原第六条动作之后的末步。保留原片段结尾时，才继续携带那个末步。

### 4.2 从 LeRobot 生成 RLDS 时，第七步从哪里来？

先用没有独立末次观测的录包做一次往返。下面先生成 RLDS，再从 RLDS 导出 rosbag2，最后与原始录包中按规则选中的记录逐条比较。

```bash
robodatakit convert lab12/robot --to rlds --output lab12/steps \
  --report lab12/steps-report.json
robodatakit convert lab12/steps --to rosbag2 --output lab12/returned
robodatakit verify-conversion lab12/bag lab12/returned --mapping lab12/bag.json
```

[`_steps`](robodatakit/convert_rlds.py)为每条指令生成一个有效步骤，再单独写最后一步。若输入保留了末次观测，就还原实际测量值。这里录包只提供了六组观测，程序复制最近一次观测作为占位，保留原测量时刻，把末步时间设为末条指令之后一个控制周期。轨迹级的 `has_final_observation=False` 明确说明这张图不能用于评估最后一条动作的效果。

原始结束方式未知时，`ending_known=False`。缺少奖励或折扣时，`has_reward` 和 `has_discount` 标出哪些位置属于占位。读取器依据这些字段恢复缺省状态。使用其他训练代码计算下一状态或回报时，也要检查对应标记。

```python
import tensorflow_datasets as tfds

ds = tfds.builder_from_directory("lab12/steps").as_dataset(split="train")
ep = next(iter(tfds.as_numpy(ds)))
steps = list(ep["steps"])
assert len(steps) == 7 and steps[6]["is_last"]
assert ep["ending_known"] and not steps[6]["is_terminal"]
assert not ep["has_final_observation"]
assert not ep["has_reward"] and not ep["has_discount"]
assert steps[6]["source_frame"] == -1
```

写入器用 [TFDS 的 AdhocBuilder](https://www.tensorflow.org/datasets/api_docs/python/tfds/dataset_builders/AdhocBuilder) 按原始训练和验证分区建表，关闭随机打乱。图像按 PNG 无损编码，时钟和向量以保留数据类型的张量字节写入。`robodatakit_rlds.json` 记录相机键、任务词表、分区和可用的消息时间对。用 TFDS 打开时，直接给出含 `dataset_info.json` 的输出目录。

### 4.3 从 RLDS 返回 rosbag2 时，怎样区分两条同时从零计时的轨迹？

现在换用刚才带有实际末次观测的两条示教。它们从相同的时刻开始。如果把两条轨迹的图像都发到同一个主题，仅凭时间戳就无法分清每张图属于哪一次抓取。

```bash
robodatakit convert lab12/from-rlds --to rosbag2 --output lab12/rlds-bag \
  --report lab12/export-report.json
robodatakit convert lab12/rlds-bag --to rlds --output lab12/rebuilt
robodatakit verify-conversion lab12/records/capture/1.0.0 lab12/rebuilt \
  --mapping lab12/records/mapping.json --report lab12/roundtrip.json
```

[`write_rosbag`](robodatakit/convert_rosbag.py)为每条示教建立独立的主题前缀。第 0 条的关节状态写进 `/robodatakit/episode_000000/state`，第 1 条写进 `/robodatakit/episode_000001/state`。每个前缀下还有 `action`、`camera_0`、`camera_1`。具体视角和编号的对应关系保存在 `robodatakit.json`。

每条示教有六次决策，每次写两条关节消息和两张图像，因此这个录包共有 $2\times6\times4=48$ 条消息。真实末步、奖励、折扣、任务和分区由同目录的 `robodatakit.json` 保留。源数据没有录包时间时，写入器把采集时间四舍五入到纳秒，同时用作消息头和记录时间。报告的 `synthetic_record_clock_episodes` 会列出使用这种规则的轨迹，便于排除它们来研究真实传输延迟。

外部录包按一份映射对应一条示教读取。输入支持 SQLite3 和 MCAP 两种存储，可传入含 `metadata.yaml` 的目录或独立的 `.db3`、`.mcap` 文件。导出生成 SQLite3 录包，使用标准关节与图像消息。`robodatakit.json` 把这些消息组织回原轨迹，反向转换时请保留它。

还可以从任意一种输入直接生成另外两种格式。命令行根据目录中的标志文件识别输入，[`convert`](robodatakit/conversion.py) 选择目标写入器。需要经过上一章的 HDF5 时，含事件的轨迹采用 `robodatakit.hdf5/2`，每组增加 `events_json`。没有这些附加信息的轨迹继续使用 v1 布局。

## 5. 转换成功后，还需要验证什么？

一张晚了 20 毫秒的照片依然可以编码，一条数值为 999 的指令也能通过浮点类型检查。只要能写文件，这两类错误就都可能留下来。我们用两层检查来区分“文件可读”和“原来的决策仍然成立”。

第一层在 [`_run`](robodatakit/conversion.py) 里完成。程序读取源记录，按指定策略生成预期样本，在目标旁边的临时目录写入，再用目标格式的读取器打开一次。第二层由 `_compare` 完成。它按存储顺序逐条检查目标，避免再次选帧掩盖多写或漏写的观测。所有检查通过后，临时产物才会改名为目标路径。

| 检查对象 | 验证方法 | 能发现的问题 |
|---|---|---|
| 轨迹与分区 | 核对任务词表、来源轨迹号、源帧号、分区范围和轴顺序 | 同一时刻开始的两次抓取被混合 |
| 决策行 | 检查数组形状、类型及每个状态和动作值 | 关节换序、类型降精度、末步占位动作混入 |
| 时钟 | 浮点秒容差为 1 微秒，有 ROS 原始时间对时逐项比较整数纳秒 | 录包时间变化而图像与消息头未变 |
| 画面 | 重新解码，逐路逐帧比较尺寸、顺序和 RGB 值 | 色彩通道对调或相机错位一帧 |
| 步骤含义 | 检查结束方式、奖励、折扣、末次状态、实际末步图像与时间 | 截断误写为终止，真实末步变成占位 |

`verify-conversion` 可以在复制目录或更换机器后独立执行。它会重读源文件，所以原始映射、选帧策略和时间阈值也要一并保存。检查的是映射所选的决策与附加信息。需要回看未选画面、原始备注、全部主题或原始分片方式时，请保留采集文件。

### 5.1 读取报告，核对训练样本和末次观测

```python
import json
from pathlib import Path

root = Path("lab12")
report = json.loads((root / "roundtrip.json").read_text())
assert report["verified"] and report["frames"] == 12
assert (report["images_checked"], report["final_images_checked"]) == (24, 4)
assert [d["end"] for d in report["details"]] == ["terminal", "truncated"]
assert report["unmapped_fields"] == ["observation/ambient"]

steps = json.loads((root / "steps-report.json").read_text())
bag = json.loads((root / "export-report.json").read_text())
assert steps["placeholder_final_episodes"] == [0]
assert bag["synthetic_record_clock_episodes"] == [0, 1]
```

示例中的环境温度 `observation/ambient` 没有参与转换，报告把它列了出来。如果模型还需要温度，就要扩展观测结构和对应的往返测试。给现有状态列随意增加一个数字会改变模型期望的通道顺序。

### 5.2 删掉一张侧视图，确认读写器会停在正确的位置

下面单独生成一份缺少第 2 帧侧视图的录包。帧号从零开始。第 2 条指令在 5.200 秒发出，原先应当使用在 5.195 秒拍摄的图像。上一张在 5.095 秒，已经早了 105 毫秒，超过默认的 50 毫秒。下一张在 5.295 秒，拍摄时这条指令已经发出。

```bash
python examples/make_interop_demo.py lab12/missing --drop-side-frame 2
robodatakit convert lab12/missing/bag --mapping lab12/missing/bag.json \
  --to lerobot --output lab12/incomplete --report lab12/missing.json
```

第二条命令预期以状态码 2 退出。报告记录第一个无法配对的样本，目标目录不会留下部分轨迹。若主题整体缺失或消息类型与映射不符，可分别检查 `missing_topics` 和 `unsupported_topics`。

```python
import json
from pathlib import Path

error = json.loads(Path("lab12/missing.json").read_text())
issue = error["missing_samples"][0]
assert not error["verified"] and not Path("lab12/incomplete").exists()
assert issue["stream"] == "episode 0 observation.images.side"
assert issue["frame"] == 2
print(issue["reason"])  # no causal sample within 50 ms
```

[跨格式回归测试](tests/test_interop.py)还做了一次更小的修改。它把导出录包中第一张俯视图的记录时间从 `5012000000` 纳秒改为 `5012000001` 纳秒，保持图像和采集时间不变。读取器把实际消息与清单中的整数时间对照，这一次核验也会失败。下面的命令会在独立的临时目录中复现这些检查。

```bash
python -m unittest tests.test_rosbag tests.test_rlds tests.test_interop tests.test_conversion_events -v
```

## 6. 真实示教经过三种格式以后，剪切点还在吗？

回到[清洗教程](CLEAN.md)里的 SO-101 抓取轨迹。模拟审核去掉原第 124 至 127 帧，留下两段来自同一条示教的记录。一段有 124 条动作，另一段有 138 条。它们的局部帧号都从零开始。正因为这两段共享来源，单靠原轨迹编号无法恢复分界。

已经按清洗教程准备好 `so101-trim/` 时，可以用下列命令重现本次验证。录包保存未压缩图像，运行前请给工作目录留出足够空间。

```bash
robodatakit convert so101-trim --to rosbag2 --output lab12/so-bag
robodatakit convert lab12/so-bag --to rlds --output lab12/so-steps
robodatakit convert lab12/so-steps --to lerobot --output lab12/so-return
robodatakit verify-conversion so101-trim lab12/so-return --report lab12/so-test.json
```

在这份[固定版本的公开数据](reference/SO101-NOTICE.md)上，往返后仍有 **2 条轨迹、262 条指令和 524 张决策图像**。源片段只有动作行，程序保留了结束原因未知这一事实。要从训练代码的角度检查两个片段，可切换到[清洗教程中的 LeRobot 0.4.4 环境](CLEAN.md)运行独立读取脚本。

```bash
python tests/verify_lerobot.py lab12/so-return --all
```

实测官方读取器逐帧取到了全部 262 个样本，动作边界填充和统计量通过检查。第一段的末条指令没有接到第二段的首条指令上。

现在可以回答开头的两个问题。5.012 秒是录包记录图像的时刻，相机在 4.970 秒已经拍到了方块。第七步记录最后一条指令之后的结果，六条指令仍然只对应六次决策。[下一章](ANNOTATION.md)会把两次抓取放在同一条时间轴上。两次的夹爪都在高处停住了，为什么只有一次留住了方块？

[中文指南](GUIDE.zh-CN.md) · [统一模型与 HDF5](CONVERSION.md) · [后续路线](ROADMAP.md)
