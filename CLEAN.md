# RoboDataKit v0.5 · 从审核记录到可回读的 LeRobot 数据集

[上一篇](REVIEW.md)在 SO-101 机械臂的同一帧上找到了两条告警。如果把第 125 帧的速度和第 126 帧的速度、加速度都标为异常，再给每个事件前后各留一帧缓冲，266 帧的轨迹还剩多少帧？

三个事件只涉及两个时刻，扩展后的区间彼此重叠。合并后需要排除第 124 至 127 帧，剩下 **262 帧，分成两条轨迹**。这是一个模拟审核例子，用于检验切分算法。下文用 F125 表示编号为 125 的帧，编号从 0 开始。

为什么分成两条？F123 和 F128 在原始记录中相隔五个采样周期。直接拼接会把五步运动压缩到一步，给训练数据凭空添上一处跳变。RoboDataKit 把每段连续保留帧写成一条独立轨迹，LeRobot 称之为 `episode`。多条轨迹可以共用一个视频文件，训练时再用轨迹边界约束连续动作的取样范围。

## 1. 先比较局部裁剪和整条过滤

合成样例有两条轨迹，每条 20 帧。轨迹 0 没有告警。轨迹 1 的模拟审核确认了 F5–7 的手动标记、落在其中的速度和加速度告警，以及 F14–19 的静止区间。局部裁剪（`trim`）保留连续可用的片段，整条过滤（`drop`）只保留完全通过审核的轨迹。

在仓库根目录运行下面的命令。建议使用 Python 3.11 或 3.12。`clean` 安装选项包含回放依赖，视频库 PyAV 需要支持 `libx264` 编码器。请选择新的输出路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[clean]"
python examples/make_clean_demo.py lab
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --dry-run
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --output lab/trim
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --mode drop --output lab/drop
robodatakit check lab/trim
python examples/compare_clean.py lab/raw lab/trim --episode 1 --output lab/compare.html
```

先查看 `--dry-run` 打印的清洗计划，再打开 `lab/compare.html` 比较导出前后的画面。源视频印有帧号，侧视相机多出 0.5 秒片头，两路视频还使用不同的分片编号。检查 F4、F5、F7、F8，可以确认保留与排除的交界是否准确。F8 应成为一条新轨迹的首帧。

| 场景 | 源轨迹 0 | 源轨迹 1 | 结果 |
|---|---|---|---|
| 输入 | 20 帧，无告警 | 20 帧，含手动与自动标记 | 共 40 帧 |
| trim | 保留 20 帧 | 保留 F0–4、F8–13 | 3 条，31 帧 |
| drop | 保留 20 帧 | 整条排除 | 1 条，20 帧 |

`trim` 共保留 20 + 5 + 6 = 31 帧。如果训练需要从头到尾的一次完整示范，选择 `drop` 就能避免把动作片段当作完整任务。上面的两份结论由[脚本](examples/make_clean_demo.py)生成。若想自行判断轨迹 1，可先生成审核页，完成审核后将导出的 JSON 文件路径替换命令中的 `lab/ep1.json`，再指定新的输出目录。

```bash
robodatakit review lab/raw --episode 1 --trajectory examples/review_demo.json --output lab/review.html
```

## 2. 用同一份计划切分数值和视频

要让某一帧的位置、动作和两路画面始终对应，清洗程序先确定每段要保留的源帧范围，再让所有文件按同一组范围重建。下面列出各阶段的输入与职责。

| 文件 | 入口 | 解决的问题 |
|---|---|---|
| [`robodatakit/cli.py`](robodatakit/cli.py) | clean 子命令 | 参数、预览、错误码 |
| [`robodatakit/clean.py`](robodatakit/clean.py) | clean_dataset | 选择范围、组织步骤、临时目录和交付 |
| [`robodatakit/clean_review.py`](robodatakit/clean_review.py) | read_reviews、verify_snapshot | 防止错用旧快照或其他轨迹的审核 |
| [`robodatakit/clean_plan.py`](robodatakit/clean_plan.py) | plan_episode | 合并、求补集、整条过滤、短片段处理 |
| [`robodatakit/clean_tables.py`](robodatakit/clean_tables.py) | read_episode、make_piece、remap_splits | 源帧验证、重编号、任务与划分 |
| [`robodatakit/clean_video.py`](robodatakit/clean_video.py) | _frames、_select、write_camera、_verify | 按相机匹配显示时间戳、编码、回读和像素统计 |
| [`robodatakit/clean_tables.py`](robodatakit/clean_tables.py) | numeric_stats、pool、write_tables | 生成表格、索引、统计和逐帧对照 |
| examples/compare_clean.py | compare_clean | 分别解码输入和输出，核对逐帧映射 |

在 Python 中调用 [`clean_dataset`](robodatakit/clean.py) 也可以先预览再导出。这里要求每条轨迹都提供审核记录，并在保留帧数符合预期时写出数据。

```python
from robodatakit import clean_dataset

reviews = ["lab/ep0.json", "lab/ep1.json"]
opts = dict(mode="trim", pad=0, min_frames=2, unreviewed="error")
plan = clean_dataset("lab/raw", reviews, dry_run=True, **opts)
print(plan["plans"][1]["removed"])   # [[5, 8], [14, 20]]
print(plan["segments"])
if plan["output_frames"] == 31:
    result = clean_dataset("lab/raw", reviews, "lab/api-output", **opts)
    print(result["table_audit"])
```

预览只读源数据，复算检测结果，并检查审核时使用的相机时间戳。正式导出会按当前文件重算计划，再写入和校验视频。因此从预览到导出应使用同一份源数据。

## 3. 先确定处理范围，再解释审核结论

审核快照保存一条轨迹在导出时的全部事件及其最新结论。程序先根据收到的快照确定哪些轨迹参加本次清洗，再逐个解释事件的状态。

| 状态或情形 | 默认处理 | 可调整选项 |
|---|---|---|
| 确认异常（`confirmed`） | 将事件覆盖的帧加入排除集合，包括手动补标 | `--mode drop` 可以排除整条轨迹 |
| 误报（`dismissed`） | 该事件不触发排除 | 同帧其他确认事件仍会生效 |
| 待审（`pending`）或存疑（`uncertain`） | 停止并报告未完成数量 | `--unresolved keep` 允许跳过未决事件 |
| 缺少某条轨迹的审核文件 | 该轨迹不纳入本次导出 | `--unreviewed error` 要求全覆盖，`--unreviewed keep` 允许纳入未审核轨迹 |
| 同一轨迹两个快照 | 停止，避免覆盖彼此的结论 | 每条轨迹选择一份最终快照 |
| 所有片段都被排除 | 预览可返回空计划，正式导出停止 | 检查范围、最短长度及排除规则 |

例如，给 50 条轨迹的数据集只提供一份快照，默认只处理对应的一条。报告用 `excluded_by_scope` 记录其余 49 条的帧数，用 `cut_frames` 记录这一条中实际舍弃的帧数。原目录始终保留完整记录。使用 `--unreviewed keep` 纳入未审核轨迹时，最短片段要求仍然生效。

### 3.1 核对审核记录

`check` 的汇总报告只列出部分样例。清洗使用 [v0.4 的完整审核快照](REVIEW.md)，格式标识为 `robodatakit.review/1`。[`verify_snapshot`](robodatakit/clean_review.py) 按快照中的参数重新扫描轨迹，用时间戳、状态、动作、检测参数、相机来源和画面匹配结果重算批次标识 `run_id`。

批次一致后，程序逐项比对自动事件的标识、帧范围、规则、通道和测量值。对手动事件，程序从原始帧范围、关节与批次重建标识。若存在重复条目、缺失的自动事件或越界标记，程序会停止并报告原因。批次标识用于关联审核与数据，任务文字还要在重建任务表时独立核对。

若审核时只选了部分相机或修改了时间容差，清洗时用 `--review-camera`、`--tolerance`、`--max-skew-ms` 还原相同配置。正式导出仍包含全部相机。浏览器有时会把配置中的 `4.0` 写成 `4`，导致批次标识变化。此时用 `--trajectory` 指定原始配置文件，恢复检测时的数值表示。采用不同设置的快照可分别处理。

## 4. 将闭区间变成清洗计划

审核页面上的 `frame` 与 `end_frame` 都包含在区间内。切表时更便于使用左闭右开的区间 `[lo, hi)`，这样区间长度恰好等于 `hi - lo`。设源轨迹长为 `N`，事件两侧各扩展 `p` 帧，并把端点限制在轨迹范围内。

```python
lo = max(0, frame - p)
hi = min(N, end_frame + 1 + p)
```

没有缓冲时，单帧 F6 写成 `[6, 7)`，静止区间 F14–19 写成 `[14, 20)`。程序先确认源帧号从 0 连续递增，再用 `table.slice(lo, hi - lo)` 切表。若中途缺帧，原始帧号与行下标会错开，程序会在切表前报告问题。

现在可以直接验证开头的三条告警。这个例子只计算区间，无需下载视频。

```python
from robodatakit import plan_episode

def confirmed(name, a, b):
    return dict(id=name, frame=a, end_frame=b, review={"status": "confirmed"})

events = [
    confirmed("speed", 125, 125),
    confirmed("acc", 126, 126),
    confirmed("speed2", 126, 126),
]
p = plan_episode(266, events, pad=1)
assert p["removed"] == [[124, 128]]
assert p["kept"] == [[0, 124], [128, 266]]
assert p["kept_frames"] == 262
```

### 4.1 先合并再求补集

以下代码展开了 `plan_episode` 的区间处理。`spans` 存放加上缓冲后的三个区间。先求它们的并集，再从轨迹起点开始，把每两个排除区间之间的空隙依次取出。

```python
length = 266
spans = [(124, 127), (125, 128), (125, 128)]
merged = []
for lo, hi in sorted(spans):
    if merged and lo <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], hi)
    else:
        merged.append([lo, hi])

cursor = 0
kept = []
for lo, hi in merged:
    if cursor < lo:
        kept.append([cursor, lo])
    cursor = hi
if cursor < length:
    kept.append([cursor, length])
```

在上面的例子中，F125 扩展为 `[124, 127)`，F126 的两个事件都扩展为 `[125, 128)`。合并后只有 `[124, 128)`，所以两段保留区间分别有 124 帧和 138 帧。

[`clean_plan.py`](robodatakit/clean_plan.py) 按起点排序，只需将当前区间与最后一个合并区间比较。相邻、相交、包含和完全相同的区间由同一个条件处理。若有 m 个事件，排序成本为 O(m log m)，之后只需线性扫描，无需为每帧分配布尔标记。

### 4.2 选择过滤策略

- 局部遮挡或短时采集干扰适合 `trim`，每个连续区间单独输出。
- 训练需要完整示范、整条任务标签错误或时钟持续错位时，优先使用 `drop`。轨迹中只要有一个 `confirmed` 事件就整条排除。
- `--drop-fraction 0.3` 表示扩展和合并之后的覆盖率达到 30% 就整条排除。分母为原轨迹长度，分子为排除区间并集长度。
- `--min-frames 2` 表示默认至少保留两帧。若模型需要 16 帧动作序列，可将下限改为 16 或更大，同时检查采样器在边界的填充方式。

速度事件依赖当前帧和前一帧，加速度还需要后一帧。这正是示例选择 `--pad 1` 的原因。若审核人能准确指出受影响的时段，也可以直接标记区间。

还要检查指令指向哪个时刻。若 `action` 表示从当前状态到下一状态的指令，剪口前最后一条动作可能指向已裁去的状态。此时可以扩大人工标记区间、舍弃整条轨迹，或在训练时屏蔽片段末端的目标。

## 5. 视频怎样和数据一起被切开

### 5.1 先找到原画面，再给新画面编号

源数值表（Parquet 文件）中的 `timestamp` 从原轨迹起点计时。视频文件（MP4）中的显示时间戳（Presentation Timestamp，简称 PTS）按刻度记录，换算成秒后还要扣除视频流自身的起点。

每路相机都有独立的文件编号和片段起点。用源轨迹中第 `i` 个采样点的局部时间加上该相机的片段起点，得到画面应出现的时刻 `target`。实际显示时刻 `stamp` 减去目标时刻，就是匹配误差。

```python
target = meta[f"videos/{key}/from_timestamp"] + source_times[i]
stamp = float(frame.pts * frame.time_base - stream_origin)
skew_ms = (stamp - target) * 1000
```

以合成样例的轨迹 1 为例。F8 的局部时间为 0.8 秒，对应俯视视频的 2.8 秒和侧视视频的 3.3 秒。执行 `trim` 后，前两段一共保留 25 帧。按每秒 10 帧编码，原 F8 就变成新轨迹 2 的 F0，轨迹内时间归零，两路输出视频的显示时间都为 2.5 秒。

### 5.2 为什么不能只用秒数切 MP4

压缩视频中的画面可能依赖前面的参考帧。[`clean_video.py`](robodatakit/clean_video.py) 中的 `_frames` 先退回可解码的关键帧，再按显示顺序解码，丢弃片段开始之前的画面。搜索范围止于源轨迹右端点之前，避免误取下一条轨迹的图像。

`_select` 比较目标时刻左右两个候选，选绝对偏差较小者，等距时取更早的一帧。默认容差为半个相机采样周期加 1 微秒，也可用 `--max-skew-ms` 指定毫秒数。人工回放允许将未匹配的画面留空，训练数据导出则要求每个保留点都有独立画面。缺帧、超差或重复使用同一帧时，导出会停止并指出问题。

### 5.3 重新编码与验收

导出器从原始视频读取像素，网页里的 JPEG 缩略图只用于预览。写入时，`frame_map` 的当前长度正好是下一帧的编号。下面是 `write_camera` 写入每帧并保存时间映射的核心循环。

```python
from fractions import Fraction

for frame, first, pts, skew in _select(root, key, pieces, limit):
    frame = frame.reformat(format="yuv420p")
    frame.pts = len(frame_map)
    frame.time_base = Fraction(1, fps)
    frame.pict_type = 1 if first else 0
    dst.mux(stream.encode(frame))
    frame_map.append((pts, skew))
dst.mux(stream.encode())
```

编码器使用 H.264 格式，恒定质量参数 `crf` 设为 12，像素格式为 `yuv420p`。每段从关键帧开始，全部写完后排空编码器缓存。程序再打开输出文件，检查尺寸、格式、总帧数，以及第 k 帧的显示时间是否接近 `k / fps`。这里 `fps` 表示每秒帧数。由于重新编码会改变像素值，图像统计使用重新解码后的红、绿、蓝（RGB）三个通道。

## 6. 用一个片段表重建所有索引

[`make_piece`](robodatakit/clean_tables.py) 为每个保留片段分配新的轨迹编号和全局起点。令保留段的原始帧范围为 [a, b)，新轨迹编号为 e，前面所有保留段总长度为 G。原始帧 i 在新文件中具有以下坐标。

| 字段 | 写入值 |
|---|---|
| length | b - a |
| episode_index | e |
| frame_index | i - a |
| index | G + i - a |
| timestamp | (i - a) / fps |
| dataset_from_index | G |
| dataset_to_index | G + b - a |
| 当前相机 from_timestamp | G / fps |
| 当前相机 to_timestamp | (G + b - a) / fps |
| 当前相机 PTS | (G + i - a) / fps |

这里每个相机各有一个从零开始的输出 MP4。扩展到多个分片时，视频偏移应从**该文件的写入计数器**计算，新文件内从零开始。全局 index 仍跨文件累加。

```python
part = table.slice(a, b - a)
j = np.arange(b - a, dtype=np.int64)
columns = {
    "index": G + j,
    "episode_index": np.full(len(j), e, np.int64),
    "frame_index": j,
    "timestamp": j / fps,
}
for key, values in columns.items():
    field = part.schema.field(key)
    part = part.set_column(part.schema.get_field_index(key), field,
                           pa.array(values, type=field.type))
```

原始时刻用于视频匹配和追溯，局部新时间只用于新数据集。代码要求片段内相对于第一帧的时间与均匀采样网格偏差不超过 min(1 毫秒, 0.05 帧)。这是本工具为固定帧率导出选择的规则。大幅抖动或丢帧应先定位和处理，不能靠重新编号掩盖。

### 6.1 从 SO-101 的原 F128 找到新 F0

回到开头的例子。[SO-101 固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)共有 50 条轨迹、11,939 帧。仓库的[模拟审核快照](reference/so101-simulated-review.json)只覆盖轨迹 1，将 F125 的速度和 F126 的两条告警标为确认，其余 11 项标为误报。其余 49 条轨迹共 11,673 帧，计入 `excluded_by_scope`。加入一帧缓冲后，`cut_frames` 为 4。

| 原始帧范围 | 新轨迹 | 新局部帧 | 新全局索引 | 输出 MP4 时间区间 |
|---|---|---|---|---|
| F0–123 | 0 | 0–123 | [0,124) | [0,4.133333…) 秒 |
| F124–127 | 排除 | 无 | 无 | 无 |
| F128–265 | 1 | 0–137 | [124,262) | [4.133333…,8.733333…) 秒 |

原 F128 是原数据全局索引 303 + 128 = 431，对应局部时间 4.266667 秒，源 MP4 时刻 10.1 + 4.266667 = 14.366667 秒。新 F0 的局部时间为 0，新 MP4 时刻为 124 / 30 = 4.133333 秒。右边界 262 / 30 是开端点，最后一幅真实画面的时刻为 261 / 30。

下面的命令直接使用仓库中的模拟快照。已有相同版本的原始表格和视频时，可以跳过下载。生成的 `compare.html` 将保留段与源画面逐帧并排展示。

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit clean so101-full --review reference/so101-simulated-review.json --pad 1 --dry-run
robodatakit clean so101-full --review reference/so101-simulated-review.json --pad 1 --output so101-trim
python examples/compare_clean.py so101-full so101-trim --episode 1 --output compare.html
```

### 6.2 保留任务含义和原有划分

F128 变成新轨迹的首帧，关联的任务仍应与原来相同。`meta/tasks.parquet` 用任务文本作为 pandas 行索引，用 `task_index` 标记任务编号。程序按首次出现的顺序为保留任务从零连续编号，再同步更新每帧的 `task_index` 和每条轨迹的 `tasks`。若源数据缺少任务表，只有单一任务编号与单一任务名称明确对应时才能恢复映射。

```python
task_ids = [vocab.setdefault(label, len(vocab)) for label in labels]
pd.DataFrame({"task_index": list(vocab.values())},
             index=list(vocab)).to_parquet(output / "meta/tasks.parquet")
```

源数据带有 train、test 等划分时，同一父轨迹的所有片段必须留在原划分。若把它们随机分入训练集和测试集，同一场景和重复动作可能造成评估泄漏。v0.5 支持互不重叠的起止轨迹编号范围，重建新的范围，省略没有数据的划分。没有 splits 的早期样例默认使用 train。

## 7. 导出文件和统计量

```text
cleaned/
├── data/chunk-000/file-000.parquet
├── videos/
│   ├── observation.images.up/chunk-000/file-000.mp4
│   └── observation.images.side/chunk-000/file-000.mp4
├── meta/
│   ├── info.json
│   ├── tasks.parquet
│   ├── stats.json
│   └── episodes/chunk-000/file-000.parquet
└── robodatakit/
    ├── report.json
    └── lineage.parquet
```

- data 保留原始 observation.state 和 action 及其类型，不对动作插值。新的索引和时间与视频严格对应。
- meta/episodes 保存每段的表格偏移、各相机视频区间、任务和 stats 各列。info.json 记录新计数、划分、特征及视频编码信息。
- stats.json 按实际保留的数据重新计算 min、max、mean、std、count。相机使用 0 到 1 的 RGB 值，统计量形状为 [3,1,1]，count 记录帧数。当前没有生成分位数，使用分位数归一化的策略应另行计算。
- `report.json` 记录策略、审核快照摘要、确认事件标识、原始删除区间、过短区间、整轨丢弃原因、源段到新轨迹的映射以及视频偏差。保留原审核 JSON 可查备注。
- lineage.parquet 每个保留样本一行，另存源轨迹、源帧号、源全局索引、源时刻、源任务、各相机源 PTS、匹配误差和新 PTS。没有把调试列混入训练数据特征。

### 7.1 正确合并统计量

两条轨迹的平均值可能不同，所以分别求标准差再平均会遗漏轨迹之间的变化。设第 j 段有 n_j 个样本、均值 m_j、总体标准差 s_j。对每个特征维度计算加权平均与总体方差。

```python
mu = np.average(means, axis=0, weights=counts)
variance = np.average(stds**2 + (means - mu)**2, axis=0, weights=counts)
std = np.sqrt(variance)
```

例如 [1,1] 和 [7,7] 两段各自的标准差都是 0，整体标准差为 3。图像按相机分别汇总，同一相机的图像尺寸固定，按帧数加权等价于按像素数加权。如果要做严格的跨划分评估，请另外只用训练划分估计训练归一化参数，不要把验证集或测试集的分布引入训练。

### 7.2 从新索引追溯到原始数据

在合成样例中验证所有训练向量是否原样保留。

```python
import pyarrow.parquet as pq

src = pq.read_table("lab/raw/data/chunk-000/file-000.parquet").to_pylist()
out = pq.read_table("lab/trim/data/chunk-000/file-000.parquet").to_pylist()
mapping = pq.read_table("lab/trim/robodatakit/lineage.parquet").to_pylist()
assert len(mapping) == len(out)
for m in mapping:
    old = src[m["source_index"]]
    new = out[m["index"]]
    assert old["observation.state"] == new["observation.state"]
    assert old["action"] == new["action"]
print(mapping[25])
```

上面的快捷索引只适用于按全局 index 排列的单分片练习。多分片源数据先从 manifest 找到源文件，再按 episode_index 和 frame_index 定位。

## 8. 验证动作窗口是否跨过剪口

导出首先写目标目录旁的临时目录。程序重新解码输出 MP4、回读 Parquet、核对任务表、运行 check。所有步骤成功后才把临时目录重命名为目标目录。普通错误会清除临时副本。已有路径和源数据集内部的输出路径都会被拒绝。

```bash
python -m unittest discover -s tests -v
robodatakit check lab/trim
robodatakit replay lab/trim --episode 2 --output lab/after.html
```

内置 check 只覆盖表格。要直接验证训练时能读到哪些帧，可以在另一个 Python 3.12 环境安装 LeRobot 0.4.4，并用官方读取器逐帧核对。示例使用 PyAV 后端，环境需有与 PyTorch 匹配、支持该后端的 torchvision。

```bash
python -m pip install "lerobot==0.4.4" "av==15.1.0" "torch==2.8.0" "torchvision==0.23.0" "datasets==4.4.2"
python tests/verify_lerobot.py lab/trim --all
# 已生成上面的 SO-101 剪辑样例时再运行这一行
python tests/verify_lerobot.py so101-trim --all
```

测试在每一帧查询前一帧、当前帧和后一帧的 `action`。新片段首帧之前和末帧之后的位置都应带有填充标记 `action_is_pad`。如果查询越过剪切点，测试中的断言就会失败。运行脚本时请保留 Python 的默认断言设置。

用 LeRobot 0.4.4 和 PyAV 15.1.0 逐帧读取，合成样例的 `trim` 输出有 31 个样本和 62 幅画面，`drop` 输出有 20 个样本和 40 幅画面。SO-101 样例有 262 个样本和 524 幅画面，两段动作窗口分别在剪口两侧结束和开始。动作边界、任务与数值统计均通过检查。

## 9. 判断保留片段适合哪种训练

这套流程面向标准 LeRobot v3.0 数值表与视频，要求数据集采样率为整数，帧号连续，使用标准的 `observation.state` 和 `action` 向量。每路相机输出无音轨的彩色视频，宽高均为偶数。一次导出写一个数据分片、一个轨迹元数据分片和每台相机一个视频分片。视频逐帧处理，表格和来源映射保存在内存。

剪切会改变任务边界。例如片段末帧可能只是原示范的中途，原有的任务终止标记 `next.done` 和奖励需要按新边界重新定义。导出器遇到这类额外字段、深度视频或内嵌图像时会提示格式不匹配。

如果训练需要完整的成功示范，优先按整条轨迹筛选。若训练目标是从局部观测预测动作，还要复核片段长度、历史窗口、末端指令和任务描述。开头保留的 262 帧满足时间连续性的要求，至于哪些片段最值得训练，还需要结合画面质量、动作平滑性和审核结果来判断。

参考 [LeRobot v3.0 数据集指南](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)、[官方数据集工具](https://huggingface.co/docs/lerobot/using_dataset_tools) 和 [公开样例元数据](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657/meta)。

下一篇介绍[如何将这些证据汇总为七维质量评分](QUALITY.md)。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
