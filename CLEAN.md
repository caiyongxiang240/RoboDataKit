# RoboDataKit v0.5 · 从审核记录到可回读的 LeRobot 数据集

假设一条 266 帧的抓取轨迹中，F125 和 F126 被标为问题帧。每边再留一帧缓冲，排除 F124 到 F127。剩下的 F123 和 F128 在新文件里可以相邻，在机器人运动中相隔了 5 个采样周期。把它们写进同一条轨迹会制造原本不存在的单步运动。

v0.5 把每段连续保留帧写成独立的 episode。新的 episode 可以共用一个 MP4。训练时由 episode 元数据约束动作窗口，防止跨越剪切点。目录和分片设计可对照 [LeRobotDataset v3.0 官方说明](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)。

## 1. 最短可复现实验

解压源码后进入 RoboDataKit 目录。建议 Python 3.11 或 3.12，以下命令适用于 macOS 和 Linux。输出请使用新路径。安装 clean 会同时安装回放依赖，需使用提供 libx264 的 PyAV 构建。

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

打开 lab/compare.html，观察源 F4、F5、F7、F8 的变化。画面里印着原帧号，页面显示重新编号的结果。视频上的旧帧号是校验卡的图案。两台相机故意使用不同视频分片，侧视相机多出 0.5 秒片头。

| 场景 | 源轨迹 0 | 源轨迹 1 | 结果 |
|---|---|---|---|
| 输入 | 20 帧，无告警 | 20 帧，含手动与自动标记 | 共 40 帧 |
| trim | 保留 20 帧 | 保留 F0–4、F8–13 | 3 条，31 帧 |
| drop | 保留 20 帧 | 整条排除 | 1 条，20 帧 |

这些结论由脚本生成，可反复运行测试。真实项目应使用审核人员在 v0.4 网页导出的 JSON。可以先执行以下命令，打开网页后分别完成审核并导出，再把下载的文件路径传给 clean。

```bash
robodatakit review lab/raw --episode 1 --trajectory examples/review_demo.json --output lab/review.html
```

## 2. 从审核到导出，源码按这个顺序读

| 入口 | 读什么 | 解决的问题 |
|---|---|---|
| robodatakit/cli.py | clean 子命令 | 参数、预览、错误码 |
| robodatakit/clean.py | clean_dataset | 选择范围、组织步骤、临时目录和交付 |
| robodatakit/clean_review.py | read_reviews、verify_snapshot | 防止错用旧快照或其他轨迹的审核 |
| robodatakit/clean_plan.py | plan_episode | 合并、求补集、整条过滤、短片段处理 |
| robodatakit/clean_tables.py | read_episode、make_piece、remap_splits | 源帧验证、重编号、任务与划分 |
| robodatakit/clean_video.py | _frames、_select、write_camera、_verify | 按相机选 PTS、编码、回读和像素统计 |
| robodatakit/clean_tables.py | numeric_stats、pool、write_tables | 生成表格、索引、统计和逐帧对照 |
| examples/compare_clean.py | compare_clean | 分别解码输入和输出，核对逐帧映射 |

Python API 与命令行共用同一个入口。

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

预览会重新读取数据、复算检测和核对视频时间戳。不会写出数据集或调用视频编码器。正式导出会再次计算计划，以当前文件为准，并额外验证实际编码结果。不要在导出过程中改写源数据。

## 3. 哪些审核结论可以触发清洗

| 状态或情形 | 默认处理 | 可调整选项 |
|---|---|---|
| confirmed | 自动命中和人工标注都加入排除集合 | --mode drop 可以过滤整条 |
| dismissed | 该事件不触发排除 | 同帧其他确认事件仍会生效 |
| pending 或 uncertain | 停止并报告未完成数量 | --unresolved keep 忽略这两类触发条件 |
| 未提供某条轨迹的 JSON | 该轨迹不纳入本次导出 | --unreviewed error 要求全覆盖，keep 允许纳入未审核轨迹 |
| 同一轨迹两个快照 | 停止，避免覆盖彼此的结论 | 每条轨迹选择一份最终快照 |
| 所有片段都被排除 | 预览可返回空计划，正式导出停止 | 检查范围、最短长度及排除规则 |

**范围和清洗损失分开统计。** 只给一份 JSON 时，其他轨迹在原目录中保持原样。报告的 excluded_by_scope 是未纳入本次处理的帧数，cut_frames 是选中范围内实际舍弃的数量。unreviewed=keep 仍会执行全局最短片段要求。

### 3.1 核对审核记录

旧版 check 报告只有每条规则的部分示例。clean 要求 v0.4 的完整 robodatakit.review/1 快照。程序按其中配置重新执行检测器，复用 v0.4 的 run_id 算法。时间戳、状态、动作、检测参数、相机来源和对应视频 PTS 等必须与原审核匹配。

先验证 run_id，再核对所有自动事件的 ID、帧范围、规则、通道和测量值。手工事件用原始帧范围、关节与批次重建 ID。重复项、缺失的自动候选、越界标记都不能进入清洗计划。此校验用于防止错配，不能证明是谁做的判断。原始 v0.4 批次标识不覆盖任务文字，任务表还要独立核对。

当 v0.4 选择了部分相机或自定义参数时，clean 也要使用相同的 --review-camera、--tolerance、--max-skew-ms。导出仍涵盖全部相机。浏览器可能将配置中的 4.0 写成 4，旧批次的序列化会受影响。可加 --trajectory 原始配置文件恢复精确表示。不同回放设置的快照应分别处理。程序不会绕过批次检查。

## 4. 将闭区间变成清洗计划

v0.4 的 frame 与 end_frame 包含首尾。v0.5 的区间全部左闭右开。当源长度为 N、前后缓冲为 p 时，排除区间为

```python
lo = max(0, frame - p)
hi = min(N, end_frame + 1 + p)
```

单帧 F6 变为 [6, 7)。包含 F14 和 F19 的静止段变为 [14, 20)。由此区间长度恰好是 hi - lo，且可以直接使用 table.slice(lo, hi - lo)。输入需先验证原始帧号从 0 连续递增。若发生缺帧，v0.4 中的 slot 和原始 frame 可能不同，本版会拒绝按稠密下标误切。

以下可独立运行，不需要 MP4。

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

```python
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

按起点排序后，只需要判断当前区间能否并入最后一个区间。相邻、相交、包含、同帧多规则都可以处理。m 个事件的时间复杂度为 O(m log m)，无需为每一帧分配布尔掩码。

### 4.2 选择过滤策略

- 局部遮挡、短时采集干扰适合 trim，每个连续区间单独输出。
- 需要完整成功示范、整条任务标签错误、持续时钟错位等情况，优先使用 drop。轨迹只要有一个 confirmed 就整条排除。
- --drop-fraction 0.3 表示扩展和合并之后的覆盖率达到 30% 就整条排除。分母为原轨迹长度，分子为区间并集长度。该值仅为示例。
- --min-frames 2 是默认的工程下限。若模型需要 16 帧动作序列，可按任务设置 16 或更大，仍要检查采样器在边界的填充方式。

注意速度事件 F_i 用到了 F_(i-1) 和 F_i，加速度还用到 F_(i+1)。--pad 1 是可选的对称缓冲。它不能判断真实问题帧，审核人员也可以直接标注精确区间。若 action 表示从当前状态到下一状态的指令，剪口前最后一条动作可能指向已裁去的状态。应检查动作定义，必要时扩展人工区间、丢弃完整轨迹或在下游屏蔽末端目标。

## 5. 视频怎样和数据一起被切开

### 5.1 三种时间

1. 原 Parquet 的 timestamp 以原轨迹起点为参照。
2. 原 MP4 的 PTS 是该视频分片中的显示时间。解码时应扣除流自身起点。
3. 新 timestamp 从每段的 0 开始，新 MP4 的 PTS 从整个输出文件的 0 开始。

每路相机都具有独立的文件号和起点。对来源为第 i 行的图像，先计算该相机目标时间。

```python
target = meta[f"videos/{key}/from_timestamp"] + source_times[i]
stamp = float(frame.pts * frame.time_base - stream_origin)
skew_ms = (stamp - target) * 1000
```

合成例子中的原轨迹 1，F8 的局部时间为 0.8 秒，上方相机的分片内时刻为 2.8 秒，侧面相机为 3.3 秒。保留轨迹 0 和 1 的 trim 方案中，它变成新轨迹 2 的 F0，两个输出 MP4 的时刻均为 2.5 秒。

### 5.2 为什么不能只用秒数切 MP4

直接从压缩视频的任意字节切开可能缺少解码参考帧。clean_video._frames 先回退到可解码的关键帧，按显示顺序解码，再丢掉片头。只在源轨迹对应的半开视频区间内选帧，不借用相邻轨迹的图像。

_select 每次维护目标时刻左右两个候选，选绝对偏差较小者，等距时选更早者。默认容差为半个相机采样周期加 1 微秒，或由 --max-skew-ms 显式设定。缺失、超差、同一视频帧被多个输出样点复用都将停止导出。这样可以发现重复帧风险，但无法由文件时间证明真实硬件同步。

### 5.3 重新编码与验收

导出从原始视频读取像素。网页中的缩略 JPEG 只做预览。下面为写入循环的重点，完整资源管理见 clean_video.py。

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

输出采用 H.264、CRF 12、yuv420p。每条新轨迹从关键帧开始，编码器最后需要排空缓存。重新打开 MP4，核对第 k 幅画面的 PTS 是否近似 k/fps，并检查尺寸、格式、总帧数。重编码有损，需要对像素敏感的训练场景单独评估。统计使用输出 MP4 解码后的实际 RGB。

## 6. 用一个片段表重建所有索引

令保留段的原始帧范围为 [a, b)，新轨迹编号为 e，前面所有保留段总长度为 G。原始帧 i 在新文件中具有以下坐标。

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

### 6.1 贯穿示例

使用 [SO-101 固定数据版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。原始 50 条轨迹共 11939 帧，只提供轨迹 1 的模拟审核文件。其余 49 条、11673 帧在本次演示范围之外。14 条候选中模拟确认 F125 的速度和 F126 的两条告警，其余模拟判为误报。这个设置仅验证清洗流程，不能当作真实故障或训练质量标签。

| 原始帧范围 | 新轨迹 | 新局部帧 | 新全局索引 | 输出 MP4 时间区间 |
|---|---|---|---|---|
| F0–123 | 0 | 0–123 | [0,124) | [0,4.133333…) 秒 |
| F124–127 | 排除 | 无 | 无 | 无 |
| F128–265 | 1 | 0–137 | [124,262) | [4.133333…,8.733333…) 秒 |

原 F128 是原数据全局索引 303 + 128 = 431，对应局部时间 4.266667 秒，源 MP4 时刻 10.1 + 4.266667 = 14.366667 秒。新 F0 的局部时间为 0，新 MP4 时刻为 124 / 30 = 4.133333 秒。右边界 262 / 30 是开端点，最后一幅真实画面的时刻为 261 / 30。

把另附样例包解压到项目目录下，确保能访问 sample/simulated-review-ep1.json。若已有匹配的原始数据，跳过下载。下载脚本固定了修订版本。

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit clean so101-full --review sample/simulated-review-ep1.json --pad 1 --dry-run
robodatakit clean so101-full --review sample/simulated-review-ep1.json --pad 1 --output so101-trim
python examples/compare_clean.py so101-full so101-trim --episode 1 --output compare.html
```

### 6.2 重新建立任务和训练集边界

tasks.parquet 保存 task_index，并将任务文本作为 pandas 行索引。输出只保留使用过的任务，按首次出现建立稠密字典。每帧的 task_index 和每条轨迹的 tasks 列表保持一致。早期测试数据缺少任务表时，只能在单一任务 ID 与单一名称能明确对应的情况下恢复映射。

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
- report.json 记录策略、审核快照摘要、确认事件 ID、原始删除区间、过短区间、整轨丢弃原因、源段到新轨迹的映射以及视频偏差。保留原审核 JSON 可查备注。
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

## 8. 交付前验证

导出首先写目标目录旁的临时目录。程序重新解码输出 MP4、回读 Parquet、核对任务表、运行 check。所有步骤成功后才把临时目录重命名为目标目录。普通错误会清除临时副本。已有路径和源数据集内部的输出路径都会被拒绝。

```bash
python -m unittest discover -s tests -v
robodatakit check lab/trim
robodatakit replay lab/trim --episode 2 --output lab/after.html
```

内置 check 只覆盖表格。更强的验收是在另一个 Python 3.12 环境安装 LeRobot 0.4.4，并用官方读取器逐帧核对。示例使用 PyAV 后端，环境需有与 PyTorch 匹配、支持该后端的 torchvision。

```bash
python -m pip install "lerobot==0.4.4" "av==15.1.0" "torch==2.8.0" "torchvision==0.23.0" "datasets==4.4.2"
python tests/verify_lerobot.py lab/trim --all
python tests/verify_lerobot.py sample/cleaned --all
```

测试把 action 的查询窗口设成前一帧、当前帧和后一帧。每个新片段首帧的前一项、末帧的后一项必须标为 action_is_pad。核对这一行为可以直接发现跨剪切点的训练窗口错误。不要用关闭断言的 python -O 模式运行该脚本。

实测使用 LeRobot 0.4.4 与 PyAV 15.1.0。合成 trim 读取 31 个样本和 62 幅画面，drop 读取 20 个样本和 40 幅画面。SO-101 剪辑样例读取 262 个样本和 524 幅画面，动作边界、任务与数值统计通过。该结果只保证本次测试覆盖的格式与读取器行为。

## 9. 适用范围

- 标准 LeRobot v3.0 Parquet 加 MP4，整数采样率，稠密递增帧，标准 action 和 observation.state 向量。支持多台无音轨、偶数尺寸 RGB 相机。
- 对额外特征、深度视频、内嵌图片、奖励或 next.done 等需要特定重标规则的字段，当前版本会拒绝导出。不要直接复制旧的终止或成功标志到新片段。
- 单次导出打包为一个数据分片、一个轨迹元数据分片和每台相机一个视频分片。视频逐帧处理，表格和映射保存在内存。超大语料应扩展为分片滚动写入。
- 数据集格式能回读、相机画面能按文件时间匹配、训练任务仍有完整语义，是三个不同的验收目标。任务级成功示范宜优先整轨筛选。局部片段用于行为克隆前，应复核任务描述、动作定义、窗口长度、观测历史及裁剪边界。

参考 [LeRobot v3.0 数据集指南](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)、[官方数据集工具](https://huggingface.co/docs/lerobot/using_dataset_tools) 和 [公开样例元数据](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657/meta)。
