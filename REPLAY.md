# RoboDataKit v0.3 · 视频与关节曲线同步回放

回放轨迹 1 的第 7 帧，进度条显示 0.7 秒，俯视相机显示 2.7 秒，侧视相机却显示 3.2 秒。三个时刻能指向同一个动作吗？

答案取决于每个时钟从哪里开始计时。进度条从当前轨迹的起点算起，相机从各自视频文件的起点算起。俯视视频在这条轨迹之前已经录了 2 秒，侧视视频还多出 0.5 秒片头。给每路视频加上各自的偏移量，两个画面就能对上同一条关节记录。

## 1. 用画面上的帧号验证同步

[合成样例](examples/make_replay_demo.py)把轨迹号、帧号和文件时间直接画在视频上。即使程序把时间标签算对了，选错的画面仍会暴露问题。轨迹和帧都从 0 编号。

在仓库根目录运行以下命令。示例使用 macOS 或 Linux 的终端，Windows 用户可用 `.venv\Scripts\Activate.ps1` 激活环境。数据目录和输出文件请使用新路径，回放文件保存在源数据集以外。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_replay_demo.py demo-replay
python -m robodatakit replay demo-replay --episode 1 --output demo.html
python -m unittest discover -s tests -v
```

用浏览器打开 `demo.html`，选择第 0 轴 `x`，拖到第 7 帧。两幅画面都应标有 `EPISODE 1` 和 `FRAME 07`。核对开头的三个时刻后，再验证[上一节的速度和加速度](TRAJECTORY.md)是否落在正确的画面上。样例令位置 q 随轨迹时间 t 的平方变化，每隔 0.1 秒记录一次。

| 量 | 确认方法 | 第 7 帧的预期值 |
|---|---|---:|
| 位置 | q(t) = t² | 0.49 |
| 右端标记的平均速度 | (0.49 − 0.36) / 0.1 | 1.30 |
| 居中加速度 | (1.50 − 1.30) / 0.1 | 2.00 |

按空格播放或暂停，用左右方向键逐帧查看。切换到 0.25× 或 2× 后再回到第 7 帧，位置、速度和加速度的读数应保持一致。倍速只影响屏幕上的播放进度，计算始终使用采集时间。

## 2. 在真实抓取中定位第 124 帧

SO-101 是一款用于采集抓取示范的机械臂。真实录像中没有画上帧号的校验卡，我们改用数据集的轨迹清单定位视频片段。以下命令取得[固定版本的 SO-101 抓取数据](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)，两路视频共约 85.7 MB。若已有含视频的同版本数据，直接运行第二行。仅下载过数值表时，请为完整数据另选目录。

```bash
sh examples/fetch_so101.sh so101-full --video
python -m robodatakit replay so101-full --episode 1 --width 512 --output so101.html
```

在 `so101.html` 中选择夹爪位置 `gripper.pos`，定位到第 124 帧。两幅画面与数值都嵌在这个离线文件中。分享包含原始画面的回放时，请一并保留[数据来源与处理说明](reference/SO101-NOTICE.md)和 [Apache 2.0 许可](reference/SO101-LICENSE.txt)。

### 只选择一台相机

```bash
python -m robodatakit replay so101-full --episode 1 --camera observation.images.side --max-skew-ms 12 --output side.html
```

`--camera` 可重复指定。省略时使用所有相机。缺少整份 MP4 视频文件时程序会报告路径并停止。单个时间点找不到合格画面时，只在相应视角显示未匹配，其他视角和关节数据继续回放。

### 读取对应的关节数值和画面时间

在 Python 中，`build_replay` 把同一采样点的状态和两路画面放在各数组的相同位置。`q`、`v`、`a` 分别表示位置、速度和加速度。每路相机的 `pts` 是相对视频流起点的显示秒数，`skew_ms` 是实际画面与目标时刻的时间差，单位为毫秒。

```python
from robodatakit.replay import build_replay

data = build_replay("so101-full", episode=1, width=512)
i = data["frames"].index(124)
j = data["axes"].index("gripper.pos")
print(data["times"][i])
print([None if data[k][i] is None else data[k][i][j] for k in ("q", "v", "a")])
for cam in data["cameras"]:
    print(cam["key"], cam["pts"][i], cam["skew_ms"][i])
```

`frames.index(124)` 先找到帧号对应的数组下标。假如前面丢过一帧，数组下标会向前移动，原始帧号仍为 124。缺少有效差分时，代码保留 `None`，让回放显示空缺。

## 3. 从轨迹时刻换算出画面时刻

用第 124 帧核对清单时，会遇到四个指向同一次采样的坐标。

| 名称 | 含义 | SO-101 轨迹 1 的实例 |
|---|---|---|
| `index` | 数据集全局帧号 | 427 |
| `frame_index` | 当前轨迹内部的帧号 | 124 |
| `timestamp` | 当前轨迹的相对采样秒数 | 约 4.133333 秒 |
| 视频流内时间 | 该相机分片中，画面相对视频流起点的显示秒数 | 约 14.233333 秒 |

[LeRobot v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) 把一次连续示教称为一条轨迹（`episode`）。多条轨迹可以共用一个 Parquet 数值表或 MP4 视频文件，每个这样的文件称为一个分片。数值表和每路视频各自编号。[`replay.py`](robodatakit/replay.py) 中的 `_manifest` 按轨迹号 `episode_index` 查清单，要求恰好找到一条记录，再分别确定各个文件的位置。

```text
meta/info.json                              数据布局、采样率、通道名
meta/episodes/chunk-*/file-*.parquet        每条轨迹的存储位置
  data/chunk_index + data/file_index        数值表所在分片
  videos/{key}/chunk_index + file_index     这一路相机所在分片
  videos/{key}/from_timestamp               这个视频片段的起点
  videos/{key}/to_timestamp                 这个视频片段的终点，不含该点
```

以轨迹 1 为例，SO-101 的两路相机都指向各自视频文件里的区间 [10.1, 18.9666667)。数据表中有 266 行，最后一次采样约在 8.833333 秒。这一行对应的画面时间约为 18.933333 秒。进度条结束在最后一个采样点，区间右端则是下一段的分界。二者相差一个采样周期是正常现象。

## 4. 用显示时间戳寻找相机画面

### 4.1 用时刻乘以帧率，为什么会少一帧

设 `t` 为轨迹时刻，`fps` 为每秒帧数。直接取整数 `int(t * fps)` 容易受浮点舍入影响。第 124 帧在表中实际读到约 4.133333206 秒，乘 30 得到 123.999996，直接截断得到 123。若还忽略了分片内的偏移，甚至会读到另一条轨迹。

视频解码库 PyAV 为每帧提供显示时间戳（Presentation Timestamp，简称 PTS）。原始 PTS 按刻度计数，时间基 `time_base` 给出每个刻度占多少秒。`_decode_clip` 先将刻度换算成秒，再扣除视频流自身的起点。[PyAV 时间文档](https://pyav.org/docs/develop/api/time.html) 说明了二者的关系。此处按视频流起点为零解释清单的相机偏移。该假设在本例两个视频流的起点均为 0 时可直接验证。

```python
origin = (stream.start_time or 0) * stream.time_base
stamp = float(frame.pts * frame.time_base - origin)
target = camera_start + episode_timestamp
```

真实的 SO-101 视频时基为 1/15360 秒，轨迹 1 第一帧的 PTS 为 155136，因此该帧显示时间为 10.1 秒。时间基与视频采样周期不同。相邻两帧 PTS 差 512 个刻度，才等于 1/30 秒。

### 4.2 从哪个位置开始解码

压缩视频的一些画面依赖前面的参考帧。[PyAV seek](https://pyav.org/docs/develop/api/container.html) 在传入 stream 后，定位参数使用这条流的时间基。程序向前定位到可解码关键帧，再顺序解码，仅保留片段内的画面。片段边界留 1 微秒浮点余量。缺失或非递增的 PTS 不加入候选列表。

```python
offset = (stream.start_time or 0) + math.floor(start / float(stream.time_base))
container.seek(offset, stream=stream, backward=True, any_frame=False)
```

### 4.3 最近时间匹配与容差

在单个相机片段内，画面显示时间已按升序排列。二分查找可以快速定位目标时刻左右两幅画面。距离相同时取较早帧。只有误差在容差内才记录匹配。每路相机的默认容差为标称视频周期的一半外加 1 微秒，优先取相机的 `video.fps`，缺失时用数值表的 `fps`。每秒 30 帧时，容差约为 16.668 毫秒。可通过 `--max-skew-ms` 传入固定毫秒数覆盖。

```python
target = start + t
k = _nearest(stamps, target, limit_ms / 1000)
if k is None:
    image, skew_ms = None, None
else:
    image = images[k]
    skew_ms = (stamps[k] - target) * 1000
```

`skew_ms` 为正表示画面略晚，为负表示略早。搜索范围止于当前轨迹的右边界之前。相机采样较慢时，相邻记录可能复用同一张画面。这里以关节时间为准，为每个采样点选最近的画面，适合人工复核。若用画面训练控制策略，还要保证决策时已经能看到这幅画面，[视觉训练](VISION.md)为此只向过去查找。

## 5. 把速度与加速度标在正确的帧上

现在已经知道第 124 帧应显示哪两幅画面。曲线还要回答一个问题，算出第 124 帧的加速度需要读到哪一帧？

`replay.py` 中的 `_traces` 读取一条轨迹，给每个采样点分配数组下标 `slot`。位置、速度、加速度和各路相机的 `images`、`pts`、`skew_ms` 数组长度相同，缺值用 `None` 占位。

回放需要每个窗口的读数，只有峰值的汇总报告无法还原整条曲线。`TrajectoryMonitor._measure` 通过 `on_measure=collect` 回调送出每个有效窗口的有符号向量。回调根据检测器指定的位置填写曲线。

```python
def collect(rule, sample, value):
    i = sample.loc["slot"]
    if rule == "joint_speed":
        v[i] = value.tolist()
    elif rule == "joint_acceleration":
        a[i] = value.tolist()
```

### 时间归属决定了曲线的位置

令 `h[i]` 表示相邻两次采样的时间差。下面的关系式给出曲线中每个点的来源。

```python
h[i] = t[i] - t[i-1]
v[i] = (q[i] - q[i-1]) / h[i]
a[i] = 2 * (v[i+1] - v[i]) / (h[i+1] + h[i])
```

- 位置是原始观测。速度是区间平均值，标在右端 i。首帧没有前一帧，显示空值。
- 加速度比较相邻两个区间的速度，中点间距为两个间隔之和的一半。它标在中间帧 i，首尾都为空。若用于在线系统，至少等到下一帧才能得出这种居中估计。
- 缺帧、无效状态或超容差时间间隔会打断差分。曲线在相应位置断开，缺失值不填 0。重复或倒退的帧号、时间戳会让主时间轴含糊，回放导出会拒绝并提示具体行。
- `--tolerance` 控制数值相邻间隔的相对容差，默认 0.2。它与视频匹配的 `--max-skew-ms` 是两个独立参数。

### 实测三帧

在真实样例中选择 gripper.pos，逐帧查看即可复现。数值有舍入差异。第 124 帧的加速度由第 124、125 帧标出的两个区间速度计算。

| 帧号 | 轨迹时刻（s） | 画面 PTS（s） | 位置 | 速度 | 加速度 |
|---:|---:|---:|---:|---:|---:|
| 123 | 4.100 | 14.200 | 22.215 | −66.443 | −1087.250 |
| 124 | 4.133 | 14.233 | 18.792 | −102.685 | −1449.667 |
| 125 | 4.167 | 14.267 | 13.758 | −151.007 | −241.611 |

第 124 帧的速度来自第 123 到 124 帧，计算加速度还要等第 125 帧。上表保留数据集的原始位置单位。解释峰值时，应同时检查位置单位、观测噪声和当时的动作。

## 6. 让所有画面与曲线一起更新

播放器把对齐后的数据、压缩成 JPEG 的画面和交互代码装入同一个网页。[`player.html`](robodatakit/player.html) 用一个游标同时控制视频与曲线，浏览器可直接离线打开。导出文件的大小随帧数、画面宽度和相机数量增长。检查长轨迹时，可用 `--width` 缩小画面，或用 `--camera` 只选一路。

| 函数 | 如何保持同步 |
|---|---|
| `draw`、`mark` | 切换关节或改变尺寸时重绘曲线，逐帧只移动游标、数值与圆点 |
| `nearest` | 在数值时间轴上二分查找最接近目标秒数的记录 |
| `images`、`paint` | 解码相机图像并画入画布，未匹配时清屏 |
| `show` | 所有相机就绪后一起更新画面、游标和时间标签 |
| `tick`、`toggle` | 根据浏览器时钟与播放倍速计算轨迹时刻 |
| `seek`、`locate` | 统一处理逐帧、拖动进度条与点击曲线的定位请求 |

播放时，目标秒数为起播时的轨迹时间加上播放期间经过的真实秒数乘以倍速。浏览器的 [requestAnimationFrame](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame) 回调频率随显示器和负载变化。用时钟求目标时刻，可在慢设备上跳过来不及呈现的帧，恢复后所有视角仍按同一个游标更新。需要逐帧核验时请暂停并使用左右方向键。

```javascript
const t = startT + Math.max(0, ms - anchor) * 0.001 * rate
show(nearest(t))
```

暂停和拖动都可能打断异步解码。若先请求第 124 帧，随即请求第 80 帧，即使第 124 帧较晚解码完成，也必须丢弃这个过时结果。播放器给每次请求分配递增编号 `ticket`，只显示最新请求返回的画面。

```javascript
const token = ++ticket
const ready = await images(i)
if (token !== ticket) return
index = i
views.forEach((view, k) => paint(view, k, i, ready[k]))
plots.forEach(mark)
```

曲线共用真实秒数范围。设左边距 L、右端坐标 R，横坐标为 `L + (t − first) / (last − first) × (R − L)`。用户点击时做逆变换得到秒数，再找到最近的一行。三张图分别缩放纵轴，横轴始终相同。

## 7. 用像素和时间戳交叉验证

`tests/test_replay.py` 在离线环境生成两段共用同一视频文件的测试数据，第二台相机有 0.5 秒的前导画面。测试读取实际 JPEG 像素颜色及移动标记位置，比只检查返回的时间标签更能发现错帧。

四个回归测试分别检查画面、边界、导数和缺帧。

1. `test_camera_offsets_pts_and_actual_images` 检查双相机独立偏移，以及解码像素是否真的对应目标帧。
2. `test_exclusive_stop_never_borrows_next_episode` 在相邻轨迹交界处制造一个更近的下一段首帧，确认它不会被借用。
3. `test_nonuniform_sampling_right_velocity_centered_acceleration` 以 q=t² 和不等采样间隔验证加速度为 2。
4. `test_missing_frame_does_not_get_renumbered_or_bridged` 确认丢帧后不重编号，导数不跨越缺口。

回到开头的三个时刻。三者正确换算后，能确认视频文件里的画面与清单指定的时刻一致。若相机实际晚曝光 100 毫秒，写入文件时又沿用了原先的时间戳，匹配误差仍可能接近零。测量这种采集延迟，需要同时出现在画面和传感器记录里的独立同步事件。

现在把夹爪从第 124 帧再向前播放两帧。第 126 帧的速度和加速度会同时超过[演示配置](examples/so101_review.json)中的筛查阈值。下一篇用[异常定位与人工审核](REVIEW.md)说明怎样对同一画面上的两条告警分别作出判断。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
