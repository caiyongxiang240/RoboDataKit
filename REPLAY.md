# RoboDataKit v0.3 · 视频与关节曲线同步回放

从一个可复现的问题入手。拖到机器人轨迹 1 的第 124 帧时，两个相机应该显示哪一张图？第 124 帧的速度和加速度分别需要哪些数据？快速拖到第 80 帧时，怎样阻止旧画面晚到并覆盖新画面？

v0.3 针对单条 LeRobot v3.0 轨迹提供本地离线回放。Python 负责解码、匹配与差分，浏览器负责播放与交互。下文行号对应 v0.3.0 源码包，演示数值来自实际运行结果。示例中的帧号从 0 开始。

## 1. 先运行带编号的双相机测试

从解压后的 RoboDataKit 目录运行。示例命令适用于 macOS / Linux。首次安装依赖需要联网。Windows 用户可以用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_replay_demo.py demo-replay
python -m robodatakit replay demo-replay --episode 1 --output demo.html
python -m unittest discover -s tests -v
```

直接在浏览器中打开 demo.html。生成数据和报告需要使用新的名称。程序不会向原数据集内写入回放文件，也不会覆盖已有文件。

选择第 0 轴 x。快进到第 7 帧，预期两幅画面都标出 Episode 1、Frame 07。上方视频写着 2.7 秒，侧方视频写着 3.2 秒。进度条读数是 0.7 秒。三个时间不同，却刚好表示同一个采样点。

| 量 | 确认方法 | 第 7 帧的预期值 |
|---|---|---:|
| 位置 | q(t) = t² | 0.49 |
| 右端标记的平均速度 | (0.49 − 0.36) / 0.1 | 1.30 |
| 居中加速度 | (1.50 − 1.30) / 0.1 | 2.00 |

按空格播放或暂停，左右键逐帧。更换关节只更新曲线。先在 1× 下记录一个位置，再切换为 0.25× 或 2× 回到这一帧，速度与加速度读数应当相同。

## 2. 用真实 SO-101 数据复现

沿用 v0.2 的 fetch 脚本，加上 `--video` 下载两个真实视频分片，合计约 85.7 MB。已有的 v0.2 示例目录只有数值表时，请另选新目录。

```bash
sh examples/fetch_so101.sh so101-full --video
python -m robodatakit replay so101-full --episode 1 --width 512 --output so101.html
```

采用固定的 [SO-101 数据版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。输出保留两路画面及相应数值，单文件可以离线使用。来源数据采用 Apache-2.0 许可。随讲解提供的真实回放内附来源、处理说明和许可文本。

### 只选择一台相机

```bash
python -m robodatakit replay so101-full --episode 1 --camera observation.images.side --max-skew-ms 12 --output side.html
```

`--camera` 可重复传入。省略时使用所有视频特征。原始 MP4 文件整个缺失会明确报错。单个时间点找不到合格画面时，只在相应视角显示未匹配，其他视角和关节数据继续回放。

### 直接在 Python 中读对齐后的数据

```python
from robodatakit.replay import build_replay

data = build_replay("so101-full", episode=1, width=512)
i = data["frames"].index(124)
j = data["axes"].index("gripper.pos")
print(data["times"][i])
print([data[k][i][j] for k in ("q", "v", "a")])
for cam in data["cameras"]:
    print(cam["key"], cam["pts"][i], cam["skew_ms"][i])
```

这里特意使用 `frames.index(124)` 查数组下标。若帧号不连续，数组位置 i 与真实 frame_index 可能不同。完整样例的第 124 帧有速度和加速度，其他数据可能有 None，访问分量前需判断。

## 3. 分清四种坐标

| 名称 | 含义 | SO-101 轨迹 1 的实例 |
|---|---|---|
| `index` | 数据集全局帧号 | 427 |
| `frame_index` | 当前轨迹内部的帧号 | 124 |
| `timestamp` | 当前轨迹的相对采样秒数 | 约 4.133333 秒 |
| 视频流内时间 | 该相机分片中，画面相对视频流起点的显示秒数 | 约 14.233333 秒 |

[LeRobot v3.0 的数据布局](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) 允许多个 episode 共用一个 Parquet 或 MP4 文件。一个数据文件的编号也不能决定两个视频分片的编号。`replay.py` 第 19–38 行的 `_manifest` 在清单中按 episode_index 筛选，要求结果恰好一行。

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

### 4.1 为什么不能总用 int(t * fps)

按取整定位会受到浮点误差、视频可变帧率和视频起点的影响。第 124 帧在表中实际读到约 4.133333206 秒，乘 30 得到 123.999996，直接截断得到 123。若还忽略了分片内的偏移，甚至会读到另一条轨迹。

在 `_decode_clip` 中使用 PyAV 提供的显示时间戳 PTS。时间基 time_base 表示一个刻度占多少秒。[PyAV 时间文档](https://pyav.org/docs/develop/api/time.html) 说明了二者的关系。此处按视频流起点为零解释清单的相机偏移。该假设在本例两个视频流的起点均为 0 时可直接验证。

```python
origin = (stream.start_time or 0) * stream.time_base
stamp = float(frame.pts * frame.time_base - origin)
target = camera_start + episode_timestamp
```

真实的 SO-101 视频时基为 1/15360 秒，轨迹 1 第一帧的 PTS 为 155136，因此该帧显示时间为 10.1 秒。时间基与视频采样周期不同。相邻两帧 PTS 差 512 个刻度，才等于 1/30 秒。

### 4.2 为什么先 seek 再解码

压缩视频的一些画面依赖前面的参考帧。[PyAV seek](https://pyav.org/docs/develop/api/container.html) 在传入 stream 后，定位参数使用这条流的时间基。程序向前定位到可解码关键帧，再顺序解码，仅保留片段内的画面。片段边界留 1 微秒浮点余量。缺失或非递增的 PTS 不加入候选列表。

```python
offset = (stream.start_time or 0) + math.floor(start / float(stream.time_base))
container.seek(offset, stream=stream, backward=True, any_frame=False)
```

### 4.3 最近时间匹配与容差

在单个相机片段的升序 PTS 数组里用二分查找，比较目标的左右邻居。距离相同时取较早帧。只有误差在容差内才记录匹配。每路相机的默认容差为标称视频周期的一半外加 1 微秒，优先取相机的 video.fps，缺失时用数值表 fps。30 Hz 时约为 16.668 ms。可通过 `--max-skew-ms` 传入固定毫秒数覆盖。

```python
target = start + t
k = _nearest(stamps, target, limit_ms / 1000)
if k is None:
    image, skew_ms = None, None
else:
    image = images[k]
    skew_ms = (stamps[k] - target) * 1000
```

正的 Δ 表示所选画面时间略晚，负值表示略早。右边界以外的帧无论多近都不会被选中。若相机采样率较低，相邻数值记录有可能复用同一张画面。这是以轨迹为主时钟的最近邻策略。若要逐帧查原始视频中所有高帧率画面，需要另行采用相机主时钟。

## 5. 复用 v0.2 的计算结果

`replay.py` 第 41–77 行读取一条轨迹的数值表。每个时刻都有一个数组位置 slot。使用相同长度的 `q, v, a` 和每台相机的 `images, pts, skew_ms` 数组，缺失时用 None 占位。

`trajectory.py` 在原有 `TrajectoryMonitor._measure` 增加可选回调。通过 `on_measure=collect` 取得每个有效窗口的有符号向量，避免用峰值报告重建完整曲线。没有安装该回调时保留 v0.2 的检查流程。

```python
def collect(rule, sample, value):
    i = sample.loc["slot"]
    if rule == "joint_speed":
        v[i] = value.tolist()
    elif rule == "joint_acceleration":
        a[i] = value.tolist()
```

### 时间归属决定了曲线的位置

设 h[i] 是相邻原始时间戳之差。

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

保留原始数据单位。对这类位置通道可以计算速度与加速度，不能凭列名推断是弧度或角度。差分对观测噪声敏感，默认不滤波。单个峰值不能直接证明机器人故障。

## 6. 浏览器怎样把视频和曲线一起更新

`player.html` 是安装包内的模板。导出时把对齐后的数据序列、缩放的 JPEG 和少量控制逻辑装在同一个文件里。播放器不需要 CDN、本地服务器或实时模型。浏览器按轨迹数组的时间驱动所有视角。

| 入口 | 源码位置 | 关键行为 |
|---|---|---|
| draw / mark | 119–162 行 | 关节切换或尺寸变化时重绘曲线，逐帧只移动竖线、数值与圆点 |
| nearest | 164–168 行 | 根据目标秒数在数值时间轴上二分查找 |
| images / paint | 170–194 行 | 解码所选行的相机图像并画入画布，未命中时清屏 |
| show | 195–208 行 | 所有相机准备完毕后，一起提交相机、曲线游标和时间标签 |
| tick / toggle | 213–225 行 | 浏览器时钟只控制回放进度，导数始终由采集时钟计算 |
| seek / locate | 226 行起 | 逐帧、进度条和点击曲线最终都调用同一个定位函数 |

播放时，目标秒数为起播时的轨迹时间加上播放期间经过的真实秒数乘以倍速。浏览器的 [requestAnimationFrame](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame) 回调频率随显示器和负载变化。用时钟求目标时刻，可在慢设备上跳过来不及呈现的帧，恢复后所有视角仍按同一个游标更新。需要逐帧核验时请暂停并使用左右方向键。

```javascript
const t = startT + Math.max(0, ms - anchor) * 0.001 * rate
show(nearest(t))
```

暂停和拖动都可能打断异步解码。若先请求第 124 帧，随即请求第 80 帧，即使第 124 帧较晚解码完成，也必须丢弃这个过时结果。实际代码使用递增的 ticket 进行版本检查。

```javascript
const token = ++ticket
const ready = await images(i)
if (token !== ticket) return
index = i
views.forEach((view, k) => paint(view, k, i, ready[k]))
plots.forEach(mark)
```

曲线共用真实秒数范围。设左边距 L、右端坐标 R，横坐标为 `L + (t − first) / (last − first) × (R − L)`。用户点击时做逆变换得到秒数，再找到最近的一行。三张图分别缩放纵轴，横轴始终相同。

## 7. 读懂测试与局限

`tests/test_replay.py` 在离线环境生成两段共用同一视频文件的测试数据，第二台相机有 0.5 秒的前导画面。测试读取实际 JPEG 像素颜色及移动标记位置，比只检查返回的时间标签更能发现错帧。

建议重点读四个用例。

1. `test_camera_offsets_pts_and_actual_images` 检查双相机独立偏移，以及解码像素是否真的对应目标帧。
2. `test_exclusive_stop_never_borrows_next_episode` 在相邻轨迹交界处制造一个更近的下一段首帧，确认它不会被借用。
3. `test_nonuniform_sampling_right_velocity_centered_acceleration` 以 q=t² 和不等采样间隔验证加速度为 2。
4. `test_missing_frame_does_not_get_renumbered_or_bridged` 确认丢帧后不重编号，导数不跨越缺口。

**最重要的边界**是区分文件时间匹配与物理传感器同步。系统可以确认 MP4 显示时间与清单声明的目标相符。如果源文件写入时已经整体延迟了 100 ms，且没有留下原始硬件时间或可比对的同步事件，残差依旧可能接近 0。验证真实采集延迟需要独立参考，例如可见的同步事件和同一时间基准记录的传感器事件。

**性能取舍**。离线文件便于直接打开和分享，需在导出时解码所选轨迹并把 JPEG 嵌入文件。体积随帧数、画面宽度和相机数量增长。浏览器限制近期解码缓存，仍需加载完整数据。合成长轨迹或高分辨率数据可先减小 --width，或只选一个相机。更长数据可改为按时间窗口加载片段，沿用这里的主时钟、二分匹配和异步提交逻辑。
