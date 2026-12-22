# RoboDataKit v0.4 · 异常定位与人工审核

[上一节的回放](REPLAY.md)里，SO-101 机械臂的夹爪正在闭合。播放到第 126 帧，夹爪速度低于设定的下限，加速度却高于上限。两条告警落在同一幅画面上。假如审核人已经确认闭合速度正常，还想回看接触瞬间的减速过程，应该怎样保存这两个判断？

RoboDataKit 把每次规则命中称为一个**事件**。速度和加速度各产生一个事件，即使它们出现在同一帧。播放游标决定当前显示的画面，选中的事件决定这次审核的对象，审核记录保存对该事件的判断。这样，审核人可以前后拖动视频，随时补充原来那条事件的备注。

## 1. 在同一帧上分别审核两条告警

先用两路带帧号的合成视频做一次实验。位置和指令都有已知的变化，适合核对事件的数量和落点。以下命令在仓库根目录运行，适用于 macOS 和 Linux。输出请使用新路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_review_demo.py review-data
python -m robodatakit review review-data --episode 1 --trajectory examples/review_demo.json --output review.html
```

打开 `review.html`，在右侧列表选中第 6 帧的速度告警。下文用 F6 表示这条轨迹中编号为 6 的帧，编号从 0 开始。

| 轨迹 1 的位置 | 规则 | 测量值与配置 | 验收目的 |
|---|---|---|---|
| F2、F9、F12 | 动作突跳 | Y 轴分别为 +0.8、−0.8、+0.8，绝对上限 0.5 | 同一规则不同帧分开审核 |
| F5、F6 | 加速度超限 | X 轴约 +60、−60，绝对上限 25 | 加速度归中间帧 |
| F6 | 速度超限 | X 轴约 7，绝对上限 4 | 同帧不同规则各自保留 |
| F14–19 | 静止片段 | 共 0.5 秒，位置范围为 0 | 文件最后一个片段也要结算 |

表中共 7 个自动检测事件。把 F6 的速度标为“误报”，再选择 F6 的加速度。画面仍是同一帧，加速度事件却保留“待审核”状态。点击“回放前后”可以查看事件前后各 0.5 秒的画面，点击“定位”就能回到事件所在帧。

如果画面里还有一段值得复查的动作，可以手动补标。选定关节，拖到 F3，点击“标记区间”，再拖到 F8，点击“结束区间”。添加备注后把审核记录导出为结构化文本文件（JSON 格式）。用另一个浏览器打开同一回放，导入该文件，应能恢复 7 个自动事件和 1 个手动区间。

### 打开第 126 帧的实拍画面

已有 [SO-101 双相机数据](reference/SO101-NOTICE.md)时直接运行第二行。打开 `robot-review.html` 后选择夹爪位置 `gripper.pos`，定位到 F126。

```bash
sh examples/fetch_so101.sh so101-full --video
python -m robodatakit review so101-full --episode 1 --trajectory examples/so101_review.json --width 512 --output robot-review.html
```

[固定版本的 SO-101 抓取记录](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)包含约 85.7 MB 的双路视频。按[演示配置](examples/so101_review.json)扫描轨迹 1 的 266 行数值，得到 14 个候选事件，其中两段是持续静止。阈值按记录中的原始单位设置，用来筛查需要回看的时刻。第 7 节将结合画面解释开头的两条读数。

## 2. 从一次扫描得到可审核的事件

[轨迹检测](TRAJECTORY.md)已经能识别速度、加速度、指令突跳和持续静止。审核还要保留每次命中的原始证据，把它定位到画面，并允许审核人带着结论重新打开同一份记录。

| 环节 | 实现 | 输出 |
|---|---|---|
| 指定检测条件 | `cli.py` 的 `review` 子命令 | 阈值配置和相机匹配参数 |
| 生成曲线与告警 | [`replay.py`](robodatakit/replay.py) 的 `_traces` | 完整轨迹读数和全部命中记录 |
| 对齐画面 | `_camera`、`_attach_review` | 各路画面、匹配时刻和原始视频分片的内容标识 |
| 组织事件 | [`review.py`](robodatakit/review.py) 的 `prepare_review` | 校验后的帧范围、测量值和事件标识 |
| 联动回放 | [`player.html`](robodatakit/player.html)、[`review.js`](robodatakit/review.js) | 共用游标、图上标记、队列、跳转和补标 |
| 保存判断 | [`review_store.js`](robodatakit/review_store.js) 的 `ReviewBook` | 可导出和恢复的审核快照 |

`review.html` 与 `review.css` 定义侧栏及控件。命令行用 `review` 启用审核，Python 调用 `build_replay` 时传入 `review_config` 即可。若基础数据存在结构错误，先用 `check` 定位问题，再回放相应轨迹。

## 3. 如何给每个事件分配稳定的标识

### 3.1 一个检测器，两个数据出口

`check` 的汇总报告只为每条规则保留前 10 个定位示例。审核必须覆盖第 11 次及以后的命中。因此 `_traces` 在扫描时直接接收 `TrajectoryMonitor` 发出的两类数据。下面的两个回调分别收集命中记录和画曲线所需的完整测量值。

```python
flags = []

def flag(rule, detail, **event):
    flags.append(dict(rule=rule, detail=detail, **event))

def collect(rule, sample, value):
    slot = sample.loc["slot"]
    if rule == "joint_speed":
        v[slot] = value.tolist()
    elif rule == "joint_acceleration":
        a[slot] = value.tolist()
    elif reviewing and rule == "action_jump":
        du[slot] = value.tolist()
```

`collect` 把带正负号的速度 `v`、加速度 `a` 和相邻指令差 `du` 写到对应的数组位置。速度标在区间右端，加速度标在中间帧，指令差按步计算。`flag` 只保存命中规则的事件。读到文件末尾还要调用 `motion.reset()`，让 `IdleWindow.close()` 结算一直延续到末帧的静止区间。

### 3.2 帧号、数组位置和时间戳

设原始帧号为 `[0, 1, 2, 4, 5]`。第 4 帧落在数组下标 3。若直接访问 `images[4]`，将看到第 5 帧。`review.py` 先把帧号映射到数组位置。下面的 `flag` 表示从 `flags` 取出的一条记录。

```python
slots = {frame: i for i, frame in enumerate(data["frames"])}
left = slots[flag["frame"]]
right = slots[flag.get("end_frame", flag["frame"])]
start_s = data["times"][left]
end_s = data["times"][right]
```

单帧事件的左右端点相同。持续事件用闭区间，`F14–19` 包含第 14 和第 19 帧。原始帧号用于展示和导出，slot 是访问图像和曲线数组的下标，时间戳用于计算屏幕坐标。`review.py` 还会验证清单一致性，拒绝倒序端点或跨缺帧的自动静止区间。

### 3.3 同一帧上的两个事件如何区分

添加手动标记或筛掉已审核项都会改变列表序号。单用帧号又无法区分 F6 的速度和加速度。程序给一次检测分配批次标识 `run_id`，再与轨迹号、起止帧和规则名组合，得到自动事件的唯一标识 `event_id`。

```python
event_id = f"{run_id}:{episode}:{frame}:{end_frame}:{rule}"
```

`run_id` 取决于规则版本、阈值、数值、时间戳、通道名、相机来源和时间对齐结果。移动文件、调整预览图宽度或改变相机排列时，批次标识保持不变。更换相机子集、修改阈值、替换视频分片或变更数值时，标识随之改变。导入时比对批次，能防止把旧结论套到另一份数据上。

若同一帧的多个轴同时触发同一规则，`prepare_review` 按轴号顺序保存 `axes`、`axis_names`、`values` 和 `limits`，审核人对这个事件作一次判断。连续多帧的命中仍逐帧保留。同一帧上的速度和加速度则由规则名区分。

## 4. 如何把事件投影到视频、图表和时间轴

画面、曲线和标签共用同一个数组下标。播放器等各路相机解码完成后，再一起更新画面、游标和标签。快速跳转时，播放器用递增的请求编号 `ticket` 丢弃过时结果。

### 4.1 视频上的文字标签

```javascript
const active = events.filter(e => e.slot <= i && i <= e.end_slot)
```

当前下标 `i` 落在某个事件的起止范围内时，视频上就显示它的规则和审核状态。F6 可以同时显示两种标签。标签描述动作发生的时间和通道，若要在图像上圈出夹爪的位置，还需要图像坐标。

### 4.2 曲线上的菱形与区间

横轴统一使用轨迹原始时间，纵轴由当前曲线的量纲和范围决定。

```javascript
const x = left + (t - first) / (last - first) * (right - left)
const y = bottom - (value - low) / (high - low) * height
```

位置曲线 `q` 用色带标出静止区间。速度、加速度和指令突跳分别在 `v`、`a`、`du` 上用菱形标出命中值。测量值保留方向，阈值按绝对值比较，图中用虚线标出可见的正负上限。选择事件时，四张图同时突出对应时刻，菱形只出现在命中规则对应的通道上。

状态和指令可能有不同的维度或通道名。指令变化曲线有独立的选轴框。只有两组通道能按名称唯一匹配时，页面才联动切换，避免仅凭相同的数组下标把两个不同的关节配到一起。

### 4.3 单独的事件轨道

时间轴为每条规则提供独立的横行。菱形代表单帧，色带代表区间。审核只改变判定状态，保留原始规则。紧挨的候选可能在屏幕上重叠，指针按最近时间选择，右侧列表保留每个候选作为精确入口。

## 5. 回看相邻画面时，备注写到哪里

`review.js` 的 `selectEvent(e)` 先暂停播放，选择命中轴，更新右侧详情，再调用 `seek(e.slot)`。同一套逻辑被列表、曲线菱形和时间轴调用。回放前后 0.5 秒时使用原始采集秒数，而非固定帧数。

```javascript
const s = nearest(selected.start_s - 0.5)
seek(s)
clipEnd = nearest(selected.end_s + 0.5)
if (clipEnd !== s) toggle()
```

`nearest` 将起止点限制在可播放范围内。以 F6 的加速度为例，回放经过 F9 时，视频上的标签会变成 F9 的指令突跳。右侧详情仍显示 F6 的加速度，此时输入的备注也归入 F6 的加速度事件。点击“定位”即可回到右侧标题对应的画面。

## 6. 保存审核结论并在另一台机器上恢复

| 内部值 | 状态 | 计入已判定 |
|---|---|---|
| pending | 待审核 | 否 |
| confirmed | 确认异常 | 是 |
| dismissed | 误报 | 是 |
| uncertain | 存疑 | 否 |

“下一待审”只寻找 pending。要查看证据不足的项目，切换到“存疑”筛选。结论可更改或重置，重置保留备注。单帧和区间补标使用当前状态通道。区间以第一次点击时选定的通道为准，反向标记时自动整理端点。同一状态轴的同一手工区间只保存一条记录。删除手工标记需要确认，自动候选不能删除。

`ReviewBook` 分别保存原始检测项、手工标记和每个事件标识对应的最新结论。每次修改状态或输入备注都会更新本地缓存。浏览器对[本地文件存储](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage)的支持有差异。若缓存受限，页面会提示当前记录仅在本页有效。**换浏览器或交给另一位审核人前，请先导出 JSON 快照。**

导出的 JSON 文件用 `schema` 标明格式版本，`run_id`、`episode` 和 `config` 记录批次、轨迹号和配置，`exported_at` 记录导出时间。`events` 数组中每个事件都有 `review` 字段，包含判定 `status`、备注 `note` 与修改时间 `updated_at`。未编辑时，修改时间为 `null`。文件保留测量值、阈值和备注，画面仍在回放文件中。

导入时，程序先建立临时 `ReviewBook`，核对版本、批次、轨迹、自动事件标识、原始帧号、规则、轴、重复项和结论字段。自动事件的测量证据取自当前回放。整份文件通过检查后，导入的快照会替换当前结果。有本地修改时，页面会要求确认。单人审核时建议只打开一个编辑窗口，以免多个窗口分别保存不同版本。

### Python 读取导出结果

```python
from collections import Counter
import json
from pathlib import Path

doc = json.loads(Path("review.json").read_text(encoding="utf-8"))
print(Counter(e["review"]["status"] for e in doc["events"]))
for e in doc["events"]:
    if e["review"]["status"] == "confirmed":
        print(e["episode"], e["frame"], e["end_frame"],
              e["rule"], e["axis_names"], e["review"]["note"])
```

将 `review.json` 换成实际导出的文件名。统计检测效果时，手动补标与自动候选应分开计算。“存疑”和“待审核”仍是未决状态。要估计漏报率，还需要独立标注没有触发告警的时间段。

## 7. SO-101 第 126 帧的真实案例

在浏览器里选择加速度超限 F126，确认当前通道为 gripper.pos。局部时刻约 4.2 秒，两个相机的片段起点均为 10.1 秒，匹配视频时间为 14.3 秒。此时有两个不同的筛查事件。

| 指标 | 读数 | 演示绝对上限 | 判定 |
|---|---:|---:|---|
| 速度 | −159.061 | 145 | 触发候选 |
| 加速度 | +3382.557 | 2100 | 触发候选 |
| 指令变化 | −1.159 | 7.2 | 未触发 |

这两个符号恰好描述了夹爪怎样减速。到达 F126 前，速度约为 −159.061，接下来的区间只有 −46.309。运动方向仍为负，速度之差却为正。将这段速度变化量除以两区间中点的时间差（约 1/30 秒），就得到约 +3382.557 的加速度。

审核时可以从 F122 较早的指令变化开始回放，观察夹爪何时接触物体，再判断减速是否符合抓取的预期。把两次测量分别保留下来，审核人就能对速度和加速度给出不同结论。

## 8. 验证审核记录能否完整恢复

```bash
python -m unittest discover -s tests -v
```

可选的浏览器测试使用 Playwright。已有 Chrome 时可把可执行文件完整路径作为模块最后一个参数传入。否则先安装 Playwright 的 Chromium。

```bash
python -m pip install playwright
python -m playwright install chromium
python -m tests.browser_review
```

[事件测试](tests/test_review_model.py)检查标识与帧号映射，[集成测试](tests/test_review_integration.py)验证 7 个合成候选、同帧多规则、缺帧和超过 10 个候选的情况。[浏览器测试](tests/browser_review.py)还会检查刷新、导入、错误文件保护、人工区间和缓存受限时的行为。

审核完成后，原始数值表和视频保持不变。假设审核人确认了 F125 的速度和 F126 的两条告警，是否应该剪掉三帧？下一篇[从审核记录重建数据集](CLEAN.md)用这个例子解释，为什么事件数与裁去的帧数会不同。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
