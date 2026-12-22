# RoboDataKit v0.4 · 异常定位与人工审核

一条轨迹中，夹爪突然减速，速度和加速度都越过了筛查阈值。这个时刻有几条事件？应该显示哪幅画面？如果审核人认为速度正常、加速度需要复核，两条结论如何同时保留？

本版的基本单位是**有身份的事件**。播放位置表示此刻在看哪里，选中事件表示正在判断什么，审核记录表示人的决定。这三项状态分开维护。

## 1. 三分钟复现

解压后进入 RoboDataKit 目录。以下命令适用于 macOS / Linux，示例目录和输出文件名需为新路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_review_demo.py review-data
python -m robodatakit review review-data --episode 1 --trajectory examples/review_demo.json --output review.html
```

打开 review.html。示例是双摄像头帧号校验卡，位置和动作由代码合成。它可以验证时间定位和审核逻辑，不能用来判断真实机械臂故障。

| 轨迹 1 的位置 | 规则 | 测量值与配置 | 验收目的 |
|---|---|---|---|
| F2、F9、F12 | 动作突跳 | Y 轴分别为 +0.8、−0.8、+0.8，绝对上限 0.5 | 同一规则不同帧分开审核 |
| F5、F6 | 加速度超限 | X 轴约 +60、−60，绝对上限 25 | 加速度归中间帧 |
| F6 | 速度超限 | X 轴约 7，绝对上限 4 | 同帧不同规则各自保留 |
| F14–19 | 静止片段 | 共 0.5 秒，位置范围为 0 | 文件最后一个片段也要结算 |

共 7 条自动候选。试着只对 F6 的速度做判断，然后切到 F6 的加速度，后者仍然待审。点击“回放前后”观察前后各 0.5 秒。拖到另一帧后点击“定位”，游标回到选中的候选。

再试一次手动区间。选择关节，拖至 F3，点击“标记区间”。拖到 F8，点击“结束区间”。加入备注并导出。用另一个浏览器打开相同回放文件，导入刚保存的 JSON。本次预期有 7 条自动候选和 1 条手动标记。

### 真实机器人样例

```bash
sh examples/fetch_so101.sh so101-full --video
python -m robodatakit review so101-full --episode 1 --trajectory examples/so101_review.json --width 512 --output robot-review.html
```

视频取自 [LeRobot SO-101 Pick & Place 固定版本](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)，双视频分片共约 85.7 MB。数据沿用原始位置和动作单位。`examples/so101_review.json` 是为说明算法选取的演示配置，不能当作设备安全限位。第 1 号轨迹共 266 行、14 条候选，包括两个静止区间。实际状态还要结合任务目标、采集上下文和其他证据判断。

## 2. 项目分工

| 文件 | 对应位置 | 作用 |
|---|---|---|
| `cli.py` | review 子命令 | 读取显式阈值配置，沿用 replay 的视频参数 |
| `replay.py` | 第 42–97 行 | 以一次扫描同时构建数值曲线和完整告警流 |
| `review.py` | 第 14–79 行 | 计算检测批次标识，校验帧号、时刻、关节、阈值 |
| `review.py` | 第 80 行起 | 将同一时间、同一规则的多轴命中分为一件事，按时间排序 |
| `replay.py` | 第 178 行起 | 对每台相机匹配画面并读取原始分片的内容标识，生成单文件审核页 |
| `player.html` | draw、show、seek、tick | 沿用 v0.3 的时间轴、曲线、视频异步解码及倍速播放 |
| `review.js` | 第 64–161 行 | 独立动作轴和状态轴、曲线上的标记和当前帧视频标签 |
| `review.js` | 第 166 行起 | 队列、状态筛选、定位、片段复播、补标和结论 |
| `review_store.js` | ReviewBook | 管理自动事件、人工事件、结论、快照与导入校验 |
| `review.html / review.css` | 布局与组件 | 审核侧栏、时间轴、状态、备注与文件操作 |

`check` 和 `replay` 仍可独立使用。只有 `review` 或传入 `review_config` 的 Python 调用会启用审核界面。当前审核对象限于四条轨迹规则和手工补标，不把结构损坏、格式不支持等输入错误强行变成可播放的异常。

## 3. 怎样把检测结果变成可定位事件

### 3.1 一个检测器，两个数据出口

v0.1 的报告限制每条规则最多保留前 10 条定位示例。若从旧报告读取 examples，后面的命中会丢失。v0.4 直接从已有 TrajectoryMonitor 获取全部事件。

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

`collect` 接收每个有效计算窗口的有符号值，`flag` 只接收命中规则的事件。速度取相邻状态差除以真实时间差。加速度比较相邻两段平均速度，写入中间采样点。动作突跳取相邻控制指令差，未除以时间。静止区间需要在文件结束时调用 `motion.reset()` 触发 `IdleWindow.close()`，否则最后一段可能没有输出。

### 3.2 帧号、数组位置和时间戳

设原始帧号为 `[0, 1, 2, 4, 5]`。第 4 帧落在数组下标 3。若直接访问 `images[4]`，将看到第 5 帧。首先建立映射。

```python
slots = {frame: i for i, frame in enumerate(data["frames"])}
left = slots[flag["frame"]]
right = slots[flag.get("end_frame", flag["frame"])]
start_s = data["times"][left]
end_s = data["times"][right]
```

单帧事件的左右端点相同。持续事件用闭区间，`F14–19` 包含第 14 和第 19 帧。原始帧号用于展示和导出，slot 是访问图像和曲线数组的下标，时间戳用于计算屏幕坐标。`review.py` 还会验证清单一致性，拒绝倒序端点或跨缺帧的自动静止区间。

### 3.3 为什么不能只用时间排序后的位置作为 ID

后续加入手工标注或过滤已审核项目，列表序号会变化。单独用帧号也无法区分同帧多个规则。当前实现把规则、起止帧和轨迹号组合到检测批次 ID 中。

```python
event_id = f"{run_id}:{episode}:{frame}:{end_frame}:{rule}"
```

`run_id` 由规则版本、阈值、数值轨迹、时间戳、通道名、相机来源和时间对齐结果等计算得到。移动文件、调整 JPEG 显示宽度或改变相机排列不会改变同一份数据的结果。换阈值、换相机子集、视频分片变化或数值变化将形成另一个批次。它用于减少错配，不提供签名或用户身份验证。

同一规则同一帧多轴超限时，axes、axis_names、values、limits 按同一顺序保存，整件事共用一次人工判断。连续多帧的超限逐帧保留。速度和加速度即使落在同一帧，也有不同的 ID。

## 4. 如何把事件投影到视频、图表和时间轴

在 v0.3 中，数值时刻已经映射到每台相机的画面。审核阶段继续使用相同下标，无需为每个事件重复解码 MP4。播放器只在当前请求的所有视角就绪之后，提交本帧画面、曲线游标和视频标签。若用户快速跳转，过时的异步请求由 ticket 丢弃。

### 4.1 视频上的文字标签

```javascript
const active = events.filter(e => e.slot <= i && i <= e.end_slot)
```

这行代码只根据当前显示的帧判定。一个时刻可以命中多条规则。视频上显示命中的类型和审核状态。当前版本只知道时间和通道，没有图像里的关节像素坐标或目标检测框，不能仅凭数值事件给视频物体画空间包围框。

### 4.2 曲线上的菱形与区间

横轴统一使用轨迹原始时间，纵轴由当前曲线的量纲和范围决定。

```javascript
const x = left + (t - first) / (last - first) * (right - left)
const y = bottom - (value - low) / (high - low) * height
```

速度命中画在 v，居中加速度命中画在 a，动作突跳画在 du，静止片段画在 q 的时间范围。图中点保留正负方向，阈值以绝对值比较。超限规则在可见的正负上限处画彩色虚线。选中某条事件后，四张图各自突出同一时间位置，测量菱形只出现在符合该规则和当前轴的图上。

状态和动作通道未必同维或同名。指令变化有独立轴选择框。只有名称可唯一匹配时才联动另一组通道。不要把动作数组的第 5 个元素无条件当成状态数组的第 5 个元素。

### 4.3 单独的事件轨道

时间轴为每条规则提供独立的横行。菱形代表单帧，色带代表区间。置信判定由人工给出，原始规则类别保持不变。紧挨的候选可能在屏幕上重叠，指针按最近时间选择，右侧列表保留每个候选作为精确入口。

## 5. 跳转、回看与审核不会互相覆盖

`review.js` 的 `selectEvent(e)` 先暂停播放，选择命中轴，更新右侧详情，再调用 `seek(e.slot)`。同一套逻辑被列表、曲线菱形和时间轴调用。回放前后 0.5 秒时使用原始采集秒数，而非固定帧数。

```javascript
const s = nearest(selected.start_s - 0.5)
seek(s)
clipEnd = nearest(selected.end_s + 0.5)
if (clipEnd !== s) toggle()
```

最早和最晚时刻由 nearest 自动限制到可用范围。播放经过另一个异常时，视频浮标跟随游标，右侧审核对象保持不变。否则问题 A 的备注可能被错误写到刚刚经过的问题 B 上。标记前可按“定位”返回右侧标题所示事件。

## 6. 人工结论、补标与持久化

| 内部值 | 状态 | 计入已判定 |
|---|---|---|
| pending | 待审核 | 否 |
| confirmed | 确认异常 | 是 |
| dismissed | 误报 | 是 |
| uncertain | 存疑 | 否 |

“下一待审”只寻找 pending。要查看证据不足的项目，切换到“存疑”筛选。结论可更改或重置，重置保留备注。单帧和区间补标使用当前状态通道。区间以第一次点击时选定的通道为准，反向标记时自动整理端点。同一状态轴的同一手工区间只保存一条记录。删除手工标记需要确认，自动候选不能删除。

`ReviewBook` 分别保存原始检测项、手工标记和每个 ID 对应的最新结论。每次修改状态或输入备注都会更新本地缓存。浏览器对 file 页面存储的支持有差异，参见 [MDN localStorage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage)。**真正可迁移的记录是导出的 JSON**。浏览器限制缓存时，页面会明确提示仅保存在当前页面，导出仍可使用。

导出的 JSON 包含 schema、run_id、episode、config、exported_at、events。每个事件附有 review 字段，里面保存 status、note 和 updated_at。未编辑过的记录时间为 null。文件不含 JPEG，但仍包含部分测量值、阈值和人工备注。

导入时先创建临时 ReviewBook。校验版本、批次、轨迹、所有自动事件 ID、原始帧号、规则、轴、重复项和结论字段。自动证据以当前网页里的检测结果为准。整份文件检查通过后才替换页面状态，有本地修改时会要求确认。导入是快照替换，不是多份审核结果之间的合并。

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

将路径替换为实际导出的文件名。若用于统计筛查质量，人工补标应与自动候选分开，存疑和待审不能当作已确认的阴性。只审核自动候选无法得到漏报率，还需独立标注其他时间段。

## 7. SO-101 第 126 帧的真实案例

在浏览器里选择加速度超限 F126，确认当前通道为 gripper.pos。局部时刻约 4.2 秒，两个相机的片段起点均为 10.1 秒，匹配视频时间为 14.3 秒。此时有两个不同的筛查事件。

| 指标 | 读数 | 演示绝对上限 | 判定 |
|---|---:|---:|---|
| 速度 | −159.061 | 145 | 触发候选 |
| 加速度 | +3382.557 | 2100 | 触发候选 |
| 指令变化 | −1.159 | 7.2 | 未触发 |

速度为负同时加速度为正并不矛盾。第 126 帧标记的区间速度约为 −159.061，下一段约为 −46.309，表示负向运动正在减速。两段速度之差除以约 1/30 秒，得到约 +3382.557。可以对照第 122 帧更早的控制指令变化和夹爪接触物体的前后画面。大幅变化本身不能证明执行器损坏、数据有误或任务失败。

## 8. 测试与边界

```bash
python -m unittest discover -s tests -v
```

可选的浏览器测试使用 Playwright。已有 Chrome 时可把可执行文件完整路径作为模块最后一个参数传入。否则先安装 Playwright 的 Chromium。

```bash
python -m pip install playwright
python -m playwright install chromium
python -m tests.browser_review
```

重点检查 `tests/test_review_model.py` 的 ID 和帧号映射，`tests/test_review_integration.py` 的 7 个合成候选、同帧多规则、缺帧和超过 10 个候选的情况，以及 `tests/browser_review.py` 的刷新、导入、错误文件保护、人工区间和缓存不可用的行为。

本版面向单人、单轨迹的离线复核。没有服务器账号、多人冲突处理或不可变审计历史。同一份页面建议一次只开一个编辑窗口。它保留最新快照，不自动修改 Parquet 或视频，也不根据人工结论删除训练片段。
