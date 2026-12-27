# RoboDataKit v1.3 · 夹爪还在高处，方块去哪了？

[上一章](INTEROP.md)把两台相机的画面配给了同一条指令。现在让夹爪执行两次相同的动作。它向右下方靠近橙色方块，合拢两指，抬高 100 毫米，然后停住。两次记录里的位置、指间距离和控制指令逐项相等。只看这些曲线，你会给两次抓取打同样的分。

打开侧视视频，停在第二次抓取的第 34 帧。方块已经回到了桌面。画面下方，模型给这帧写的注释却是 `gripper holds cube`。哪一项证据能帮我们找到它看错的地方？

![第 34 帧审核页。左侧的目标框落在桌面，夹爪仍在上方。右侧可以修改阶段起点。](docs/annotation-review.png)

本章用**视觉语言模型**（Vision Language Model，简称 VLM）给画面写描述，再让它指出描述中的物体在哪里。把物体位置、夹爪运动和原始图像放在同一条时间线上，我们就能分别回答三个问题。机器人想做什么？它做到了哪一步？物体最后怎么样了？

## 1. 先复现一次分歧

我们把任务定为“拿起橙色方块，并保持到录像结束”。[示例脚本](examples/make_annotation_demo.py)按给定运动轨迹渲染侧视和斜俯视两路视频。每条轨迹有 40 帧，每秒 10 帧。下文用 F34 表示从零计数的第 34 帧，对应轨迹内的 3.4 秒。两次抓取的编号分别是 0 和 1。

在仓库根目录使用 Python 3.12。下面的命令安装 LeRobot 表格和视频读写依赖，生成数据，再回放随包保存的模型回答。已有本项目环境时可以跳过创建环境的两行。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[convert]"
python -m pip check
python examples/make_annotation_demo.py lab13
robodatakit check lab13/robot
robodatakit annotate lab13/robot --episode 0 --fixture --output lab13/ep0
robodatakit annotate lab13/robot --episode 1 --fixture --output lab13/ep1
```

用浏览器打开 `lab13/ep1/review.html`，点击下方的 **F29**，再点 **F34**。左图中青色框的位置变了，夹爪高度没有变。右侧切换到“动作阶段”，就能复现上图。打开 `lab13/ep0/review.html` 做同样的比较，会看见方块一直留在指间。

`--fixture` 只用于这份双相机示例。它读取[本地模型的实测回答与目标框](robodatakit/annotation_fixture.json)，重新执行选帧、阶段划分、结果判定和页面生成。第 3 节会用同一份视频重新调用模型。两种入口都产生待审核的 `draft.json`。旁边的 `review.html` 内嵌这条轨迹的全部预览画面，可离线逐帧核对。

先检查两次运动是否真的一致。后面的 Python 片段都可以在仓库根目录单独运行。

```python
from robodatakit.replay import build_replay

a, b = [build_replay("lab13/robot", i, review_config={}) for i in (0, 1)]
for field in ("times", "q", "u"):
    assert a[field] == b[field]
print(b["axes"])   # ['x_mm', 'z_mm', 'gap_mm']
print(b["q"][34])  # [0.0, 100.0, 52.0]
```

`q` 是实测状态，`u` 是指令。三个状态量依次为水平位置、高度和指间开度，单位为毫米。第二次抓取时，脚本让方块从 F29 开始下滑，在 F34 落回桌面。脚本把起点、终点和阶段参考值放在视频目录外的 `lab13/reference.json`。标注程序只打开 `lab13/robot`，到第 6 节评测时才读参考值。

## 2. 从 40 帧里选出值得看的 8 帧

每个时刻有两张图。若把相机各自变化最大的八张图拼起来，两张同列的图可能相隔几百毫秒。这里先沿用[同步回放](REPLAY.md)的做法，按视频显示时间戳（PTS）取出每条指令对应的各路画面，再以整组画面为单位选帧。

例如第二条轨迹的 F34 在轨迹内是 3.4 秒，在共用视频文件里是 7.4 秒。程序保留这两个时刻。遇到断行、缺图、无效或重复使用的显示时间戳时，它会停止，让读者先回到[格式转换](INTEROP.md)检查对齐。这里的播放时钟足以找到画面，研究设备延迟还要查看采集时钟。

### 2.1 看画面变化，也看机械臂运动

把每张图缩小成 $32 \times 32$ 的红绿蓝三通道缩略图。记相机 $c$ 在帧 $i$ 的缩略图为 $I_{i,c}$。先算它与前一帧的平均绝对像素差，再取各相机中的最大值。这样，一路相机拍到的滑落不会被另一路的静止背景稀释。

$$
d_i=\max_c \operatorname{mean}\left|I_{i,c}-I_{i-1,c}\right|,\qquad
V_i=\frac{d_i}{\max_j d_j}.
$$

轨迹中所有图像都静止时，令 $V_i=0$。相减前把像素转成有符号整数，以便正确表示从亮到暗的变化。

状态和指令的各个通道也有不同量程。把它们合记为 $x$，用每个通道在这段视频中的极差归一化相邻变化，忽略恒定通道。

$$
M_i=\max_k\frac{|x_{i,k}-x_{i-1,k}|}{\max_j x_{j,k}-\min_j x_{j,k}},
\qquad S_i=\frac{V_i+M_i}{2}.
$$

首帧没有前驱，两项取零。$S_i$ 只用来在一条轨迹内部排序。光线骤变也可能有很高的分数，因此分数本身不能说明发生了异常。

### 2.2 给平静的时段留几个位置

[`select_keyframes`](robodatakit/keyframes.py)先保留首尾。给定预算 $K$，最多再给变化峰值 $\lceil(K-2)/2\rceil$ 个位置。按 $S_i$ 从高到低选，只取高于所有相邻变化中位数的帧。每个候选离已选时刻至少要有半个平均采样间隔，即轨迹时长除以 $2(K-1)$。

余下的位置逐个填入。每次找出离最近的已选时刻最远的一帧，相同距离优先较早的帧。这与[v0.8 的最远点采样](CURATION.md)用的是同一个准则，这次距离直接用秒来算。预算足够时保留全部帧。

```python
from robodatakit.keyframes import select_keyframes
from robodatakit.replay import build_replay

data = build_replay("lab13/robot", 1, review_config={})
keys = select_keyframes(data, budget=8)
for k in keys:
    print(k["frame"], k["reason"], round(k["visual"], 3), round(k["motion"], 3))
assert [k["frame"] for k in keys] == [0, 4, 7, 14, 20, 29, 34, 39]
```

| 选取原因 | 帧号 | 在这段录像中能看到什么 |
|---|---|---|
| 起点与终点 | 0、39 | 方块起初和最后的位置 |
| 变化较大 | 4、7、20 | 夹爪靠近和提起的过程 |
| 补足时间覆盖 | 14、29、34 | 闭合中的手指、开始滑落的方块和落地后的空夹爪 |

F29 和 F34 的运动分数都是 0。两帧都靠时间覆盖入选。若只把运动幅度大的片段交给模型，恰好会错过解释失败所需的画面。

## 3. 让模型回答两个可以独立核对的问题

### 3.1 整段录像在做什么？

视觉编码器把图像分成小块，提取一组能描述形状、颜色和相对位置的向量。视觉投影层把这些向量映射到语言模型能接收的表示空间。模型在生成下一个词时，可以同时参考图像、帧号、文字问题和已经生成的内容。输入里若没有说明哪些图来自同一时刻，模型就可能把一次切换视角解释为一次运动。

因此，[`request_body`](robodatakit/vlm.py)按时间先后组织输入。每组从帧号和秒数开始，接着逐路给出相机名和图像。最后附上所选时刻的关节状态与轴名。模型看到每帧的状态，原始任务名、轨迹编号和参考答案都留在本地数据表里。

```python
from robodatakit.keyframes import select_keyframes
from robodatakit.replay import build_replay
from robodatakit.vlm import request_body

data = build_replay("lab13/robot", 1, review_config={})
body = request_body(data, select_keyframes(data), "qwen3-vl-2b")
content = body["messages"][0]["content"]
assert sum(p["type"] == "image_url" for p in content) == 16
print([p.get("text", "JPEG") for p in content[1:6]])
print(body["response_format"]["json_schema"]["schema"]["required"])
# ['task', 'target', 'F0', 'F4', 'F7', 'F14', 'F20', 'F29', 'F34', 'F39']
```

程序用 JSON Schema 约定回答的结构。`task` 是一句任务描述，`target` 是用于下一步定位的短名称。每个帧号下面有四项。`note` 描述可见线索，`object` 描述物体状态，`phase` 描述夹爪动作，`anomaly` 提出可疑行为。[`observations`](robodatakit/annotation_labels.py)逐一核对键名、枚举和帧号。少一帧、多一帧或同一个键写两遍都会导致本次标注停止。

这套检查可以保证 F34 的回答不会被错配到 F39。至于回答是否符合画面，还需要下一步。

### 3.2 描述里的物体在哪里？

两段录像的第一次推理都给出了 `pick up an orange cube`，目标名是 `orange cube`。第二次抓取的 F34 被写成了下面这样。

```json
{
  "note": "gripper holds cube",
  "object": "held",
  "phase": "hold",
  "anomaly": "none"
}
```

现在把目标名和一张侧视图单独交给同一个模型，只问它方块在哪里。这一次[定位请求](robodatakit/vlm.py)没有带上刚才的阶段判断。模型用一个矩形框回答，四个数字依次表示左、上、右、下。左上角为原点，横纵坐标各自缩放到 0 至 1000。物体不可见时可以返回空值。越界、倒置或非有限的坐标会触发校验错误。

```python
import json
from pathlib import Path

for ep in (0, 1):
    draft = json.loads(Path(f"lab13/ep{ep}/draft.json").read_text())
    print(ep, draft["target"])
    for row in draft["observations"]:
        if row["frame"] in (0, 29, 34, 39):
            print(row["frame"], row["object"], row["box"])
```

F34 的侧视图里，第二次抓取的框是 `[450, 575, 625, 875]`。它的下沿已接近画面底部。点击“显示模型框”可以检查矩形是否跟着橙色方块。两次提问共用一个模型，框也可能标错，这就是页面保留两路原画面供人逐帧回看的原因。

### 3.3 用本机模型重新跑一遍

已经有离线回放的读者可以直接进入第 4 节。想重跑推理时，先准备[本次使用的 llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)，把解压目录中的 `llama-server` 加到搜索路径。示例采用 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 的[固定版本权重](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/tree/ea6a11058182570be6436b9a2e4ee7f7b49f908d)。第一个文件包含语言模型，第二个文件为图像编码和投影提供权重。

在第一个终端里下载两个文件并启动服务。模型只监听本机地址，以下命令的端口号要和客户端一致。

```bash
mkdir -p lab13/models
base=https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/ea6a11058182570be6436b9a2e4ee7f7b49f908d
for name in Qwen3-VL-2B-Instruct-Q8_0.gguf mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf; do
  curl -fL --retry 2 "$base/$name" -o "lab13/models/$name"
done
llama-server --host 127.0.0.1 --port 18313 \
  -m lab13/models/Qwen3-VL-2B-Instruct-Q8_0.gguf \
  --mmproj lab13/models/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf \
  --alias qwen3-vl-2b --ctx-size 12288 --parallel 1
```

等服务加载完成，在另一个终端进入同一仓库并激活环境。

```bash
source .venv/bin/activate
for ep in 0 1; do
  robodatakit annotate lab13/robot --episode "$ep" \
    --model qwen3-vl-2b --port 18313 --budget 8 \
    --side-camera observation.images.side --axes z_mm gap_mm \
    --output "lab13/live$ep"
done
```

每条轨迹发出一次整段请求和八次单图定位请求。`--side-camera` 指定固定的侧视相机，`--axes` 依次指出高度轴和开度轴。下一节解释这两项设置如何影响结果。试验结束后，在运行服务的终端按 Ctrl+C 关闭它。

[客户端](robodatakit/vlm.py)只连接 `127.0.0.1` 的 `/v1/chat/completions`，不跟随重定向。替换模型时，服务需要支持多图输入、结构化回答和上述坐标约定。若服务离线、回答被截断或结构有误，程序会报错。`backend` 为 `local` 表示实际推理，`fixture` 表示回放。不同权重或运行环境可能给出不同文字和坐标，后续数值都以随包回放为准。

## 4. 从八次观察还原连续动作

### 4.1 “合拢手指”和“拿住物体”分开标

回看模型对 F34 的回答。`hold` 描述夹爪仍在高处保持姿势，这一项符合画面。`held` 描述方块仍在两指之间，这一项需要纠正。代码把夹爪阶段和物体状态放在不同字段里，正是为了可以单独修改其中一项。

| 描述对象 | 可选值 | 对应问题 |
|---|---|---|
| 夹爪阶段 `phase` | `approach`、`close`、`lift`、`hold`、`release`、`retreat`、`unknown` | 夹爪在靠近、闭合、提起、保持、松开、撤回，还是难以确定？ |
| 目标状态 `object` | `supported`、`held`、`falling`、`obscured` | 目标在支撑面上、被夹起、正在掉落，还是看不清？ |

有明确的高度和开度读数时，可以给模型的阶段判断加一项检查。示例中 `z_mm` 变大代表上升，`gap_mm` 变大代表张开。[`pose_phases`](robodatakit/annotation_labels.py)给每轴设置该轴整段极差的 1% 作为变化阈值，优先判断手指，再判断高度。

1. 开度变化超过阈值时，减小表示闭合，增大表示松开。
2. 开度稳定、高度变化超过阈值时，上升表示提起，下降表示靠近。
3. 两轴都稳定，高度超过本段高低点的中值，开度接近最小时，标为保持。
4. 其余时刻沿用模型判断。省略 `--axes` 时，阶段完全来自模型。

使用这组规则的前提是机械臂先从上方靠近，再垂直提起。换成以关节角表示状态的机械臂，应先借助运动学求出末端高度，或省略这组选项。一个关节的正转不一定让末端升高。

```python
import json
from pathlib import Path
from robodatakit.annotation_labels import pose_phases
from robodatakit.replay import build_replay

d = json.loads(Path("lab13/ep1/draft.json").read_text())
data = build_replay("lab13/robot", 1, review_config={})
hints = pose_phases(data, d["axes"])
for row in d["observations"]:
    i = row["frame"]
    print(i, row["phase"], hints.get(i, row["phase"]))
# F14 的模型判断为 hold，开度仍在减小，因此阶段改为 close。
# F20 的模型判断为 release，开度稳定且高度上升，因此改为 lift。
```

### 4.2 边界落在哪一帧？

F7 还在靠近，F14 已经闭合到一半。我们只知道变化发生在这两个时刻之间。为了给每一帧一个初始标签，[`_timeline`](robodatakit/annotation_labels.py)把帧分配给时间上最近的关键帧，再合并相邻的同名阶段。新阶段从严格晚于两个采样时刻中点的第一帧开始，正好相等时归到前一段。

```python
from bisect import bisect_right
import json
from pathlib import Path

d = json.loads(Path("lab13/ep1/draft.json").read_text())
t = d["times"]
print(bisect_right(t, (t[7] + t[14]) / 2))  # 11
print(d["labels"]["phases"])
```

| 阶段 | 初稿覆盖的帧，含两端 | 脚本参考 | 起点相差 |
|---|---:|---:|---:|
| 靠近 | 0–10 | 0–9 | 0 |
| 闭合 | 11–16 | 10–15 | 晚 1 帧 |
| 提起 | 17–24 | 16–25 | 晚 1 帧 |
| 保持 | 25–39 | 26–39 | 早 1 帧 |

计算使用表里原有的时间戳。F14 和 F20 的中点约为 1.699999988 秒，F17 约为 1.700000048 秒。显示时都舍入成 1.7 秒，比较时 F17 仍落在中点之后。这也是复现边界时要保留原时钟的原因。

## 5. 怎样从方块的位置判断抓取结果？

### 5.1 先选定成功条件

上一节可以确定夹爪在保持姿势。现在要判断它保持的东西还在不在。对这次垂直提起实验，假设侧视相机固定，物体起初在桌面上，目标的远近变化较小。令 $b_i$ 为侧视框下沿的纵坐标。图像坐标向下增加，因此向上移动的量是

$$
h_i=b_0-b_i.
$$

这个量以画面高度的千分之一为单位。它反映画面位移，换算实际毫米数还需要相机标定和深度。以 F0 的 888 为基线，回放两条轨迹就得到下表。

| 轨迹 | F29 下沿 / 上移量 | F34 下沿 / 上移量 | F39 下沿 / 上移量 |
|---|---|---|---|
| 0 | 480 / 408 | 480 / 408 | 480 / 408 |
| 1 | 500 / 388 | 875 / 13 | 875 / 13 |

[`_result`](robodatakit/annotation_labels.py)把上移至少 120 视为明显离开桌面，把距初始高度不超过 60 视为回到桌面附近。中间留出一段不作肯定判断的范围。120 和 60 分别对应图像高度的 12% 和 6%，是这组固定机位实验的参数。部署到新场景时，要用本机位的人工样本检查透视、框抖动和遮挡对阈值的影响。

从最后一帧往前找，直到覆盖至少 0.2 秒的末段。首帧留作基线。示例里 F34 到 F39 覆盖 0.5 秒。如果每隔 0.1 秒就有一个采样，程序会继续向前取，检查窗口内的所有采样点。

- **成功**。窗口内目标持续处于高位，模型在这些帧都看见物体被夹住，且未提出异常。夹爪处于提起或保持阶段，最后已经保持，期间没有测得松开。
- **失败**。一种情况是曾经高位夹持，之后夹爪继续提起或保持，目标却回到桌面附近。另一种情况是从未见到高位，模型在结尾指出空抓，目标仍在桌面附近。
- **无法确定**。缺少固定侧视图、首帧基线不清楚、末段定位不全、遮挡或观测无法支持上述判断时，保留 `unknown`。

当框和文字有分歧时，可以重算一次来查看每项证据。下面先复现滑落判断，再模拟末帧目标被遮住。两次都只改内存中的副本。

```python
import json
from pathlib import Path
from robodatakit.annotation_labels import pose_phases, propose
from robodatakit.replay import build_replay

d = json.loads(Path("lab13/ep1/draft.json").read_text())
data = build_replay("lab13/robot", 1, review_config={})
hints = pose_phases(data, d["axes"])
rows = d["observations"]
task = d["labels"]["task"]
print(propose(task, rows, d["times"], hints)["outcome"])  # failure
rows[-1]["box"] = None
print(propose(task, rows, d["times"], hints)["outcome"])  # unknown
```

### 5.2 为什么要把滑落标成一个区间？

F29 能看见方块在高处，F34 看见它回到桌面。中间的时刻没有逐帧定位。因此系统提出一个包含两端的候选区间 **F29–F34**，供审核者回放。即使这次恰好对上脚本中的滑落区间，也不能由两个框断言物体在 F29 已经完全脱离夹爪。

[`_flags`](robodatakit/annotation_labels.py)还有一条来自模型的异常线索。相邻采样都报告同类异常时，程序把它们合为一个区间。单次命中就保留一个点。模型提出的滑落与位置推断出的滑落相交时，程序避免再加一份相同候选。

| 候选 | 回看视频时要找什么 | 常见混淆 |
|---|---|---|
| `slip` 滑落 | 手指仍闭合，物体相对手指下移 | 主动放置 |
| `miss` 空抓 | 手指合拢，物体仍留在支撑面 | 接触后尚未抬升 |
| `collision` 碰撞 | 画面中有意外接触或障碍物位移 | 正常接触目标 |
| `stall` 受阻 | 机械臂动作受阻，结合指令检查 | 任务要求的静止等待 |
| `other` 其他 | 保留模型指出的可见异常及理由 | 视角切换或遮挡 |

如果在 F29 和 F34 之间主动张开过手指，方块回到桌面就有另一种解释。提供开度轴时，程序会逐帧检查两次定位之间的开度变化。可以在完整的观察序列上插入一次松开，验证规则是否会撤回滑落判断。

```python
import json
from pathlib import Path
from robodatakit.annotation_labels import pose_phases, propose
from robodatakit.replay import build_replay

d = json.loads(Path("lab13/ep1/draft.json").read_text())
hints = pose_phases(build_replay("lab13/robot", 1, review_config={}), d["axes"])
hints[31] = "release"
result = propose(d["labels"]["task"], d["observations"], d["times"], hints)
assert result["outcome"] == "unknown" and result["anomalies"] == []
```

这个反例也说明了任务目标的重要性。若任务本来就是把积木放入盒子，末帧空手完全可能符合预期。要判断放置成功，还需定义容器区域并核对物体落点。下面先把提起实验的证据交给审核者。

## 6. 让人修正初稿，再量化修正了多少

### 6.1 完成一次审核

打开 `lab13/ep1/review.html`。页面沿用[v0.4 的同步回放和来源校验](REVIEW.md)，本章一次审核整条轨迹的语义标签。可按空格播放或暂停，用左右键逐帧移动。

1. 在“任务与结果”中读任务描述。结合实验目标，可以把描述改成“拿起橙色方块，保持到录像结束”。核对结果、证据帧和依据。遇到模型未选中的关键瞬间，可以把当前帧补为证据。
2. 点击“滑落 F29–34”，检查 F29 到 F34 的侧视图和斜俯视图。在“异常行为”中可以增删候选或调整区间。缩略图下的原始判断会保留，便于对照。
3. 打开“动作阶段”。展开“核对当前帧的关节读数与指令”，比较 F9 与 F10 的开度、F15 与 F16 的高度、F25 与 F26 的运动。把闭合、提起、保持的起始帧依次改成 **10、16、26**，每次按回车确认。
4. 填写审核人或代号，在备注里说明改动依据。选择“确认修改”，再点“导出 JSON”。将下载文件保存为 `lab13/review.json`。要继续工作，可以在同一份页面内重新导入它。关闭页面前请先导出。

如果初稿完全正确，选择“接受原稿”。如果整段被遮挡，缺少可信判断，可以说明原因并“拒绝原稿”。“结果无法确定”与“拒绝原稿”含义不同。前者仍可以保留准确的动作阶段，后者不会输出可用标签。

```bash
robodatakit finalize-annotation lab13/robot \
  --draft lab13/ep1/draft.json --review lab13/review.json \
  --output lab13/final.json
robodatakit annotation-stats lab13/final.json
```

[`finalize`](robodatakit/annotation.py)核对初稿内容摘要、审核文件中的初稿编号、原视频与状态序列、相机时间和已有的来源帧映射。程序会拒绝把另一段视频的审核记录套到当前轨迹上，也会拒绝将改过的标签标成“接受原稿”。审核通过时，`final.json` 保留人审标签、来源、审核人、备注和比较结果。拒绝时 `labels` 与 `comparison` 都为空。

原始示教和 `draft.json` 保持不变。这里的异常是行为候选，不能直接交给[v0.5 的裁剪命令](CLEAN.md)。一次滑落也可能正是学习失败恢复所需要的样本。

### 6.2 三处各差一帧，总共影响多大？

下面直接与脚本参考对比。没有运行浏览器审核也能复现实验。这里比较的是含可选状态修正和时间插值的完整初稿，单独的模型输出留在 `observations` 中。

```python
import json
from pathlib import Path
from robodatakit.annotation_metrics import compare_labels

root = Path("lab13")
reference = json.loads((root / "reference.json").read_text())
for ref in reference["episodes"]:
    d = json.loads((root / f"ep{ref['episode']}/draft.json").read_text())
    result = compare_labels(d["labels"], ref, d["times"])
    print(ref["episode"], result)
    assert result["matching_frames"] == 37
    assert result["matched"] == 3 and result["outcome_agreement"]
    assert abs(result["boundary_mae_s"] - 0.1) < 1e-6
```

[`compare_labels`](robodatakit/annotation_metrics.py)先把每个阶段展开成逐帧标签。两段各有 37 帧与脚本一致，合计 **74/80，阶段准确率为 92.5%**。错开的三帧是 F10、F16 和 F25。两个抓取结果也分别与脚本一致。这组数据专门用来检查管线，两条示教共享同一条运动轨迹，不能据此估计真实机器人上的成功判定准确率。

边界误差需要先明确比较的是哪一次转变。例如重复尝试抓取时，可能出现两次“靠近 → 闭合”。[`_align`](robodatakit/annotation_metrics.py)用动态规划按顺序一对一匹配方向相同的转变。每次可以跳过一侧的边界，也可以配对。先让配对数量最多，再让总时间差最小。设匹配集合为 $P$，边界时间平均绝对误差为

$$
\operatorname{MAE}=\frac{1}{|P|}\sum_{(i,j)\in P}|t_i^{\mathrm{draft}}-t_j^{\mathrm{ref}}|.
$$

三处各差约 0.1 秒，平均也约为 **0.1 秒**。多余和漏掉的转变分别记入 `extra` 和 `missed`，没有配对时误差为 `null`。因此一份漏掉全部阶段的初稿不会获得零误差。

`annotation-stats` 可以接收多个定稿文件。它把修改过的份数除以全部审核决定数，得到 `edit_fraction`。如果只导入刚才修改过的这一份，改写比例就是 1。逐帧一致率按帧数汇总，边界误差按配对数汇总，结果一致率按有定稿标签的轨迹数汇总。拒绝的轨迹只进入审核计数。审核者看过模型初稿，所以这里报告的是人机一致程度。要独立评估模型，可让另一位标注者先在看不到初稿的条件下制作参考。

## 7. 回到 SO-101 的第 126 帧

[中文指南](GUIDE.zh-CN.md)开头，SO-101 机械臂在第 126 帧触发了两条运动告警。现在可以比较它附近的原始画面和模型解释。先按指南下载[固定版本的公开示教](reference/SO101-NOTICE.md)，并按第 3 节启动本机服务。已有 `so101-full` 时直接复用。

```bash
robodatakit annotate so101-full --episode 1 --model qwen3-vl-2b \
  --port 18313 --output lab13/so101
```

这次保留两路视频。数据记录了关节角，任务要求把积木放进盒子。因此这里省略专用于垂直抓持实验的轴名和侧视高度判据，保留任务与阶段建议，并把抓稳结果留作 `unknown`。

实测从 266 帧选出了 F0、F49、F97、F145、F177、F209、F237 和 F265。模型生成了 `pick up a red block`。打开 `lab13/so101/review.html`，在 F97 与 F145 之间逐帧移到 **F126**。从俯视图可以看到手指已经靠近积木，到了 F145，侧视图能看到积木离开了桌面。再看最后一帧，积木已经出现在透明盒里。

原始任务表写的是 `pink lego brick into the transparent box`。模型提到了拿起积木，却漏掉了放入透明盒的目标，颜色描述也有出入。审核时应补上放置目标，检查最后的落点，并把接触附近的画面补为证据。仅凭夹爪减速或模型写出的“提起”，都无法定位第一次物理接触。

回看开头的两次抓取，F34 的夹爪姿势相同，方块位置却不同。保留画面、时间和每项判断的来源，让人能指出具体是哪一项出了错。现在把闭合标签向后移四帧，让模型多看几次抬升、少看几次闭合。用同样数量的示教训练，夹爪还能抓得一样稳吗？

[中文指南](GUIDE.zh-CN.md) · [上一章的跨格式转换](INTEROP.md) · [下一章的配对抓取实验](STUDY.md)
