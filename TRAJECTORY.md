# RoboDataKit v0.2 · 从关节读数识别运动异常

一条轨迹有 6 帧，最后三个关节位置读数依次是 0.3、0.4、0.8，每隔 0.1 秒采样一次。三个值都有效，时间戳也连续，[基础检查](AUDIT.md)可以顺利通过。再看每个采样周期内移动的距离，最后一段却是前一段的四倍。

按本文示例的筛查阈值，这一次变化会产生两条告警。速度告警落在第 5 帧，加速度告警却落在第 4 帧。要在视频里找到对应的动作，先得弄清楚每个量描述哪一段时间。

## 1. 同一组采样点，两个时间位置

用 `q` 表示 `observation.state` 中的关节位置，用 `t` 表示从轨迹起点算起的秒数。帧号从 0 开始。把这条轨迹的末三帧展开，就能看到两个采样区间。

| 帧号 | 时刻（秒） | 位置 | 用表中相邻两帧计算的平均速度 |
|---:|---:|---:|---:|
| 3 | 0.3 | 0.3 | — |
| 4 | 0.4 | 0.4 | (0.4 − 0.3) / 0.1 = 1 |
| 5 | 0.5 | 0.8 | (0.8 − 0.4) / 0.1 = 4 |

### 速度描述一个区间

[`TrajectoryMonitor._pair`](robodatakit/trajectory.py) 收到相邻两帧 `left` 和 `right` 后，按实际时间差逐轴计算速度。

```python
dt = right.t - left.t
v = (right.q - left.q) / dt
```

程序把结果标在区间右端。因此读到第 5 帧时，速度 4 归入第 5 帧，报告中的 `dt_s` 记录区间时长。阈值比较用绝对值，报告保留正负号，方便回看运动方向。两个采样点只能给出区间平均速度。

### 加速度描述两个区间之间的变化

前一段速度 1 对应区间中点 0.35 秒，后一段速度 4 对应 0.45 秒。两者相差 0.1 秒，估计加速度为 (4 − 1) / 0.1 = 30。两个区间交界于第 4 帧，所以等第 5 帧到达后，程序把加速度写回第 4 帧。

若两段时长分别为 `self.prev_dt` 和 `dt`，中点间距仍为两段时长之和的一半。由此得到通用计算式。

```python
a = 2.0 * (v - self.prev_v) / (dt + self.prev_dt)
```

等间隔采样时，令每段时长为 `h`，上式化为 `(q[i] - 2*q[i-1] + q[i-2]) / h**2`。中间位置若多了测量误差 ε，估计加速度就会改变 −2ε/h²。采样越密，同样大小的抖动在加速度上就越显眼。检测器保留原始读数，校准阈值时可以先测量静止状态下的噪声。

[不等间隔测试](tests/test_motion_edges.py)用一条已知答案的轨迹验证公式。取 q(t) = −t²，在 0、0.030、0.067 秒采样，两段平均速度分别是 −0.030 和 −0.097。用中点间距计算得到 −2，与解析结果一致。若直接除以后一个间隔 0.037 秒，结果约为 −1.81。

## 2. 分辨指令突跳和持续停顿

位置记录了机器人实际到达哪里，控制指令记录了控制器发出什么要求。这两组信号提供不同的证据。

### 相邻指令改变了多少

记 `action` 中的指令为 `u`。对相邻指令做差，便可找出单步变化超过阈值的轴。

```python
step = right.u - left.u
indices = np.flatnonzero(np.abs(step) > limit)
```

若控制器发送目标角度，`step` 就是两次目标角度之差。若控制器发送增量，它表示两次增量的差。这个量按步计算，换采样频率或控制方式时要重新校准。一次正常的夹爪开合也可能触发告警。

同一规则在同一帧上命中多个轴时，报告只计一次，`axes`、`values`、`limits` 按顺序给出对应的轴、读数和上限。连续三步超限则记录三次。状态和指令允许维度不同。某一帧缺失指令时，涉及该帧的指令差失效，有效位置仍能产生速度和加速度。

### 低速和静止有什么区别

每秒采样 10 次时，6 帧跨越 5 个区间，恰好持续 0.5 秒。假设每帧向前移动 0.02，速度 0.2 低于示例上限 0.5，但半秒内已经走了 0.1。若规定整段位置范围最多为 0.03，就能把这段缓慢漂移与静止区分开。

检测器在所有启用的状态轴上同时检查三项条件。

- 相邻区间的绝对速度均不超过 `idle_speed`。
- 每个轴在整段内的最大值与最小值之差均不超过 `idle_range`。
- 至少有两个点，首尾相隔至少 `idle_seconds` 秒。时间比较留出 1 微秒的浮点余量。

`IdleWindow` 在候选阶段用双端队列保存采样点。新点使范围越界时，程序从左侧移除最旧的点并重算极值，直到剩下的尾段满足范围要求。这样，停顿之前的微小漂移不会掩盖随后的停顿。

达到最短时长后，程序清空队列，只保留起止点和逐轴极值。速度或范围越界、数据中断或文件结束时，`close` 结算一次，输出互不重叠的区间。候选阶段的内存随帧数和维度增长，高频长窗口下可以用逐轴单调队列降低反复计算极值的成本。

## 3. 用三条轨迹验证四条规则

在仓库根目录执行以下命令。检测器从 JSON 格式的文本文件读取规则，也用同一格式保存报告。合成数据每秒采样 10 次，轨迹 0 就是开头的例子，轨迹 1 把指令从 0.2 改到 0.9，轨迹 2 保持位置不变。数据目录和报告请使用新路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_motion_demo.py motion-demo
python -m robodatakit check motion-demo --trajectory examples/motion.json --json motion-report.json
python -m unittest discover -s tests -v
```

[配置文件](examples/motion.json)给出这组数据的筛查阈值。[参考报告](reference/motion.json)共记录四条警告，状态为 `WARN`，退出码为 0。

| 规则 | 轨迹 | 帧号 | 测量值 | 触发条件 |
|---|---:|---|---|---|
| `joint_speed` | 0 | 5 | 约 4 | 绝对值大于 3 |
| `joint_acceleration` | 0 | 4 | 约 30 | 绝对值大于 20 |
| `action_jump` | 1 | 3 | 约 0.7 | 绝对值大于 0.5 |
| `stationary_segment` | 2 | 0–5 | 持续 0.5 秒，位置范围为 0 | 速度上限 0.05，范围上限 0.01，最短 0.5 秒 |

也可以直接读取 Python 返回的报告。`counts` 统计所有命中，`examples` 为每条规则保留最早的 10 个定位样例。若基础检查发现数据错误，整体状态仍为 `FAIL`。

```python
import json
from pathlib import Path
from robodatakit import check

config = json.loads(Path("examples/motion.json").read_text())
report = check("motion-demo", trajectory=config)
print(report["trajectory"]["peak_abs"])
for e in report["examples"]:
    print(e["rule"], e["episode"], e["frame"], e.get("end_frame"))
```

| 调用方式 | 检查结果 |
|---|---|
| `check(path)` | 结构、帧序列、时间戳与数值有效性 |
| `check(path, trajectory={})` | 额外统计各轴绝对峰值、有效样本对和三帧窗口数 |
| `check(path, trajectory=config)` | 按配置启用相应规则，未启用静止检测时 `stationary_seconds` 为 `null` |

## 4. 怎样判断两行数据可以相减

相邻的文件行有时属于两条轨迹。拿上一条的终点和下一条的起点做差，就会凭空产生一次突跳。[`audit.py`](robodatakit/audit.py) 按批读取 Parquet 数值表，每批 4,096 行。[`trajectory.py`](robodatakit/trajectory.py) 在批次之间保留状态，按数据本身判断连续性。

| 步骤 | 程序保留的信息 |
|---|---|
| `cli.py` 的 `main` | `--trajectory` 指向规则配置，`--json` 指向输出报告 |
| `Audit.scan_file` | 来源文件、行号、轨迹号和帧号 |
| `TrajectoryMonitor.push` | 把有效样本封装为 `Sample`，与上一个点核对连续性 |
| `_pair` 与 `_measure` | 保留上一段速度与时长，更新峰值和有效窗口数，归并各轴告警 |
| `IdleWindow.push` 与 `close` | 延长或结算静止片段 |
| `TrajectoryMonitor.summary` | 汇总通道名、配置、有效窗口数、峰值、静止秒数与单位 |

切换轨迹或文件分片、缺帧、索引非法、时间差非正以及采样间隔超差都会断开差分历史。默认允许实际间隔偏离标称周期 20%，另加 1 微秒。通过检查后，计算仍使用实际时间差。

## 5. 在自己的数据上校准

以 SO-101 机械臂的抓取记录为例，先用空配置统计测量值。已有同版本数据时可以跳过下载。

```bash
sh examples/fetch_so101.sh so101
python -m robodatakit check so101 --trajectory examples/stats.json --json stats-report.json
```

**先核对有效窗口数。** 在[参考统计](reference/so101-motion.json)中，50 条轨迹共 11,939 行。每条轨迹的第一帧都缺少前一个点，速度和指令差各有 11,889 个有效区间。加速度还要再少一个点，因此有 11,839 个三帧窗口。若 `valid_windows` 为零，相应峰值为 `null`，表示缺少测量依据。

**再确认每一轴的含义。** 对照 `axis_names` 和[数据元信息](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/blob/f641879e22172be7e8161d5e6c1503c2d2feb657/meta/info.json)。这份元信息给出了采样率和通道名称，角度单位还要查[采集驱动](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py#L65-L74)和设备配置。若位置以度计，速度就是度每秒。若位置经过归一化，速度保留对应的归一化单位每秒。连续旋转关节跨过 ±π 时，应先展开角度，避免把周期边界当成跳变。

**最后根据正常样本设阈值。** 选取同设备、同采样频率、同任务和同指令表示的正常轨迹，逐轴收集速度、加速度和单步指令变化的绝对值分布。用高分位数提出初始阈值，再在独立样本上复核误报和漏报。报告只保存峰值，计算分位数需要另行保留窗口读数。

每条规则可用一个非负阈值，也可按轴给出数组。数组里的 `null` 屏蔽该轴的超限警告，仍保留峰值统计。若状态向量还包含力传感器或开关量，可用这种方式只筛查位置通道。例如，只对两维指令中的第二维启用突跳检测。

```json
{"max_action_step": [null, 0.5]}
```

静止检测需要同时设置三个 `idle_` 参数，速度和范围须选择相同的轴。用已知静止的片段估计噪声，再用缓慢移动、正常抓持和等待片段校验。阈值用于筛选需要复核的时刻。夹爪减速可能刚好发生在接触物体时，这就需要把读数放回画面中观察。下一篇介绍[如何同步回放视频与关节曲线](REPLAY.md)。

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
