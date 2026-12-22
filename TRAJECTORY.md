# RoboDataKit v0.2 · 轨迹检测实现笔记

配合 `robodatakit/trajectory.py` 阅读。所有阈值都是训练数据筛查参数。程序离线读取数值表，不连接或控制机器人。

## 一次扫描的入口

在解压后的项目目录中执行。所有示例都从 0 编号，时间戳以秒为单位。样例目录应为新目录，JSON 输出不能覆盖已有文件。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_motion_demo.py motion-demo
python -m robodatakit check motion-demo --trajectory examples/motion.json --json motion-report.json
python -m unittest discover -s tests -v
```

也可以从 Python 直接调用。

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

| 入口 | 行为 |
|---|---|
| `check(path)` | 保留 v0.1 的结构、帧序列、时间戳、数值检查 |
| `check(path, trajectory={})` | 再统计各轴绝对峰值和有效样本对、三帧窗口数。关闭阈值与静止判定 |
| `check(path, trajectory=config)` | 根据显式配置启用指定规则。未提供阈值的规则只做数值统计，未启用静止检测时 stationary_seconds 为 null |

## 数据约定

`q` 来自 `observation.state`。只在选定通道表示关节位置时，差分才具有对应的关节速度和加速度含义。`u` 来自 `action`，可以是目标位置、增量或其他命令。两者维度可以不同。程序不会用控制指令代替观测位置，也不会假定两者已时间对齐。

[SO-101 样例的实际元数据](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/blob/main/meta/info.json) 给出维度、通道名称和采样率，没有写入角度单位。[LeRobot SO 系列驱动](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py#L65-L74) 支持不同的臂关节位置表示，还为夹爪单独设置范围。若原信号为度，速度单位为度/秒。若原信号为归一化坐标，则保留归一化单位/秒。位置混有力、二进制开关或其他传感器时，单独解释这些列，必要时用 null 从告警判定中排除。未做角度跨周期展开，跨 ±π 的连续转角可能表现为假跳变。

## 实现顺序和状态

| 文件及方法 | 责任 |
|---|---|
| `cli.py / main` | 将 --trajectory 指向的 JSON 读成字典。--json 独立指定输出报告 |
| `audit.py / Audit.scan_file` | 复用结构检查和 Parquet 流式读取，提供文件、行号、轨迹号与帧号。4096 行读取批次切换时保留状态 |
| `trajectory.py / TrajectoryMonitor.push` | 验证邻接关系，把当前行转换为 Sample。缺帧或时间断点后，用下一个可信点重新开始 |
| `TrajectoryMonitor._pair` | 对两个相邻时间点求动作差和状态速度。利用上一对速度计算中间帧加速度 |
| `TrajectoryMonitor._measure` | 维护每轴绝对峰值和有效窗口数。将同一条规则在同一窗口命中的各轴归并为一条警告 |
| `IdleWindow.push / close` | 跟踪低速候选片段，限制整段位移，达到时长后在结束时只报告一次 |
| `TrajectoryMonitor.summary` | 汇总配置、通道名、窗口数量、绝对峰值、静止秒数和单位说明 |

### 1. 关节速度

第 i 个时间间隔为 hᵢ = tᵢ − tᵢ₋₁。速度用这个区间内的平均变化率估计。以下展示核心语句，变量取自 `_pair` 的上下文。

```python
dt = right.t - left.t
v = (right.q - left.q) / dt
```

数组运算让每一维独立计算。程序按绝对值比较阈值，保留原始正负号用于回看方向。第 4 到 5 帧的速度事件归到第 5 帧，同时记录 dt_s。它描述一段时间内的平均速度，不能恢复两帧之间的真实瞬时尖峰。

### 2. 关节加速度

三帧给出两个速度。前一段速度对应前一段时间的中点，后一段同理。中点间距等于两段持续时间之和的一半，因此要同时使用两段时间。

```python
a = 2.0 * (v - self.prev_v) / (dt + self.prev_dt)
```

当采样间隔都是 h，上式等价于 `(q[i] - 2*q[i-1] + q[i-2]) / h**2`。第 5 帧读完才知道第 4 帧的加速度，记录时传入 left。举例，0.3、0.4、0.5 秒的位置为 0.3、0.4、0.8，两段速度为 1 与 4，加速度为 30。

不等间隔可用可解析的轨迹检验。设 q(t) = −t²，取 t = [0, 0.030, 0.067] 秒，速度为 −0.030 与 −0.097，代入得 −2。直接除以后一个间隔 0.037 会得到约 −1.81。对应测试见 `tests/test_motion_edges.py`。

二阶差分对抖动敏感。在等间隔 h 下，单个中间位置被测量噪声改变 ε 会让估算加速度改变 −2ε/h²。可先用静止采样估计噪声，再校准阈值。v0.2 保留原始信号，不自动平滑。

### 3. 动作突跳

```python
step = right.u - left.u
indices = np.flatnonzero(np.abs(step) > limit)
```

这里比较相邻指令的单步变化。若指令是目标角度，结果是两次目标角度之差。若本身就是增量命令，结果是增量命令的变化。换采样频率或控制方式时需要重新标定。单次较大变化属于复核候选，正常夹爪开合也可能触发。

每个超限事件的 axes、values、limits 三个数组一一对应。若两个轴同时超限，计数加一次。连续超限三步则记三次。动作缺失只阻断依赖它的相邻动作差，状态有效时依然计算速度和加速度。

### 4. 静止片段

在启用的所有状态轴上同时满足三项要求才算候选静止段。

- 整段每个相邻区间的绝对速度都不超过 idle_speed。
- 整段每个轴的最大值减最小值不超过 idle_range，阻止慢速单向漂移。
- 末帧时间减起始帧时间至少为 idle_seconds。比较时允许 1 微秒的浮点余量，至少要有两个点。

`IdleWindow` 使用两阶段逻辑。

1. **时长未够**。用双端队列保留候选帧。若加入新点后范围超限，从左移除最旧点并重算极值，直到剩下的尾段满足范围条件。这样进入停顿前的微小漂移不会吞掉整个停顿。
2. **时长已够**。保留起止点和逐轴极值，清空队列。继续延长直至速度或范围越界、数据断开或文件结束。每个已确认片段只在 close 时写一条警告，前后片段不重叠。

例如 10 Hz 下 6 帧表示 5 个时间间隔，恰好 0.5 秒。若每帧移动 0.02，速度为 0.2。它能通过 0.5 的速度上限，但半秒位移达到 0.1，会超过 0.03 的范围上限。合法抓持、等待和任务完成后的停顿也会被标记，应结合任务上下文复核。

候选期的内存与候选帧数和维度相关。当前为了可读性，收缩窗口会重算队列的极值。高频、长时间窗或持续慢漂移场景可改为逐轴单调队列。达到最小时长后不再保存整段原始帧。

## 如何读报告和设阈值

`examples/motion.json` 只针对 10 Hz 合成数据设计。以下数字用于说明筛查规则，不能用作硬件安全限制。

| 规则 | 轨迹号 | 定位帧 | 测量值 | 样例配置 |
|---|---:|---|---|---|
| joint_speed | 0 | 5 | 约 4 | 绝对值大于 3 |
| joint_acceleration | 0 | 4 | 约 30 | 绝对值大于 20 |
| action_jump | 1 | 3 | 约 0.7 | 绝对值大于 0.5 |
| stationary_segment | 2 | 0–5 | 持续 0.5 秒，位置范围 0 | 速度上限 0.05、范围上限 0.01、最短 0.5 秒 |

浮点运算可能在末位产生小误差。对照 `reference/motion.json` 可见每条规则触发一次，整体 WARN、退出码 0。沿用 v0.1，JSON 最多保存每条规则最先出现的 10 个定位示例。所有事件的次数均计入 counts。检查到数据错误仍为 FAIL，程序不会自动删除或修复轨迹。

### 校准自己的数据

1. 先运行 `python -m robodatakit check so101 --trajectory examples/stats.json --json stats-report.json`。如需下载，先执行 `sh examples/fetch_so101.sh so101`。配置文件中的空对象启用统计模式。
2. 观察 axis_names 和 valid_windows。SO-101 样例有 50 条轨迹，共 11,939 行。有效速度区间和动作区间均为 11,889，加速度窗口为 11,839。它们正好等于 N−E 和 N−2E，因为这批数据轨迹足够长且无断点。没有可用窗口时峰值为 null，不能当成 0。
3. 用同一设备、采样频率、任务类型和动作表示的已复核正常数据，按轴收集绝对速度、加速度和单步指令变化的分布。高分位数可以用于提出初始阈值，在独立样本上回放核验误报和漏报。当前报告只给峰值，未保存全部分布，不能通过峰值反推分位数。
4. 用已知静止的片段观察每轴速度噪声和同样时长内的位置范围。再用慢速移动及正常抓持片段做反例。夹爪和旋转关节应独立配置。
5. 阈值可以是非负数，或与通道数相同的数组。数组中的 null 屏蔽某轴的告警，绝对峰值统计仍保留。idle_speed 和 idle_range 的有效轴必须相同。三个 idle 配置项要同时提供。示例中只检查第二轴的命令变化。

```json
{"max_action_step": [null, 0.5]}
```

轨迹号切换、分片切换、缺帧、非法索引、非正时间差和采样间隔超出容差会断开差分历史。默认容差为标称周期的 20% 外加 1 微秒，适合近似固定频率的数据。有效时间间隔内始终使用实际 dt。非均匀采样偏差很大时应先确认窗口统计及采集规则。

**使用边界**。工具没有验证单位、执行器物理限位、任务是否成功或视频是否对齐。新增四条规则只提示复核，未设阈值时不会出现相应的超限告警。
