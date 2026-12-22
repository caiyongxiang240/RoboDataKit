# RoboDataKit v0.1 · 一条记录属于哪次示教？

假设机械臂连续演示三次抓取，每次记录 6 帧。导出器把前两次演示写进同一个文件，把第三次写进另一个文件。第一个文件里，时间读数从约 0.167 秒跳回了 0 秒。第二个文件里，两个相邻读数都约为 0.067 秒。**哪一处会让速度计算失效？**

每次独立示教构成一条轨迹，数据表用 `episode_index` 标识它。轨迹开始时，计时器可以归零。只有同一条轨迹内的相邻两帧才描述一次连续运动。如果它们的时间戳相同，把位移除以时间差来计算速度时，分母就会变成零。

因此，检查器先找出每一帧属于哪条轨迹，再核对帧号、时间和动作值。

## 用两份同样长的记录检验规则

LeRobot v3.0 是一种机器人示教数据格式。它把数据集说明、轨迹清单和逐帧记录分开存储。这里的帧指一次采样对应的一行数值，包含机器人测得的状态 `observation.state` 和控制器发出的指令 `action`。

在仓库根目录执行下列命令。示例使用 macOS 或 Linux 和 Python 3.12。已经安装 RoboDataKit 时，从生成数据开始即可。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_demo.py demo-ok
robodatakit check demo-ok
```

[生成脚本](examples/make_demo.py)按每秒 30 帧写入三条轨迹。检查器读到 18 行。每条轨迹从零计时，三条轨迹都通过检查。

```text
PASS  episodes=3  frames=18  errors=0  warnings=0
```

再生成一份数据。保持文件数、行数和帧号不变，只改一个动作分量和一段时间戳。

```bash
python examples/make_demo.py demo-bad --broken
robodatakit check demo-bad --json report.json
```

检查器把结果写入结构化文本文件 `report.json`，并返回退出码 `1`，表示发现数据错误。对照[样例报告](reference/broken.json)，可以找到两处错误。下表的编号都从 0 开始。

| 规则 | 轨迹号 | 轨迹内帧号 | 文件及文件内行号 | 检查器读到了什么 |
|---|---:|---:|---|---|
| `non_finite` | 1 | 2 | `file-000.parquet` 第 8 行 | 动作的第一个分量 `action[0]` 为 `NaN`，即无有效数值 |
| `time_order` | 2 | 3 | `file-001.parquet` 第 3 行 | 该帧和上一帧的时间戳均为约 0.067 秒 |

检查器为什么把第一处错误记在文件的第 8 行，却提示查看第 2 帧？答案在轨迹清单里。

## 用三个编号定位同一行

示例目录遵循 [LeRobot v3 的默认布局](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)。其中 Parquet 是按列组织表格的文件格式。逐帧表分成多个文件，每个文件称为一个分片。

```text
demo-bad/
  meta/info.json
  meta/episodes/chunk-000/file-000.parquet
  data/chunk-000/file-000.parquet
  data/chunk-000/file-001.parquet
```

`meta/info.json` 声明轨迹总数、总帧数、采样频率和字段规格。`meta/episodes/` 下的表给出每条轨迹所在的分片和全局索引区间。区间包含起点，不包含终点。

| 轨迹号 | 数据分片 | 全局区间 | 轨迹内帧号 | 文件内行号 |
|---:|---|---|---|---|
| 0 | `file-000.parquet` | `[0, 6)` | 0–5 | 0–5 |
| 1 | `file-000.parquet` | `[6, 12)` | 0–5 | 6–11 |
| 2 | `file-001.parquet` | `[12, 18)` | 0–5 | 0–5 |

全局索引 `index` 从整个数据集的起点数，帧号 `frame_index` 从轨迹起点数，报告中的 `row` 从当前文件起点数。前两者满足一条可以逐行验证的关系。

```python
expected_index = dataset_from_index + frame_index
```

轨迹 1 的第 2 帧对应全局索引 8，恰好也在第一个文件的第 8 行。换到轨迹 2，第 3 帧的全局索引是 15，文件内行号却是 3。把行号当作全局索引会把第二个错误定位到另一次示教。

可以直接读取这两行，核对报告里标记的原始值。下面使用 PyArrow 读取 Parquet 表，脚本只读取当前例子需要的列。

```python
from pathlib import Path
import pyarrow.parquet as pq

base = Path("demo-bad/data/chunk-000")
fields = ["index", "episode_index", "frame_index", "timestamp", "action"]
for file_id, row in [(0, 8), (1, 3)]:
    table = pq.read_table(base / f"file-{file_id:03d}.parquet", columns=fields)
    print(table.slice(row - 1, 2).to_pylist())
```

同时打印前一行是为了看清两种错误的区别。单看一个动作值就能识别无效分量，而时间顺序需要比较两行才能判断。

## 怎样区分计时错误与采样抖动

设同一条轨迹内相邻两帧的时间差为 $\Delta t$，每秒采样次数为 $f$。理想间隔是 $1/f$。检查器先判断时间戳是否有限且非负，再判断时间差是否为正。只有时间向前推进时，讨论采样间隔是否稳定才有意义。

对于正间隔，检查器用下面的条件识别采样抖动。参数 $\tau$ 是允许的相对偏差，默认值为 0.20。额外的 1 微秒用来吸收浮点舍入误差。

$$
\left|\Delta t - \frac{1}{f}\right| > \frac{\tau}{f} + 10^{-6}\ \mathrm{s}
$$

以每秒 30 帧为例，理想间隔约为 33.33 毫秒。

| 同一轨迹内的间隔 | 结果 | 理由 |
|---|---|---|
| 0 毫秒 | `time_order` 错误 | 两个时刻重合 |
| 33 毫秒 | 通过 | 与理想间隔相差约 1% |
| 45 毫秒 | `time_interval` 警告 | 时间仍向前推进，但间隔偏长约 35% |

`--tolerance` 接受 0 到 1 之间的数值。将容差改为 0.40 会让上表最后一行通过，零间隔仍然触发错误。选择容差时，可以先测量设备稳定运行时的采样抖动，再决定哪些偏差值得回看。

## 为什么分批读取也能发现跨批次的错误

[检查器的实现](robodatakit/audit.py)把轨迹清单保留在内存里，按原始行序分批扫描数据。每批最多 4,096 行。假如同一条轨迹的两个相邻样本恰好落在两批的交界处，检查器仍需比较它们的时间戳。因此它在批次循环外保存上一行，并用轨迹号决定能否延续比较。

| 函数 | 需要验证的关系 | 典型故障 |
|---|---|---|
| `load_info` | 版本、默认路径、采样频率和向量定义有效 | 把二维矩阵声明为一维动作向量 |
| `Audit.read_manifest` | 轨迹号从 0 连续递增，各区间首尾相接，长度与起止索引相符 | 相邻轨迹共用同一个全局索引 |
| `Audit.scan_file` | 轨迹在指定分片中连续出现，帧号、全局索引与时间一致 | 文件归属错误或帧号跳变 |
| `Audit.vectors` | 每行的动作和状态长度与声明一致，各分量均为有限数值 | 向量缺项或分量为无穷大 |
| `Audit.run` | 实际分片、每条轨迹的行数及总帧数与目录相符 | 清单引用的分片缺失 |

扫描时还会核对列类型。动作和状态各自采用非空的一维向量，元素类型为 `float32` 或 `float64`，具体精度由数据集声明。保留文件中的原始顺序，可以让重复帧、乱序帧和中途断开的轨迹直接出现在报告里。

## 读报告时先看影响范围

如果一个分片恰好存着两条轨迹，丢失这个文件会同时触发分片缺失、两条轨迹长度不符和总行数不符。**一次文件故障可以触发多条规则。** 排查时先核对文件和列，再定位具体帧。

下面的代码直接调用 Python 接口。`counts` 保存各条规则的触发总数，`examples` 为每条规则保留至多 10 个定位样例。终端默认只显示前 10 个样例。

```python
from robodatakit import check

report = check("demo-bad", tolerance=0.20)
print(report["counts"])
for item in report["examples"]:
    print(item["rule"], item["file"], item.get("row"), item["detail"])
```

在自动化流程里，可以根据命令的退出码决定下一步。

| 退出码 | 含义 | 下一步 |
|---:|---|---|
| 0 | 检查完成，状态为 `PASS` 或仅有警告的 `WARN` | 阅读警告并决定是否继续 |
| 1 | 检查完成，状态为 `FAIL` | 依据报告定位出错的分片或记录 |
| 2 | 参数、输入读取或报告写入遇到问题 | 核对路径、格式和写入条件后重新执行 |

检查器只读源数据。`--json` 需要数据集之外的新文件名，以便保留先前的报告。复用自己的数据时，把下面的路径换成本地目录即可。

```bash
robodatakit check /path/to/dataset --tolerance 0.20 --json result.json
```

## 同一份文件装下 50 条轨迹时

[SO-101 机械臂的抓放数据](reference/SO101-NOTICE.md)把 50 条示教的 11,939 帧放在同一份逐帧表中。运行下列命令可获取固定版本的数值表和元数据。下载脚本使用 `curl`，需要联网并指定一个新目录。

```bash
sh examples/fetch_so101.sh so101
robodatakit check so101 --json so101-report.json
```

[参考报告](reference/so101.json)显示 50 条轨迹全部读入，错误和警告均为 0。这个结果还能推导出下一步计算的样本数。每条包含 $n$ 帧的轨迹能提供 $n-1$ 对相邻帧。逐条相加，速度计算应有 $11{,}939-50=11{,}889$ 个时间间隔。若直接在整张表上做相邻差分，就会多出 49 次跨轨迹的比较。

[运动统计报告](reference/so101-motion.json)中 `trajectory.valid_windows.joint_speed` 的值正是 11,889。现在每个时间间隔都有清楚的归属，我们可以继续问，夹爪在哪些时刻动得异常快？[v0.2 轨迹异常检测](TRAJECTORY.md)从这一步开始。

<details>
<summary>验证基础检查规则</summary>

在仓库根目录运行下列测试。

```bash
python -m unittest discover -s tests -p 'test_audit.py' -v
```

[测试文件](tests/test_audit.py)覆盖多个轨迹共用分片、轨迹重新计时、重复帧、错误定位、缺失分片和报告保护。新增规则时，可以把触发故障的样本与外观相似的合法样本放在一起。例如，轨迹内时间归零与新轨迹从零开始应得到不同的判断。

</details>

---

[返回 RoboDataKit 中文指南](GUIDE.zh-CN.md)
