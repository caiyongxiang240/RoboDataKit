# RoboDataKit 1.0

训练前，先检查本地 LeRobot v3.0 数据集中的轨迹和数值。工具按原始顺序分批扫描 Parquet，输出定位信息与 JSON 报告。检查过程离线、只读，无需机器人、GPU、PyTorch 或模型密钥。

**check 通过的含义**仅限已实现的表格规则。该命令不检查视频解码、跨模态对齐、任务标签、机械臂的物理可行性和训练有效性。工具不会改写、删除或修复原始轨迹。

## v1.0 双摄像头模仿学习与 MuJoCo 抓取

[视觉训练与评估教程](VISION.md) · [项目路线图](ROADMAP.md) · [版本记录](CHANGELOG.md)

在 LeRobot 数值和视频审核的基础上，对比状态、单视角、双视角的策略。提供轻量残差网络、ViT、ACT 风格 CVAE、条件扩散和 MuJoCo 抓取环境。可选本地 torchvision 权重。SO-101 仅报告真实示教的离线预测误差，抓取成功率来自桌面方块仿真。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/vision-py312.txt ".[vision,sim,curate,dev]"
robodatakit grasp-demo --output lab10
robodatakit vision-train lab10 --plan examples/vision_grasp.json --output runs/grasp
```

用浏览器打开 `runs/grasp/report.html` 查看双摄像头、抬升高度、接触情况及配对测试结果。完整测试另加 `analysis` 依赖。Linux 无显示器时请参考 `VISION.md` 的渲染设置。只做旧版数据检查时无需安装视觉训练和仿真依赖。

## v0.9 从训练子集到行为克隆

[训练指南、公式与实测结果](TRAINING.md) · [配置示例](examples/train_reach.json) · [测试](tests/test_training.py)

两种实验分别回答「能否预测下一段动作」和「依据自己造成的新状态继续行动后，还能否停在目标附近」。所有模型使用状态历史。SO-101 只测离线误差，闭环只支持随附的二维点运动任务。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/training-py312.txt ".[train,curate,dev]"
python examples/make_reach_demo.py lab09
robodatakit train lab09/subsets --config examples/train_reach.json --output runs/first
robodatakit benchmark lab09/subsets --plan examples/bench_budget.json --output runs/budget
```

打开 `runs/budget/report.html` 查看各预算的种子均值、样本标准差和轨迹。安装 PyTorch 只影响训练相关命令。默认在 CPU 上运行，数据和报告留在本地。需要新名称保存每次运行。


## v0.8 智能筛选、独立验证集与 LeRobot 训练子集

[实现原理与代码](CURATION.md) · [贡献与测试](CONTRIBUTING.md) · [版本记录](CHANGELOG.md)

在相同训练预算下比较质量排序、聚类均衡、K-Center、最远点采样、空间覆盖增量和混合策略。先固定验证集和泄漏组，再用去重后的训练候选拟合标准化、PCA 与聚类。独立生成两个 LeRobot v3.0 目录及逐帧来源记录。

在项目根目录运行以下命令。演示使用脚本生成的三轴机械臂轨迹，不需要下载视频。输出目录和 HTML 文件须使用新名称。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/curation-py312.txt ".[curate]"
python examples/make_curation_demo.py lab08
robodatakit curate lab08 --profile examples/quality_routes.json \
  --analysis examples/distribution_demo.json --config examples/curate_demo.json \
  --output subsets --html check08.html
python examples/offline_baseline.py subsets
```

预期 84 条原始演示中，3 条未达标、16 条留作验证、训练池移除 9 条重复或近重复，56 条候选中选取 16 条。打开 `check08.html` 比较策略并回溯决策。省略 `--output` 时只做规划。两侧的来源 ID 与两轮检查均可在 `subsets/curation.json` 查询。自动复核标志和人工审核记录分开处理。

一个可替换模型、动作策略和回放采样器的离线例子位于 [offline.py](robodatakit/offline.py)。固定同一验证集比较六种方法和完整训练池可运行 `python examples/compare_curation.py lab08`。实验只报告动作预测误差。

## v0.7 数据分布与轨迹多样性

打开 [DISTRIBUTION.md](DISTRIBUTION.md) 查看公式、配置、实测结果和复现实验。建议使用 Python 3.12，在新目录执行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c reference/analysis-py312.txt ".[analysis]"
python examples/make_distribution_demo.py routes
robodatakit analyze routes --config examples/distribution_demo.json --html routes.html --json routes.json
python examples/validate_modes.py routes routes.json
```

浏览器打开 `routes.html`。示例含 72 条合成轨迹和 3 种不同任务。对比按任务和按簇着色，查看各关节在 5 个进度点的中位数、动作通道相关性和末端体素分布。已知的 4 种路线仅用于事后验证，预期 ARI 为 1。首次运行 UMAP 包含编译时间，`--no-umap` 可跳过。报告只写入数据集之外的新文件。

已有 v3.0 数值表可直接运行 `robodatakit analyze DATASET --html survey.html --json survey.json`。未提供标定时跳过工作空间覆盖率。v0.6 及更早命令继续可用，同时使用清洗和分析可安装 `".[analysis,clean]"`。

## v0.6 七维质量评分与可交互报告

安装后运行十条双相机练习。推荐 Python 3.11 或 3.12。使用已有的示例目录时跳过生成命令。报告输出文件需为新路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[score]"
python examples/make_quality_demo.py exercise
robodatakit score exercise/raw --profile examples/quality_demo.json --review exercise/simulated-review.json --html exercise.html --json exercise.json
```

这个练习故意在 EP 1 放入一个 NaN。命令写出报告后预期返回 1，表示有阻断项。0 表示报告生成且无阻断，仍可能有待复核项。2 表示参数、数据、审核或写入错误。用浏览器打开 exercise.html，点击轨迹和维度展开证据。权重试算只影响预览。

复现 SO-101 公开样本需要原始视频。首次执行下面的下载脚本或复用已有的完整数据集。

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit score so101-full --profile examples/quality_so101.json --review reference/so101-simulated-review.json --html quality.html --json quality.json --note "仅 EP 1 含模拟审核，其余 49 条未提供审核。阈值用于演示。"
```

评分只用于安排排查优先级，不会修改源数据或触发清洗。请先阅读[计算方法、阈值表和复现实验](QUALITY.md)，尤其是缺失证据、审核范围和评分适用条件。若也要清洗和运行全套验收，安装 ".[clean,score]"。

## v0.5 按人工审核结果清洗与重新导出

从 v0.4 审核 JSON 构建一个独立的本地 LeRobot v3.0 数据集。每个保留的连续片段成为一条新轨迹。检测记录和原始目录都保持不变。详见[清洗实现导读](CLEAN.md)。

在仓库根目录用 Python 3.11 或 3.12 运行下面的双相机练习。测试卡和审核结论由脚本生成，首次安装需要联网。剪辑需要支持 libx264 的 PyAV。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[clean]"
python examples/make_clean_demo.py lab
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --dry-run
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --output lab/trim
robodatakit check lab/trim
python examples/compare_clean.py lab/raw lab/trim --episode 1 --output lab/compare.html
```

预期 40 帧保留 31 帧，3 条新轨迹分别有 20、5 和 6 帧。查看 lab/trim/robodatakit/report.json 和 lineage.parquet 可核对原因和来源。加上 `--mode drop`，并换一个新目录导出时，只有无命中的原轨迹 0 保留下来。

默认只选中有审核文件的轨迹，遇到待审或存疑事件会停止。只有确认异常会主动触发裁剪。片段至少 2 帧，可通过 `--min-frames` 调整。使用未审核数据前请明确选择 `--unreviewed keep`。样例仅验证工程流程，拆出的部分任务片段仍需按训练目标筛选。

## v0.4 异常标注与人工审核

在仓库根目录运行以下命令。建议使用 Python 3.11。输出请使用新路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_review_demo.py review-data
robodatakit review review-data --episode 1 --trajectory examples/review_demo.json --output review.html
```

用浏览器打开 review.html，点击队列里的第 6 帧，分别查看速度和加速度警告。可逐帧核对双路画面、记录结论、补标区间和导出审核 JSON。浏览器缓存可能失效，换浏览器或移动文件前请导出结果。审核只保存到缓存或导出的 JSON，原始轨迹和 HTML 均保持不变。

复现真实 SO-101 样例需要联网下载数据。已有 so101-full 目录时跳过下载命令。

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit review so101-full --episode 1 --trajectory examples/so101_review.json --width 512 --output so101-review.html
```

样例阈值用于展示审核流程，不能直接用作物理安全限值。详见[异常标注与人工审核说明](REVIEW.md)。

## v0.3 多相机与关节曲线同步回放

新命令 replay 支持单条 LeRobot v3.0 轨迹的相机回放和位置、速度、加速度曲线联动。先安装可选视频依赖，生成两路带帧号的测试视频，然后导出单文件回放。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_replay_demo.py demo-replay
robodatakit replay demo-replay --episode 1 --output demo.html
```

用浏览器打开 demo.html。按空格播放或暂停，左右键逐帧，在曲线上点击或拖动定位。导出成品中内嵌了所选相机的画面和对应轨迹数据。

真实 SO-101 样例需要两个视频分片，可使用以下命令下载至新目录并导出。数据来源为 [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace)，Apache-2.0。

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit replay so101-full --episode 1 --output so101.html
```

更多 API、时间公式、具体示例与测试见 [同步回放导读](REPLAY.md)。只安装基础依赖仍可执行 check。原有 check 不解码视频。replay 按文件时间对应画面，无法独立验证真实物理传感器同步。

## v0.2 轨迹分析

新增按通道统计速度、加速度、单步动作变化和静止片段的功能。[轨迹检测实现笔记](TRAJECTORY.md) 详细说明计算、阈值、测试和使用边界。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_motion_demo.py motion-demo
robodatakit check motion-demo --trajectory examples/motion.json --json motion-report.json
```

该合成样例产生 4 条警告，退出码为 0。对照 [轨迹样例报告](reference/motion.json) 查看位置和数值。自己的数据应先用 `--trajectory examples/stats.json` 只统计峰值，再用人工核验的正常样本选择各维阈值。未提供 `--trajectory` 时沿用 v0.1 的行为。

## v0.1 基础检查示例

进入 RoboDataKit 仓库根目录。需要 Python 3.9+，建议新环境使用 3.11。首次安装需要下载依赖，以下为 macOS / Linux 命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_demo.py demo-ok
robodatakit check demo-ok
python examples/make_demo.py demo-bad --broken
robodatakit check demo-bad --json report.json
```

已安装项目的用户可直接从生成数据开始。第一组有 3 条轨迹、18 行数据，分布在 2 个文件里。第二组人为加入两个异常，最后一条命令应返回退出码 1。轨迹、帧、文件内行号和向量分量均从 0 计数。

| 规则 | 轨迹 | 帧 | 检查结果 |
|---|---:|---:|---|
| non_finite | 1 | 2 | action[0] 为 NaN |
| time_order | 2 | 3 | 与上一帧时间戳相同 |

[异常样例报告](reference/broken.json) 可与本地结果对照。样例只包含检查所需的表，不是完整的机器人训练集。生成脚本拒绝写入非空目录，报告必须写在数据集外部且文件名不能已存在。再次运行请直接检查已生成的数据，或换用新路径。

## 用真实机械臂数据复现

可选脚本通过 curl 从 Hugging Face 获取指定版本的 [SO-101 Pick and Place](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657)。只取一个 JSON 和两个 Parquet，不取视频。需要网络，目标目录不能已存在。下载中断后可指定另一个新目录重试。

```bash
sh examples/fetch_so101.sh so101
robodatakit check so101 --json so101-report.json
```

[本次实测结果](reference/so101.json) 为 50 条轨迹、11,939 行，0 个错误和 0 个警告。50 条轨迹共用一个数据文件。这个样本用来验证读取和分段，无法据此推算故障检出率。

## 运行自己的检查

```bash
robodatakit check /path/to/dataset --tolerance 0.20 --json result.json
```

也可以直接调用 Python 接口。

```python
from robodatakit import check

report = check("demo-bad", tolerance=0.2)
print(report["counts"])
for sample in report["examples"]:
    print(sample)
```

| 退出码 | 含义 | 使用建议 |
|---:|---|---|
| 0 | PASS 或仅有 WARN | 查看警告后决定是否训练 |
| 1 | FAIL，存在规则错误 | 根据示例定位数据，检查采集或转换环节 |
| 2 | 输入不受支持、读取失败或报告无法写入 | 检查路径、版本、参数及文件完整性 |

终端列出前 10 个示例。JSON 每条规则最多保留 10 个示例，全量触发次数见 counts。同一处故障可能触发多个规则，错误数不能直接当作损坏帧数。若整份分片缺列或缺失，行数统计只包含实际可扫描的数据，优先排查文件级错误。

## 检查范围与实现

遵循 [LeRobot v3.0 存储结构](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) 的常用子集。输入应为完整的本地数值表，采用默认路径，轨迹编号从 0 开始且连续。同一轨迹在一个数据分片内连续存储。支持一维非空 float32 或 float64 的 action 和 observation.state。其他格式可能无法检查。

```text
dataset/
  meta/info.json
  meta/episodes/chunk-000/file-000.parquet
  data/chunk-000/file-000.parquet
  data/chunk-000/file-001.parquet
```

| 步骤 | 实现 | 判定依据 |
|---|---|---|
| 1 | load_info | 读取版本、总数、采样率、存储模板和向量规格 |
| 2 | read_manifest | 根据 data/chunk_index 和 data/file_index 定位分片，验证轨迹区间 [dataset_from_index, dataset_to_index) 连续、无重叠且与 length 一致 |
| 3 | scan_file | 每次最多读取 4096 行，保留原始顺序，检查轨迹归属、全局 index、局部 frame_index、时间戳 |
| 4 | vectors | 对照特征定义检查动作与状态的数据类型、维度、空值、NaN 和无穷大 |
| 5 | run | 核对轨迹长度和总帧数，汇总每项触发次数及示例 |

同一轨迹内，时间倒退、重复、负值或非有限值记为错误。正间隔相对 1/fps 的偏差超过 20% 时默认警告，比较时额外保留 1 微秒浮点容差。20% 是本工具可调整的初始值，不是 LeRobot 的强制标准。新轨迹重新计时合法。采样间隔异常只能提供排查线索，不能证明物理相机丢帧。仅靠相邻间隔也不能发现整段信号的固定时间偏移。

## 开发与验收

```bash
python -m unittest discover -s tests -v
```

- 在 robodatakit/audit.py 添加规则，调用 flag 记录定位信息。CLI 与报告逻辑独立于数据集。
- 在 tests/test_audit.py 对干净样本注入一个已知故障，断言触发规则和位置。再增加一个外观相似但合法的反例。
- 从源码目录用 python -m robodatakit check demo-ok 运行最新代码。已安装的命令行入口如需更新，重新执行 python -m pip install . 即可。

下一步建议增加转换前后对比。以同一批轨迹为输入，对照动作向量、关节名称、单位和时间轴，先明确允许的坐标和单位变换，再检查未声明的差异。在副本中平移动作序列、交换两个关节列，验证哪些错误只能通过成对比较发现。
