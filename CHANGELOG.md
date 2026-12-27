# 版本记录

## 1.3.0

- [视觉语言模型辅助标注](ANNOTATION.md)用两次关节运动完全相同的抓取，解释怎样从双相机画面分辨抓稳和滑落。
- `annotate` 选取关键帧，调用本机模型描述任务、划分动作阶段、定位物体并生成异常候选。示例可以离线回放保存的模型回答。
- 在浏览器中逐帧核对目标框、修改阶段边界和异常区间。`finalize-annotation` 重新核对来源，单独保存审核结果。`annotation-stats` 汇总改写比例、阶段一致率和边界时间误差。
- 两个 Python 版本都从安装包读取审核页面与示例回答。自动检查无需下载模型权重。

## 1.2.0

- [跨格式转换教程](INTEROP.md)从同一段抓取动作出发，解释 ROS 2 录包、强化学习数据集规范 RLDS 和 LeRobot v3 如何表达一次决策。`convert` 与 `verify-conversion` 可在三者和 HDF5 之间复用。
- 读取 TFDS 的嵌套步骤，保留奖励、折扣、末次观测和轨迹结束方式。缺少真实末步时显式标记占位，裁剪掉轨迹结尾时更新截断标记。
- 读取 SQLite3 和 MCAP 录包，导出 SQLite3。按关节名恢复列序，按消息头的整数纳秒选择画面，同时保留记录时间。报告列出未映射字段和主题，缺帧时指出失败位置。
- 新增两个离线示例。GitHub Actions 在 Python 3.11 和 3.12 上验证录包往返，并在 3.11 上用 TensorFlow Datasets 检查末步和分区。

## 1.1.0

- [统一数据模型与 HDF5 双向转换](CONVERSION.md)新增 `convert` 和 `verify-conversion`。通过 `.[convert]` 安装可选依赖，支持外部单轨迹字段映射、项目多轨迹 HDF5 和 LeRobot v3。
- 以指令为时间基准，默认选取已经采到的最新状态和图像。最近邻模式报告未来观测数量。来源表保留原始时刻，清洗与筛选继续追溯到选中的源帧。
- 回读验证覆盖轨迹边界、任务、轴顺序、单位、数值类型、逐帧时间和 RGB 像素。单通道状态和动作兼容标量及旧版单元素列表。
- GitHub Actions 在 Python 3.11 与 3.12 上运行双相机往返示例和转换回归测试。

## 1.0.0

- 新增 `vision-prepare`、`grasp-demo`、`vision-train` 和 `vision-eval`，保留早期命令及模型格式。视觉检查点独立存储，仅支持推理和复评。
- 图像采样同时检查重编码后的 PTS 和上次导出保存的相机源时钟，阻止未来画面进入当前观测。对应回归测试见 `tests/test_vision_data.py`。
- 增加共享视觉编码器、相机顺序校验、状态查询注意力、视觉 ACT 与条件扩散。双路示教和闭环回放可在自包含 HTML 查看。
- 新增 MuJoCo 笛卡尔平行夹爪、接触和连续抬升判据、配对场景、Wilson 区间、动作时序集成实验。
- 这一版的视觉实验使用 LeRobot v3 数据。格式扩展见[路线图](ROADMAP.md)。

## 0.9.0

- 引入可选 PyTorch 训练依赖，以及 `train`、`benchmark`、`evaluate` 三个命令。支持 MLP、Transformer、ACT 风格 CVAE 与条件扩散四种状态模型。
- 增加轨迹内窗口、有效动作掩码、三种序列采样方式、配对随机种子、检查点复评及续训。`load_policy` 可加载完整动作块与单步策略。
- 增加二维到达任务、目标位置偏移实验、固定预算数据对照和 SO-101 保持当前关节指令基线。提供离线交互报告与 JSON、JSONL。
- 修复加载导出数据时没有复核机器人类型与跨分区相同数值轨迹的问题。见 `tests.test_training.Training.test_identical_stream_or_wrong_robot_after_export_rejected`。
- 将 CPU 训练、断点续训与复评加入 Python 3.12 的 GitHub Actions 任务。保留不安装 PyTorch 的 3.11 测试路径。

## 0.8.0

- 新增 `curate` 命令、固定尺度的数值近重复分组、同源与采集会话隔离、训练池内去重及六种预算选样方法。
- 修正首版划分算法优先选择大组导致验证集重复样本偏多的问题。回归用例为 `tests.test_curate_select.Curation.test_groups_do_not_pack_duplicates_into_validation`。
- 分别生成可独立读取的训练、验证目录。支持数值表与多相机视频，保留原始轨迹和帧的来源映射。
- 新增可替换的离线模型、动作策略和经验回放，复制时保留配置并清空训练状态。测试覆盖默认设置与自定义嵌套参数。
- 引入 GitHub Actions、Ruff 和 PR、缺陷反馈模板。v0.7 及更早的 CLI 命令仍可使用。
