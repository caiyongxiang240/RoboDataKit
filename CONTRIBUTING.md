# 参与 RoboDataKit 开发

## 从一次可复现的修改开始

每次更新从最新的 `main` 创建独立分支，通过一个完整的拉取请求（Pull Request，简称 PR）提交相关代码、回归测试、示例和文档。按[仓库模板](.github/pull_request_template.md)说明改动目的、验证结果和兼容性，附上可复现的命令。将后续修订推到同一分支，检查最终提交的三项自动检查结果，再交给维护者审核合并。

先用合成数据复现问题，记录 Python 版本、命令、配置和随机种子。每个 PR 聚焦一个行为变化。提交日志前请去掉个人路径、密钥和未授权的原始数据。

修复缺陷时，先把最小失败用例写进对应的 `tests/test_*.py`，在修复前确认它能暴露问题，修复后重跑同一用例。可参考 [ALL 的环境复制修复 PR #314](https://github.com/cpnota/autonomous-learning-library/pull/314/files) 对默认参数和自定义参数分别验证的做法。比如调整划分逻辑时，同时验证自动分组和显式锁定验证集。若两者与同源约束冲突，测试应确认程序拒绝导出。

## 本地检查

在项目根目录使用 Python 3.11 或 3.12。以下命令适用于 Bash。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,curate,convert,dev,train,vision,sim]'
python -m pip check
python -m unittest tests.test_curate_split -v
python -m unittest discover -s tests
python -m ruff check .
python -m ruff format --check .
```

Ruff 的版本和规则在 `pyproject.toml`。检查模式不会改写文件。需要自动排版时运行 `python -m ruff format .`，用 `git diff` 复核改动，再重跑检查。修改 HTML 或 JavaScript 时请另做浏览器验证，Ruff 只检查 Python。

## 端到端验证

用新的目录名和报告文件名运行以下命令。重复运行时请换一组名称，以保留旧结果。

```bash
python examples/make_curation_demo.py lab08
robodatakit curate lab08 \
  --config examples/curate_demo.json \
  --analysis examples/distribution_demo.json \
  --profile examples/quality_routes.json \
  --output subsets --html check08.html
robodatakit check subsets/train
robodatakit check subsets/validation
```

打开 `check08.html`，核对 `subsets/curation.json` 中的训练预算、验证集和两次泄漏审计。验证集 ID 应与 `features.fit_ids` 无交集。若改动影响视频或 LeRobot 读取，请补充对应的回放或加载结果，并注明测试数据来源。

## 转换模块回归

运行 `python -m unittest discover -s tests -p 'test_conversion*.py' -v`。用[双相机示例](CONVERSION.md)复核两种选帧策略，检查时间偏差的方向、未选帧数和逐像素回读。新增输入格式时，请给出已知正确的源帧序列，并用一个损坏的副本验证错误定位。

涉及录包或强化学习数据集时，在单独的 Python 3.11 或 3.12 环境安装 `python -m pip install '.[convert,rosbag2,rlds]'`。运行 `python -m unittest tests.test_rosbag tests.test_rlds tests.test_interop tests.test_conversion_events -v`，跟着[跨格式实验](INTEROP.md)核对指令数、末次观测和消息时间对。提交示例生成脚本与测试，不要提交录包、图像、TFRecord 分片或本地生成的训练目录。

## 视觉标注回归

安装 `.[convert]` 后运行 `python -m unittest tests.test_annotation tests.test_annotation_demo tests.test_annotation_metrics tests.test_keyframes tests.test_vlm`。跟着[标注教程](ANNOTATION.md)检查两次相同动作是否产生不同结果，再给关键帧之间插入一次松开，确认程序会撤回滑落推断。修改页面后可在装有 Playwright 和 Chromium 的测试环境运行 `python -m tests.browser_annotation`，也可以在命令末尾指定本机 Chromium 可执行文件。

更新示例回答时记录模型、权重版本、运行时和关键帧，分别核对模型原话、目标框、算法初稿与脚本参考。把实测回答和人工审核分开保存。自动测试回放示例回答，只连接临时的本机测试服务。公开提交中保留合成数据生成脚本，不要加入模型权重、用户录像或个人审核记录。

## 训练模块回归

运行 `python -m unittest tests.test_training tests.test_bc_models tests.test_reach tests.test_copy_state_baseline -v`。训练类测试在没有 PyTorch 的环境中会跳过，应在安装 `train` 和 `curate` 后再执行。修改状态窗口需检查首帧、末帧、跨轨迹边界和有效计数。修改优化器、随机采样、检查点时，比较同机连续训练与中断续训所得的模型张量、回放状态和验证轨迹。CI 的 Python 3.12 任务还通过已安装的命令行工具验证续训与复评。

## 配对抓取实验回归

运行 `python -m unittest discover -s tests -p 'test_study*.py' -v`。用[参考实验](STUDY.md)检查每个训练种子、策略和处理组是否覆盖相同的场景编号。变更采样器时核对每批均匀抽到的窗口、优先窗口和示教来源。变更统计方法时用可穷举的样本验证双侧尾部、并列结果和多项校正。只有一次训练时，显著性和区间应留空。

修改交互报告后，在装有 Playwright 和 Chromium 的环境中运行 `python -m tests.browser_study`，可在命令末尾指定浏览器可执行文件。新增实验请单独保存计划与原始观测，注明数据来源和随机性。保留历史参考记录，方便读者复算已发表的数值。

## 提交与版本

[CI 工作流](.github/workflows/ci.yml) 在推送、PR 和手动触发时运行。Ruff 单独检查，Ubuntu 上的 Python 3.11 和 3.12 分别安装项目、运行回归测试和合成数据导出。CI 不需要私有数据、GPU 或外部模型凭据。浏览器和官方 LeRobot 加载测试需单独执行。

PR 中写明复现步骤、修复前后的结果、兼容性和未验证项。发布时以 `pyproject.toml` 的版本为准，同步 README 和示例。兼容的缺陷修复递增补丁号，新增功能递增次版本号。破坏兼容性的改动递增主版本号，并在版本说明中列出迁移办法。发布前从干净环境重跑检查，并核对标签 `vX.Y.Z` 与包版本一致。

## 视觉与物理测试

按 `VISION.md` 配置渲染后运行 `python -m unittest discover -s tests`。至少复核双时钟选择、首帧和尾帧因果边界、隐藏视角不影响特征、检查点复评、夹爪失去接触、相机与动作先后顺序。测试输出若包含 skipped，核对是否漏装 PyTorch、torchvision、MuJoCo 或缺少可用 OpenGL 上下文。GitHub Actions 的 Python 3.12 任务配置 OSMesa 和 CPU 依赖，3.11 路径保留可选依赖缺失检查。
