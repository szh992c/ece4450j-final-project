# ece4450j-final-project

ECE4450J 课程期末项目。

项目目标：基于冻结的 ResNet-18，比较简单置信度分数与学习得到的可靠性模型，实现分类错误检测与低可靠性拒答。

完整方案见 [B3 Project Plan V4.1](docs/project-plan.md)，包含数据划分、两个核心实验、评估协议、时间安排与完成标准。

## 目录结构

```text
.
├── docs/          # 项目文档、设计说明与报告
├── src/           # 项目源代码
├── tests/         # 测试代码与测试用例
├── scripts/       # 开发、构建及辅助脚本
├── requirements.txt # 固定版本的项目直接依赖
├── .gitignore     # Git 忽略规则
├── CHANGELOG.md   # 任务变更记录
└── README.md      # 项目说明
```

各目录中的 `.gitkeep` 用于让 Git 跟踪空目录，添加实际文件后可删除。

## 环境准备

使用 Conda 管理 Python 环境，在环境内通过 pip 安装项目依赖。当前版本基线为 Python 3.11、PyTorch 2.13.0、Torchvision 0.28.0；PyTorch 与 Torchvision 的配对及平台安装命令依据 [PyTorch 官方说明](https://pytorch.org/get-started/previous-versions/#v2130)。

以下命令在项目根目录运行，适用于 PowerShell 或 Anaconda Prompt。

### 1. 创建并激活环境

```powershell
conda create -n ece4450j python=3.11 pip -y
conda activate ece4450j
```

已有 `ece4450j` 环境时，直接激活并使用 `python --version` 确认 Python 版本。

### 2. 安装 PyTorch

根据运行设备选择下面一个命令，再安装其余依赖。

**Windows / Linux，NVIDIA GPU（CUDA 13.0 构建）：**

```powershell
python -m pip install torch==2.13.0+cu130 torchvision==0.28.0+cu130 --index-url https://download.pytorch.org/whl/cu130
```

命令显式指定 `+cu130`，避免已有同版本 CPU 包时被 pip 判为已满足。本机现有环境为 `torch 2.13.0+cu130`、`torchvision 0.28.0+cu130`，GPU 为 NVIDIA GeForce RTX 5070 Ti Laptop GPU，驱动版本为 621.24。此信息用于说明本机环境；其他机器应根据驱动与设备选择适用构建。

**Windows / Linux，仅 CPU：**

```powershell
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
```

**macOS：**

```powershell
python -m pip install torch==2.13.0 torchvision==0.28.0
```

### 3. 安装项目依赖

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` 固定 PyTorch / Torchvision 的发行版本，具体 CPU 或 CUDA 构建由上一步选定。Conda 负责 Python 与 pip；上述深度学习和科学计算依赖统一使用 pip 管理。

| 依赖 | 用途 |
| --- | --- |
| torch、torchvision | ResNet-18、CIFAR-10、图像变换与训练 |
| Pillow | 图像读取、JPEG 等图像处理 |
| numpy、scipy | 数值计算、统计分析 |
| scikit-learn | Logistic Regression、标准化、AUROC 等指标 |
| joblib | 保存和加载 scaler、可靠性模型 |
| pandas、matplotlib | 实验结果表与绘图 |
| PyYAML、tqdm | 运行配置、进度显示 |

### 4. 检查环境

```powershell
python -m pip check
python -c "import torch, torchvision, sklearn; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('sklearn:', sklearn.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
```

GPU 环境可额外执行一次实际计算：

```powershell
python -c "import torch; x = torch.ones((32, 32), device='cuda'); print(torch.cuda.get_device_name(0)); print((x @ x)[0, 0].item())"
```

CPU 环境跳过最后一条 GPU 命令。正式实验前，保存完整环境快照以记录间接依赖及实际 PyTorch 构建：

```powershell
python -m pip freeze > requirements-lock.txt
```

`requirements.txt` 是项目直接依赖基线；环境快照用于记录具体实验环境，不能视为跨操作系统通用的安装清单。

## 分类器训练与试跑

在项目根目录激活环境后，运行小规模试跑：

```powershell
conda activate ece4450j
python -m src.train_classifier --smoke --download --device cuda --batch-size 64
```

`--smoke` 使用固定划分中的 256 张训练图片、128 张验证图片，运行 1 个 epoch；只用于检查流程。`--download` 在本地没有数据时下载 CIFAR-10。CPU 设备将 `--device cuda` 改为 `--device cpu`。

正式训练入口如下，默认训练参数为起始配置，应在最终测试前依据训练和 Validation 结果确定：

```powershell
python -m src.train_classifier --download --device cuda --epochs 200 --batch-size 128
```

划分为 Classifier Train 40,000、Reliability Train 6,000、Validation 4,000，固定种子默认为 `42`。索引清单保存于 `data/splits/cifar10-seed42.json`；程序检查已有清单与当前数据和种子是否一致，拒绝静默覆盖。训练与验证均从官方训练集读取，不评估官方测试集。

每次运行创建一个新的 `outputs/smoke-时间戳/` 或 `outputs/train-时间戳/` 目录，保存：

- `config.json`：种子、训练参数、数据划分路径、依赖版本与设备。
- `history.json`：逐 epoch 的训练和验证 loss、accuracy、耗时。
- `best.pt`：按验证准确率选择的最佳模型权重及对应配置。
- `summary.json`：最佳 epoch、验证指标及 checkpoint 重载验证结果。

程序结束前重建最佳模型，确认重载后的验证指标一致。`--output-dir` 可指定新目录；已有输出目录会被拒绝，避免覆盖实验。

当前 checkpoint 用于保存最佳分类器，不提供中断训练续跑功能。固定缩放将像素映射到 `[-1, 1]`；训练使用随机裁剪和水平翻转，验证不使用随机增强。Windows 默认 `--workers 0`，可按设备情况调整。

运行基础测试：

```powershell
python -m unittest discover -s tests -v
```

本机首次真实数据试跑记录见 [试跑报告](docs/smoke-test.md)。数据、模型和运行输出保存在本地，已通过 `.gitignore` 排除；代码与文档纳入版本管理。

## Validation 可靠性基线

固定训练好的 checkpoint，在 4,000 张 Validation 图片上评估 MSP、Logit Margin、DOCTOR-α（T=1、无输入扰动）与 Entropy：

```powershell
python -m src.evaluate_baselines --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda
```

程序只读取原训练集的 Validation 子集，不加载最终测试集。输出包含完整 logits 缓存、逐图片分数、错误检测 AUROC、AURC、Risk-Coverage CSV／PNG／SVG；默认新建时间戳目录并拒绝覆盖。使用 `--cache <predictions.npz>` 可以不重新推理而复算结果；回放会检查完整 4,000 张数据、原图 ID、来源验证指标及数组摘要。无完整性摘要的旧缓存需通过 `--checkpoint` 重新生成，原文件保留。

首次结果与完整规则见 [Validation 基线报告](docs/validation-baselines.md)：共享分类器准确率 95.50%，Margin 的 AUROC 为 0.930876、AURC 为 0.005704，在本次验证集的四种方法中最好。

## 开发进度

已完成 CIFAR-10 固定分层划分、ResNet-18 的 200 轮训练及重载验证，最佳 checkpoint 为第 194 轮，Validation 准确率 95.50%。已保存 6,000 条 Reliability Train 原始四特征及正确性标签（5,704 正确、296 错误）和[完整轨迹](docs/reliability-train-data.md)。

已完成 [RM-Clean MVP 与三特征消融](docs/rm-clean-mvp.md)，并核验了 [RM-Augmented 开发训练](docs/rm-augmented-development.md)。根据现有训练／Validation 数据完成 [瓶颈诊断](docs/reliability-bottlenecks.md)：增强模型的 Feature Norm 在干净域拖累排序，去 Norm 后 AUROC 从 0.928554 恢复至 0.932436；现有特征排序高度冗余，增加同分布训练量主要降低波动。主模型、阈值、分组指标、学习曲线和配对区间均已保存。

现已完成 [两个最终实验与 Demo](docs/final-experiments.md)：10,000 张干净测试、12 个完整受扰条件、三张核心图和六类案例均已保存。RM-Clean 干净 AUROC 为 0.924725；四特征增强的受扰宏平均差值 −0.000361，区间包含 0。独立测试支持 Norm 迁移瓶颈，主模型未替换。CIFAR-10-C 保留官方来源与分段摘要；整包 MD5 未验证。

50 项测试、独立指标／缓存审计与双轴复核通过。[课程材料与提交说明](docs/course/README.md)已整理，包含 Proposal、Baseline Checkpoint、8 页 Final Report、AI-use Statement 和 20 页可编辑课件；本地提交包与复现包已提供。团队署名、课程格式／展示时长和 AI 使用要求仍待补充。

复现 MVP：

```powershell
python -m src.train_reliability --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --validation-cache outputs/validation-baselines-20261114-202251-733905/predictions.npz --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda --bootstrap 10000
```

复现现有数据的瓶颈诊断：

```powershell
python -m scripts.diagnose_reliability --clean-run outputs/rm-clean-mvp-20261114-212830-479925 --augmented-run outputs/rm-augmented-20261114-230651-475966 --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --bootstrap 2000 --subset-repeats 10
```

下载正式受扰条件：`python scripts/download_cifar10c.py`；如需下载完整归档并验证发布 MD5，使用 `--full-archive`。

## 正式评估、图表与 Demo

已有冻结协议保存在 `outputs/final-protocol-v1.json`。复现推理会创建新结果目录，模型／源码／阈值摘要必须与协议一致：

```powershell
python -m src.evaluate_final --protocol outputs/final-protocol-v1.json --device cuda
python -m src.analyze_final --run outputs/final-experiments-20261114-235920-226123
```

打开桌面 Demo，或只输出一张无标签图片的类别、可靠性与接受决定：

```powershell
python -m src.demo --gui --image outputs/final-analysis-20261115-002450-037160/case-2-clean-id779.png --device cuda
python -m src.demo --image outputs/final-analysis-20261115-002450-037160/case-2-clean-id779.png --device cuda
```

目前支持 32×32 图片，默认 RM-Clean，界面也可切换 RM-Augmented 和 MSP；低于各自固定阈值时显示“不确定，需要人工检查”。已验证范围为 CIFAR-10 十类及本项目的受扰条件。协议首次生成、完整结果表、图表与验证入口见 [最终实验报告](docs/final-experiments.md)。

## 课程提交与解压复现

- [课程材料包](outputs/course-materials/course-materials.zip)：PDF、PPTX、来源稿和图片。
- [完整复现包](outputs/course-materials/reproduction-package.zip)：另含代码、模型、冻结协议和完整最终预测记录。
- [课程材料索引、运行命令与待补信息](docs/course/README.md)。

解压完整复现包并安装项目依赖后，从解压根目录运行 `python -m scripts.replay_submission`，无需下载图片即可重算全部 13 条件、8 种方法的指标并生成核心图表。运行 Demo 前用 `python -m scripts.relocate_protocol` 生成本地路径的协议副本，再通过 `--protocol outputs/final-protocol-local.json` 传入；原协议和资产摘要保留不变。
