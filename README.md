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

已完成 CIFAR-10 固定分层划分、ResNet-18 的 200 轮正式训练及最佳模型重载验证。训练于 2026-11-14 19:06 正常结束，最佳 checkpoint 为第 194 轮，Validation 准确率 95.50%；见[分类器训练记录](docs/classifier-training.md)。同日已完成四种无需训练的 Validation 可靠性基线与缓存复算，并准备好 6,000 条 Reliability Train 原始四特征及正确性标签（5,704 正确、296 错误），保留完整[实验轨迹和逐图片记录](docs/reliability-train-data.md)。尚未拟合标准化器、训练 RM 或开展最终测试；下一步补齐 Validation 的 Feature Norm 并训练 RM-Clean。
