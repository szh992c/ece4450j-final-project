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
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```

本机现有环境为 `torch 2.13.0+cu130`，GPU 为 NVIDIA GeForce RTX 5070 Ti Laptop GPU，驱动版本为 621.24。此信息用于说明本机环境；其他机器应根据驱动与设备选择适用构建。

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

## 开发进度

当前已完成项目计划与依赖配置。下一步实现 CIFAR-10 固定划分、ResNet-18 训练与验证、checkpoint 保存，再进行小规模试跑。训练和评估命令将在对应代码实现后补充。
