# 分类器小规模试跑记录

日期：2026-11-13。目的：验证真实 CIFAR-10 数据上的训练、验证、模型保存与重载流程。

## 环境

| 项目 | 实际配置 |
| --- | --- |
| Conda 环境 | `ece4450j` |
| Python | 3.11.17 |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU，约 12 GB 显存 |
| PyTorch | `2.13.0+cu130` |
| Torchvision | `0.28.0+cu130` |

检查时发现 Torchvision 为 CPU 构建，已安装为与 PyTorch 匹配的 CUDA 13.0 构建。`pip check` 通过。

## 数据与命令

CIFAR-10 原站下载较慢，本次改用百度对象存储镜像获取相同归档，并由 Torchvision 校验官方 MD5：`c58f30108f718f92721af3b95e74349a`。训练图片加载成功，共 50,000 张。完整归档中包含测试数据，但本次程序只读取官方训练集。

按种子 `42` 为每类划分 4,000 / 600 / 400 张图片，得到 Classifier Train 40,000、Reliability Train 6,000、Validation 4,000。完整清单位于本地 `data/splits/cifar10-seed42.json`。

已下载数据后，本次实际执行：

```powershell
conda run --no-capture-output -n ece4450j python -m src.train_classifier --smoke --device cuda --batch-size 64
```

试跑从已划分的 Classifier Train 与 Validation 中分别取前 256 和前 128 个索引，不使用 Reliability Train 或官方测试集。采用 CIFAR 适配版 ResNet-18，随机初始化，SGD 学习率 0.1、momentum 0.9、weight decay 0.0005，运行 1 个 epoch。

## 结果

| 检查项 | 结果 |
| --- | --- |
| GPU 前向与反向传播 | 通过，训练 4 个 batch |
| 训练 loss / accuracy | 4.711604 / 8.59375% |
| 验证 loss / accuracy | 16.128035 / 9.375% |
| 训练与验证 epoch 耗时 | 约 16.34 秒，包含首次 GPU 运算准备开销 |
| 最佳模型保存与重载 | 通过，重载后验证 loss、accuracy 一致 |
| 基础测试 | 5 项全部通过 |
| 依赖一致性 | `pip check` 通过 |

本次数据量和训练步数很小，准确率接近随机猜测，且验证 loss 较高。这只能证明流程可运行，不能用于评价正式训练性能、调参或回答 RQ1 / RQ2。

## 本地输出

本次输出目录：`outputs/smoke-20261113-195101-823499/`。

- `config.json`
- `history.json`
- `best.pt`
- `summary.json`

数据和运行输出被 Git 忽略；上述路径仅在生成本报告的本机存在。复现时会生成新目录，无需依赖此时间戳。

基础测试覆盖划分完整性、互斥性、分层比例和可复现性，已有划分清单保护，模型输出与梯度，以及验证阶段不修改参数或 BatchNorm 状态。规范与计划符合性审查均未发现阻止本次试跑的问题。项目尚未配置独立 lint 或静态类型检查工具。

## 后续

依据 [项目计划](project-plan.md)，下一步在完整 40,000 张 Classifier Train 上正式训练，使用完整 4,000 张 Validation 选择 checkpoint，再进入可靠性特征提取阶段。

实现采用 [Torchvision CIFAR10 接口](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html) 的训练集加载方式及 [PyTorch 模型权重保存／重载方式](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)。
