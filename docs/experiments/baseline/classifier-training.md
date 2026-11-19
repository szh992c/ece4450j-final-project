# 正式分类器训练启动记录

记录日期：2026-11-14。训练于 15:43:40（UTC+08:00）启动；以下是 15:48 的启动检查快照，**不代表 200 个 epoch 已训练完成**。按用户要求，确认前几轮正常后交还对话，训练在后台继续。

## 配置与数据

使用现有 CIFAR 适配版 ResNet-18，从随机初始化开始训练。配置沿用项目计划和 README 中的起始配置：

| 项目 | 本次设置 |
| --- | --- |
| 数据划分 | Classifier Train 40,000；Validation 4,000；Reliability Train 6,000 保留 |
| 划分与训练种子 | `42`，沿用 `data/splits/cifar10-seed42.json` |
| Epoch / batch size / workers | `200 / 128 / 0` |
| 优化器 | SGD，学习率 `0.1`，momentum `0.9`，weight decay `0.0005` |
| 学习率策略 | CosineAnnealingLR，`T_max=200` |
| 预处理 | 固定缩放到 `[-1, 1]`；训练随机裁剪、水平翻转；验证无随机增强 |
| 环境 | `ece4450j`；PyTorch `2.13.0+cu130`；Torchvision `0.28.0+cu130` |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| 模型选择 | 按完整 Validation 准确率保存 `best.pt` |

本次未读取官方测试集或 CIFAR-10-C，不使用 Reliability Train 更新分类器。

实际训练参数如下；该输出目录已经存在，不能用相同目录再次启动：

```powershell
python -u -m src.train_classifier --device cuda --epochs 200 --batch-size 128 --seed 42 --workers 0 --output-dir outputs/train-20261114-154340-749171
```

实际解释器为 `D:/Users/ld/anaconda3/envs/ece4450j/python.exe`。通过隐藏的独立进程启动，训练 PID 为 `7920`；PID 仅用于本次运行识别，未来可能被系统复用。

## 启动检查

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.3203 | 16.64% | 1.9459 | 26.93% | 68.80 秒 |
| 2 | 1.6819 | 36.08% | 1.4970 | 43.78% | 59.85 秒 |
| 3 | 1.3932 | 48.72% | 1.3711 | 50.00% | 60.39 秒 |

前三轮 loss 均有限且持续下降，验证准确率上升，训练／验证样本数符合固定划分。随后加载检查时，第 4 轮已完成，最佳 checkpoint 的验证准确率为 61.125%，验证 loss 为 1.10608。这些是早期开发结果，不能视为最终性能或最终测试结果。

已通过的检查：5 项基础测试、`pip check`、实际 CUDA 矩阵计算、训练配置与划分检查、源码与划分文件 SHA-256 一致性、最佳 checkpoint 的严格参数加载与张量有限性检查。此时没有再次运行完整 Validation 重载评估；训练程序将在全部 200 轮结束后自动执行该检查。

前几轮约每轮 60–69 秒，完整训练预计约 3.5 小时，实际时间取决于后续速度。系统当前接电后的自动睡眠时间为 1 小时，因此本次另启临时进程，以 `SetThreadExecutionState` 请求训练期间保持系统唤醒。该请求已成功返回，训练进程退出后自动释放；不修改系统电源方案，允许显示器熄屏。

## 输出与完成判断

本地输出目录：[本次运行](../../../outputs/experiments/baseline/runs/train-20261114-154340-749171)。数据和输出目录均被 Git 忽略。

- `config.json`、`history.json`、`best.pt`：配置、逐轮训练／验证指标及当前最佳权重。
- `requirements-lock.txt`、`source-hashes.json`、`process.json`：完整依赖快照、源码及划分哈希、启动参数与日志路径。启动时仓库 HEAD 为 `f124b11a5fe48444bba4fee20c15b8a2600943a4`。
- `startup-check.json`：早期检查结果，明确区分参数加载检查和训练结束后的完整重载验证。
- `keep_awake.py`、`keep-awake.json`：仅本次运行使用的临时防睡眠辅助程序及状态；结束后状态为 `released`，并记录训练进程退出码。
- `summary.json`：**仅在全部训练及最佳模型重载验证成功后生成**，包含最佳 epoch、验证指标和 `checkpoint_reload_verified`。

训练标准输出及进度／错误日志分别位于输出目录旁的 `train-20261114-154340-749171.stdout.log` 与 `train-20261114-154340-749171.stderr.log`。

查看当前进度：

```powershell
Get-Content outputs/train-20261114-154340-749171.stdout.log -Tail 3
Get-Content outputs/train-20261114-154340-749171.stderr.log -Tail 5
Test-Path outputs/train-20261114-154340-749171/summary.json
```

训练结束后读取 `summary.json` 并检查全部 200 轮历史，再冻结最佳模型，进入可靠性特征提取。当前训练入口不支持中断续训；系统重启或进程被终止后，已保存的 `best.pt` 仍保留。

## 完成与后续验证

2026-11-14 19:06 训练正常结束：200 轮历史完整，退出码为 0，防睡眠辅助进程已释放。最佳 checkpoint 为第 194 轮，Validation 准确率 95.50%、loss 0.1678639627；`summary.json` 记录 `checkpoint_reload_verified=true`。

同日 19:49 固定该权重完成 MSP、Margin、DOCTOR-α 和 Entropy 的 Validation 评估，再次复现 95.50% 准确率，并确认参数、BatchNorm 缓冲区、权重文件和划分文件均未改变。完整结果见 [Validation 基线报告](results.md)。
