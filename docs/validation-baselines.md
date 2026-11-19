# Validation 可靠性基线结果

运行日期：2026-11-14，约 19:49（UTC+08:00）。本次完成 MSP、Logit Margin、DOCTOR-α 和 Entropy 的干净 Validation 初测；未训练 RM，未读取 CIFAR-10 Test 或 CIFAR-10-C。

同日 20:22 修复缓存完整性检查后，已用同一权重重新生成带摘要的缓存。全部预测、指标及 CSV 与首次运行一致；当前回放入口使用 `outputs/validation-baselines-20261114-202251-733905/`，旧产物保留。

## 结果

固定的 ResNet-18 在 4,000 张 Validation 图片上预测正确 **3,820** 张、错误 **180** 张，准确率 **95.50%**，交叉熵 **0.1678639606**。准确率和 loss 均复现训练结束时最佳 checkpoint 的验证结果。

| 方法 | 错误检测 AUROC ↑ | AURC ↓ | 保留 90% 图片时的错误率 ↓ | 保留 3,600 张中的错误数 |
| --- | ---: | ---: | ---: | ---: |
| MSP | 0.926354 | 0.006473 | 1.1667% | 42 |
| **Logit Margin** | **0.930876** | **0.005704** | 1.1667% | 42 |
| DOCTOR-α（TBB） | 0.926796 | 0.006454 | 1.1667% | 42 |
| Entropy | 0.926526 | 0.006532 | **1.1389%** | **41** |

AURC 按 0–1 比例计算，表中没有额外乘以 100 或 1,000。全部保留时，四种方法的错误率均为 4.50%。90% coverage 是验证集上的排序分析点，不是本次确定的部署阈值。

在本次 Validation 上，Margin 的 AUROC 最高、AURC 最低，后续 RM 应同时与它和 MSP 比较。MSP、DOCTOR 和 Entropy 的总体指标接近；Entropy 在恰好 90% coverage 处少保留一个错误，说明不同指标与运行点的排序不必一致。随后进行的[独立复核与配对 bootstrap](review.md)支持 Margin 在本验证集上的小幅总体改善；该分析不能消除模型选择影响，也不能推断干扰测试表现。

曲线：[PNG](../../../outputs/experiments/baseline/history/validation-baselines-20261114-194944-904381/risk-coverage.png)、[可缩放 SVG](../../../outputs/experiments/baseline/history/validation-baselines-20261114-194944-904381/risk-coverage.svg)。左图显示全部覆盖率，右图放大 80%–100%；曲线越低，保留样本错误率越低。

## 分类器与数据隔离

- 权重：`outputs/train-20261114-154340-749171/best.pt`，第 **194** 轮；该训练已完成全部 200 轮并正常退出。
- 权重 SHA-256：`97f4ae3a70cfb3fbb672bdcc773671b79d21344791958930521827b71edc5f8a`。
- 划分：`data/splits/cifar10-seed42.json` 的 `validation`，4,000 张，顺序与原始索引清单一致；与 Classifier Train、Reliability Train 均不重叠。
- 仅加载官方训练集中的 Validation 子集，无随机增强；预处理为 `ToTensor` 后 mean/std 均为 `(0.5, 0.5, 0.5)`。
- 使用 `eval()`、冻结参数与 `inference_mode()`；推理后逐项验证参数和 BatchNorm 缓冲区未改变。
- 训练源码／划分哈希核对通过；评估前后 checkpoint 与划分文件哈希保持一致。
- GPU：NVIDIA GeForce RTX 5070 Ti Laptop GPU；batch size 128，workers 0；本次推理及状态核验约 **4.53 秒**，不含启动与绘图时间。

## 分数与评估规则

设 `p = softmax(logits)`，所有导出的分数都采用“越大越可能出错”的方向：

| 方法 | 错误分数 |
| --- | --- |
| MSP | `1 - max(p)` |
| Logit Margin | `-(最大 logit - 第二大 logit)` |
| DOCTOR-α | `(1 - sum(p**2)) / sum(p**2)`，`T=1`，无输入扰动 |
| Entropy | `-sum(p * log(p))`，自然对数 |

分数基于缓存的 float32 logits，以 float64 计算。论文依据见[基线选择说明](../../research/reliability-baselines.md)。AUROC 以分类错误为正类。RC 曲线按错误分数从低到高保留图片；分数完全相同时，使用组内均匀随机排列下的期望风险，不依赖标签打破平局。本次四种方法各有 4,000 个不同分数，均无同分记录。

AURC 定义为 `mean(risk(k/n)), k=1..n`，即步长 `1/n` 的右端点离散积分。零覆盖率风险未定义，不补零参与计算。本次只评估错误排序和拒答表现，未计算 ECE。

## 复现与产物

从项目根目录使用 `ece4450j` 环境运行：

```powershell
python -m src.evaluate_baselines --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda --batch-size 128 --workers 0
```

不重新读取图片或模型，直接由本次预测缓存重算：

```powershell
python -m src.evaluate_baselines --cache outputs/validation-baselines-20261114-202251-733905/predictions.npz
```

默认创建新的时间戳输出目录；也可传 `--output-dir` 指定新目录，拒绝覆盖已存在目录。CPU 环境可将推理命令改为 `--device cpu`。

首次输出目录为 `outputs/validation-baselines-20261114-194944-904381/`；修复后当前缓存及结果位于 `outputs/validation-baselines-20261114-202251-733905/`。以下说明当前格式的产物：

- `config.json`：来源权重与划分哈希、训练与评估配置、版本、指标规则、当前评估源码哈希。`provenance` 仅记录原始推理证据；`execution` 单独记录本次为模型推理还是缓存回放，以及本次回放检查。
- `predictions.npz`：原图 ID、真实类别、完整十类 logits、来源信息、格式版本和完整性摘要；缓存不使用 pickle。摘要覆盖数组的形状、类型、顺序、内容与来源信息；原始推理另保存每个数组的摘要，防止处理后重新导出的缓存复用旧证据。
- `predictions.csv`：原图 ID、真实／预测类别、正确性标签与四种错误分数。
- `metrics.csv`、`summary.json`：完整精度的指标与计数；summary 仅在所有产物生成后写入。
- `risk-coverage.csv`：四种方法各 4,000 个覆盖率／风险点；PNG 与 SVG 为同一数据的图表。

运行产物按项目约定仅保存在本地并被 Git 忽略；本报告保留主要结果和复现入口。

## 验证记录

11 项 unittest 通过，包括独立手算分数、AUROC 方向、同分期望风险、AURC、单一正确性类别的未定义 AUROC、模型状态保持、缓存复算与覆盖保护。真实缓存重算的 summary 完全一致，`metrics.csv`、`predictions.csv` 和 `risk-coverage.csv` 逐字节一致；4,000 个 ID 与划分清单匹配。PNG 已视觉检查；代码的规范轴和规格轴审查均无待修复问题。

运行前发现训练阶段由 PowerShell 写出的哈希清单带 UTF-8 BOM，已兼容读取；随后真实运行与复算成功。下一步为提取 Reliability Train 特征并训练 RM-Clean，保持当前分类器与评估规则。

补充审查及修复（2026-11-14）：重新推理得到的 logits 与首次缓存逐元素一致，独立 AUROC/AURC 计算通过。审查发现的 `--cache` 完整性缺陷已修复：截断、改标签／logits／ID／来源、非法形状／类型及重新导出后复用旧数组证据都会被拒绝；校验在创建结果目录之前执行。正式 CLI 不接受无摘要旧缓存，需重新推理生成，不能通过直接给旧文件补摘要来视为已经验证。

修复后 17 项测试通过；真实缓存 CLI 回放的 summary 和三个 CSV 与首次运行逐字节一致，原始缓存文件 SHA-256 未改变；10,000 次配对 bootstrap 复算结果一致。详见[修复验证记录](../../../outputs/experiments/baseline/runs/validation-baselines-20261114-202251-733905/cache-fix-verification.json)及[代码和结果审查](review.md)。
