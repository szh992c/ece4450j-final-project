# RM-Clean MVP 与 Feature Norm 消融

日期：2026-11-14。按用户确认的 1A／2A，完成四特征 RM-Clean 和去掉 Feature Norm 的三特征 RM-NoNorm；后续增强以轻、中度为主。本次没有训练 RM-Augmented，也没有访问最终测试集或 CIFAR-10-C。

**结论：现有信号可以支撑一个可运行的 MVP，但相对 Margin 的排序收益较小；Feature Norm 在本次干净数据上没有带来增益。更明显的问题是特征信息重叠，而不是输入矩阵稀疏。**

## 训练和数据

- 冻结 ResNet-18 第 194 轮 checkpoint，与此前基线相同。
- 使用已验证的 6,000 条 Reliability Train：5,704 条正确、296 条错误；正确性标签为 `correct=1/0`。
- StandardScaler 仅拟合这 6,000 条记录。四特征模型使用全部列，三特征模型使用同一转换结果的前三列。
- 两模型均使用 `C=1`、L2 正则、`lbfgs`、`class_weight=None`、每条记录权重 1；`max_iter=2000`、`tol=1e-8`，分别在 22／19 次优化迭代后收敛。
- 当前 scikit-learn 为 1.9.1，使用 `l1_ratio=0` 表示 L2，避免已弃用的 `penalty` 参数。未根据 Validation 结果搜索超参数。
- 补齐 4,000 张 Validation 的 512 维 FC 前向量及 Feature Norm；重新提取的 logits 与原基线逐元素一致，分类器参数／BatchNorm 状态不变。

## Validation 结果

所有方法共用 4,000 张图片和相同分类器预测：3,820 正确、180 错误，分类准确率仍为 95.50%。

| 方法 | Error AUROC ↑ | AURC ↓ | ECE（15 箱）↓ | 保留 90% 时的错误数 |
| --- | ---: | ---: | ---: | ---: |
| MSP | 0.926354 | 0.006473 | 2.3124% | 42 |
| Margin | 0.930876 | 0.005704 | — | 42 |
| DOCTOR-α | 0.926796 | 0.006454 | — | 42 |
| Entropy | 0.926526 | 0.006532 | — | 41 |
| RM-Clean（四特征） | 0.932187 | 0.005655 | 1.1417% | 42 |
| RM-NoNorm（三特征） | 0.932260 | 0.005646 | 1.1493% | 42 |

Margin、DOCTOR 与 Entropy 的原始分数不直接解释为概率，因此未计算 ECE。AURC 为 0–1 风险与覆盖率的离散积分，没有乘以 100 或 1,000。

四特征 RM 相对 MSP：AUROC 增加 **0.005833（0.583 个百分点）**，AURC 相对下降 **12.63%**，ECE 相对下降 **50.63%**。相对更强的 Margin：AUROC 只增加 **0.001312（0.131 个百分点）**，AURC 相对下降 **0.86%**。

在默认 90% 保留率处，两个 RM 与 MSP／Margin 都保留 3,600 张，其中 42 张错误，保留集准确率 98.83%。因此，当前尚未观察到这个运行点上的净错误减少。Entropy 在该点少一个错误，但其总体 AUROC／AURC 更差；不能只凭单个点选择胜者。

图表：[Risk-Coverage PNG](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/risk-coverage.png)、[SVG](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/risk-coverage.svg)。

## 差异的不确定性

使用 10,000 次配对 bootstrap，固定种子 `20261114`，在每个真实类别内有放回抽取 400 个原图 ID，各方法共用相同抽样。处理重复图片和异标签同分；AURC 与既有右端点积分和同分期望规则一致。

| 比较（前者减后者） | AUROC 差值及 95% 区间 | AURC 差值及 95% 区间 |
| --- | --- | --- |
| 四特征 RM − MSP | +0.005833 [0.002190, 0.010164] | −0.000818 [−0.001685, −0.000175] |
| 四特征 RM − Margin | +0.001312 [0.000177, 0.002512] | −0.000049 [−0.000104, +0.000003] |
| 四特征 RM − 三特征 RM | −0.000073 [−0.000153, −0.000007] | +0.000009 [+0.000001, +0.000021] |

当前开发集支持 RM 相对 MSP 的改善；相对 Margin，AUROC 的改善很小，AURC 差值区间仍包含 0。加入 Feature Norm 没有帮助，其微小劣化也不应夸大为普遍结论。

这些区间仅反映固定已拟合模型在当前 Validation 上的样本波动，没有覆盖训练数据重采样、换随机划分、最佳 checkpoint 选择或多重比较的影响。Validation 已用于选择分类器，因此这仍是开发期结果，不能替代最终测试。

## 当前信号是否太稀疏

**数据没有缺失或零方差列，四列非零比例均为 100%，标准化矩阵秩为 4，条件数约 10.63。** 从数据表示上看不是稀疏矩阵。296 个错误样本已经让这个只有四个权重和一个偏置的 LR 收敛，并在 Validation 上获得一定收益；但这不能证明样本量对所有用途都足够。

更明显的限制是冗余：

- MSP 与 Entropy 的 Spearman 相关为 **−0.999785**，几乎是同一排序的正反两面。
- MSP 与 Margin 的 Spearman 相关为 **0.957779**。
- Feature Norm 与 Margin 的 Spearman 相关为 **0.765189**；在四特征联合模型中，Norm 的标准化系数仅 **0.003097**，Margin 为 **1.556288**。
- 消融结果与此一致：去掉 Norm 后，AUROC／AURC没有下降，反而略好。

相关特征的回归系数不是因果重要性，结论主要依据消融。此前 Norm 在正确／错误样本中的中位数不同，并不等于它在已有三特征之外提供了额外信息。

训练集 RM-Clean AUROC 为 0.938817，Validation 为 0.932187，未出现很大的差距；仍需独立测试或训练重采样才能更充分判断稳定性。

另一个提醒：恒定输出训练正确率 0.950667 的模型，在 Validation 上 ECE 只有 0.4333%，但 AUROC 为 0.5、AURC 为 0.045，完全不能区分错误。因此 ECE 降低不能单独证明可靠性模型有用。

工程判断：保留当前简单 LR 作为基准，先按已确认的轻／中度增强方案做后续对照；若需要扩展信号，应寻找互补信息，而不是单纯增加几个与置信度高度相关的数值或先换复杂网络。本次未据此更改主模型或追加新特征。

## 产物与复现

最终运行目录：`outputs/rm-clean-mvp-20261114-212830-479925/`，保留 45 条带时间戳的过程事件。

- [models.joblib](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/models.joblib)：共享 scaler 和两个训练好的 LR。
- [models.json](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/models.json)：可独立重建的均值、缩放系数、权重、偏置、列选择与训练设置。
- [validation.csv](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/validation.csv)：逐图四特征、六种错误分数及开发阈值下的接受决定。
- `validation-features.npz`、`validation-array-hashes.json`：Validation 原图 ID、logits、512 维向量、四特征和正确性标签及数组摘要。
- [metrics.csv](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/metrics.csv)、`training-metrics.csv`、[comparisons.json](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/comparisons.json)、`bootstrap-draws.npz`：指标、配对区间与原始重采样结果。
- [signal-diagnostics.json](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/signal-diagnostics.json)：非零比例、相关矩阵、秩和常数分数对照。
- `development-thresholds.json`：MSP 0.974579、RM-Clean 0.854758、RM-NoNorm 0.854845；均为开发阈值，尚未作为最终测试协议冻结。
- [trajectory.jsonl](../../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/trajectory.jsonl)、`config.json`、`manifest.json`、`summary.json`：执行轨迹、配置、文件摘要及完成记录。

从项目根目录、`ece4450j` 环境运行：

```powershell
python -m src.train_reliability --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --validation-cache outputs/validation-baselines-20261114-202251-733905/predictions.npz --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda --bootstrap 10000
```

使用模型预测时，只需四特征，不需要真实标签：

```python
import joblib
import numpy as np
from src.reliability_model import predict_reliability

run = 'outputs/rm-clean-mvp-20261114-212830-479925'
bundle = joblib.load(f'{run}/models.joblib')
with np.load(f'{run}/validation-features.npz', allow_pickle=False) as records:
    scores = predict_reliability(bundle, records['features'][:3])
print(scores)  # 每个模型对这三条预测给出的估计正确概率
```

## 验证

28 项单元／回归测试通过；规范轴与规格轴审查通过。独立展开样本校验覆盖 360 组同分／重复／零计数情形，bootstrap 指标最大差异低于 `1e-15`；真实 bootstrap 抽查差异低于 `1.6e-14`。joblib 重载分数逐元素一致，实际 JSON 参数独立重建一致，逐图 CSV 与模型输出一致，文件和数组摘要全部通过。

审查发现并修复了“常量特征使诊断报错”的边界问题，现在以 null 和原因表示未定义相关性／条件数。修复前后真实数据的模型、分数、指标及所有 bootstrap 抽样结果完全一致，未更改训练超参数或选择更好的结果。
