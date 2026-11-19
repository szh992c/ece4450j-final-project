# RM-Augmented 开发阶段结果

日期：2026-11-14。续接时核验了此前已完成的增强训练运行 `outputs/rm-augmented-20261114-230651-475966/`；没有重复训练或覆盖原产物。

每张 Reliability Train 原图包含一条干净记录和一条固定种子的增强记录，共 12,000 条；每条权重 0.5，每张原图总权重 1，总权重 6,000。共享 scaler 沿用 RM-Clean 的 6,000 条干净训练特征拟合结果，两个主 RM 共用 `C=1`、L2、lbfgs、无类别平衡、`max_iter=2000`、`tol=1e-8`。

Gaussian Noise、Gaussian Blur、Brightness 的范围分别为 sigma 0.02–0.06、sigma 0.4–0.9（kernel 5）、factor 0.7–1.3；输入与裁剪范围均为 [0,1]，之后按固定分类器预处理映射到 [-1,1]。训练种子为 20261114，Validation 增强种子为 20261115。范围是在训练图片上检查的，未使用最终测试图片。

冻结分类器重新预测每条增强图片并生成其正确性标签：干净训练有 296 个错误，增强训练有 971 个错误；合计 1,267 条错误记录，记录错误率 10.5583%。RM-Augmented／RM-Augmented-NoNorm 均在 22／19 次迭代后收敛。干净 Validation 仍有 180 个错误，模拟增强 Validation 有 642 个错误。

| 方法 | 干净 Validation AUROC ↑ | 模拟增强 Validation AUROC ↑ | 干净 AURC ↓ | 模拟增强 AURC ↓ |
| --- | ---: | ---: | ---: | ---: |
| Margin | 0.930876 | 0.889594 | 0.005704 | 0.034848 |
| RM-Clean | 0.932187 | 0.891792 | 0.005655 | 0.034521 |
| RM-Augmented | 0.928554 | 0.892060 | 0.006226 | 0.034834 |
| RM-NoNorm | 0.932260 | 0.891771 | 0.005646 | 0.034522 |
| RM-Augmented-NoNorm | 0.932436 | 0.892405 | 0.005639 | 0.034428 |

四特征增强的干净 AUROC 下降 0.003633，模拟增强 AUROC 只增加 0.000267；后者 95% 配对区间 [−0.001317, +0.001851] 包含 0。去 Norm 后恢复干净排序，详细的特征、分组、阈值和训练量分析见 [瓶颈诊断](../diagnostics/reliability-bottlenecks.md)。这仍是开发结果；RQ2 要依据冻结后 12 个 CIFAR-10-C 条件的宏平均差值回答。

产物包括 `models.joblib`、可独立重建的 `models.json`、逐图增强参数与像素摘要、原始 logits／512 维池化向量／四特征、两个 Validation 条件的逐图分数与 RC CSV、开发阈值、配对区间及 84 条执行事件。核验了 manifest、全部输入摘要、保存分数／指标的复算和 Validation 阈值，模型与数据划分未改变。

```powershell
python -m src.train_augmented --clean-run outputs/rm-clean-mvp-20261114-212830-479925 --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --checkpoint outputs/train-20261114-154340-749171/best.pt --design outputs/augmentation-design-20261114-225435 --bootstrap 2000
```

增强设计目录需要 `settings.json` 和训练图片的 `visual-check.json`。默认输出到新的时间戳目录，拒绝覆盖已有运行。

官方 CIFAR-10-C 中预定的四种干扰 × severity 1／3／5 已下载，另有标签文件，共 13 个文件。当前采用官方未压缩 tar 的 HTTP Range 下载，检查了响应区间、长度与本地 SHA-256；`data/cifar10-c/source.json` 保存来源和原始偏移。**没有下载整个归档，因此没有验证发布的整包 MD5。** 下载完成不等于已经运行最终测试。
