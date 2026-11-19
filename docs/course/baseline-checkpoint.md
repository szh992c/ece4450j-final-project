# Baseline Checkpoint

课程：ECE4450J。整理日期：2026-11-15；署名更新：2026-11-18。团队：Duo Lin（524370910195）、Ziheng Shao（524370910255）。

2026-11-17补充：两个新增ensemble模型各200轮已完成，Validation最佳准确率为95.475%／95.375%，按同一原图划分选轮。该新增比较及其历史测试结果另列于最终报告，不回写本开发checkpoint原始表格。当前风险是实质个人贡献证据、人工核验及排练尚待补齐；团队署名已于2026-11-18填写。

这是对已保存开发阶段 checkpoint 的恢复性整理。下列结果仅来自 Classifier Train、Reliability Train 和 Validation；开发 checkpoint 先于首次最终测试，本材料不以最终测试结果替代阶段验证。

## 已完成的可运行系统

- CIFAR-10 训练集按 seed 42 分层划分为 40,000／6,000／4,000 张，索引完整保存且互斥。
- CIFAR 适配 ResNet-18 从头训练 200 轮，Validation 选择第 194 轮 checkpoint，重载后指标一致。
- 冻结后输出十类 logits、512 维 FC 前池化向量及四个原始特征；evaluation mode、禁用梯度，参数和 BatchNorm 统计量不变。
- RM-Clean 和去 Norm 消融已训练、收敛、保存并完成验证；没有在 Validation 或测试数据上拟合 scaler。

Classifier Validation Accuracy 为 **95.50%（3,820 正确、180 错误）**。Reliability Train 上有 **5,704 正确、296 错误**，Accuracy 为 95.0667%；二者来自不同原图，不应混为同一指标。

## Validation 对照结果

| 方法 | Error AUROC ↑ | AURC ↓ | ECE ↓ |
| --- | ---: | ---: | ---: |
| MSP | 0.926354 | 0.006473 | 2.3124% |
| Margin | 0.930876 | 0.005704 | — |
| DOCTOR-α | 0.926796 | 0.006454 | — |
| Entropy | 0.926526 | 0.006532 | — |
| RM-Clean | 0.932187 | 0.005655 | 1.1417% |
| RM-NoNorm | 0.932260 | 0.005646 | 1.1493% |

RM-Clean 相对 MSP 有小幅 AUROC 改善，相对 Margin 的改善更小；在 90% coverage 处，MSP、Margin 和两个 RM 都留下 42 个错误。去 Norm 没有损失排序表现，提示 Norm 在已有三特征之外的互补信息有限。这些结果仍属于开发期，不能替代独立测试。

两个 LR 共用仅在 6,000 条干净训练特征上拟合的 StandardScaler，C=1、L2、lbfgs、class_weight=None、max_iter=2000、tol=1e-8；每条训练记录权重 1。四／三特征模型分别在 22／19 次迭代后收敛。

## 证据、演示与后续

分类器权重为 `outputs/train-20261114-154340-749171/best.pt`；干净 RM 为 `outputs/rm-clean-mvp-20261114-212830-479925/models.joblib`。原图索引、十类 logits、原始池化向量、特征、逐图分数和阈值均有缓存与摘要。

阶段入口：

```powershell
python -m src.evaluate_baselines --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda
python -m src.train_reliability --train-cache outputs/reliability-train-20261114-204959-216744/features.npz --validation-cache outputs/validation-baselines-20261114-202251-733905/predictions.npz --checkpoint outputs/train-20261114-154340-749171/best.pt --device cuda --bootstrap 10000
```

阶段后续工作是按同原图权重控制进行 RM-Augmented 对照、冻结协议并完成独立测试。当前这些后续步骤已执行，其结果单列于最终报告，未用于回写本 checkpoint 的开发结果或选择更好的阶段模型。

阶段来源：`docs/classifier-training.md`、`docs/validation-baselines.md`、`docs/reliability-train-data.md`、`docs/rm-clean-mvp.md`。数据和大体积模型依项目约定保存在本地，完整复现入口见 README。
