# Round 29 按数据集冻结与测试的补充协议

2026-12-12，用户在 CIFAR-10N 六组 200 轮训练全部完成后明确要求“先不管 animal 了，先把已经训练完成的模型根据要求评测一下”。据此先将 CIFAR 作为完整独立批次冻结并统一测试；Animal-10N 六次训练仍待完成。本补充修订[原协议](plan.md)中两个数据集全部完成后才能测试的执行顺序，保留原训练、数据、损失、选模和统计规则。原冻结协议文件、训练绑定源码和模型记录保留原始摘要。

- 固定 CIFAR-10N Worst，CE、SURE、SURE-APR × 种子 142、242，共六模型；全部 200 轮、batch 128。禁止根据测试结果重选 checkpoint、修改配方、追加或剔除种子。
- 核验六组完成状态、连续 200 轮、最高带噪 Validation 准确率的最早选择、模型／配置／恢复／曲线摘要、原训练源码、数据与 batch 冻结摘要；同种子主干、划分、batch 和每轮样本顺序一致。
- 测试前重载六份最佳 checkpoint，在带噪 Validation 上重放；准确率完全一致、损失绝对差不超过 1e-6 后才执行任何测试前向。重放不改变选模。
- 测试范围为官方 CIFAR-10 全部 10,000 张图片与标签，逐项核对落盘图像和标签与 torchvision 官方原始文件。仅归一化，不使用测试增强或 APR；单模型单次前向分类。
- 保存稳定原图 ID、官方标签与预测；重新读 CSV 复算正确数／总数、每类准确率与混淆矩阵。保存配置、checkpoint、预测摘要及训练成本与曲线。
- 两种子均值、样本标准差 ddof=1；SURE-APR−SURE 按种子配对，单位 pp，t 95% 区间 df=1。区间跨零写明证据不足；不外推到 Animal、图像受扰或其他标签噪声版本，不量化噪声造成的性能损失。

## 独立入口与产物

```powershell
D:/Users/ld/anaconda3/envs/ece4450j/python.exe -u -m scripts.rounds.round29.evaluate_dataset all --dataset cifar10n --output outputs/experiments/round29/run-v5-speed
```

新增[评测模块](../../../src/round29_dataset_evaluation.py)与[入口](../../../scripts/rounds/round29/evaluate_dataset.py)，复用原模型、预测、指标与统计组件。原 `run_noise_round29 evaluate/report` 仍要求完整 12 组。

`evaluation/cifar10n-six-models/` 保存独立冻结、验证重放、官方测试对齐、逐模型 CSV 与指标；`report/cifar10n-six-models/` 保存主表、逐种子／每类 CSV、混淆矩阵、训练曲线和评测产物摘要。原训练 summary 的 `test_evaluated=false` 保留为训练完成时的历史字段，实际测试状态由独立 evaluation 和报告记录。

本批次测试完成不代表整个 Round 29 完成。后续 Animal 应沿用预定配方；本次 CIFAR 测试结果不用于调整其训练。Round 27 新消融是独立开发实验，已曝光的历史和原“盲测”条件不再作为未曝光验证。
