# Round 29 标签噪声测评

[固定协议](plan.md) · [运行与代码](../../../scripts/rounds/round29/README.md) · [实施与验证状态](verification.md) · [速度优化与两种子续训](speed-optimization.md)

现按用户修订保留 142、242。CIFAR 六组 200 轮训练及官方测试已完成，按用户要求采用[按数据集冻结与测试的补充协议](dataset-evaluation-amendment.md)；[CIFAR 结果](cifar10n-results.md)均来自本轮模型的官方 10,000 图逐图复算。Animal 仍缺官方数据，完整 12 次实验尚未完成。历史 Round 27／28 结果不填充本轮表格。

输出保存在 `outputs/experiments/round29/`，可通过 `--output` 设置独立新目录。`prepared/` 存数据、标签、稳定 ID、分组、划分和来源摘要；`smoke/` 存短程检查与 batch 冻结；`training/` 存配置、完整恢复 checkpoint、最佳 checkpoint 和曲线；`evaluation/` 存 12 模型冻结清单、逐图 CSV、准确率／每类／混淆矩阵复算；`report/` 存两张主表、逐种子统计、配对区间、训练曲线和交付件摘要。速度修订在独立目录续训并保存迁移记录；旧源码和 342 产物保留。大数据与 checkpoint 沿用项目忽略规则，不纳入 Git。
