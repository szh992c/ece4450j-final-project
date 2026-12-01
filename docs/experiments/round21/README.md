# 第二十一轮蒸馏出口 C40 质量与时延

按固定协议复用第二十轮 seed 142、242 的冻结 SURE 和蒸馏出口，只把干净 Holdout 冻结的早退阈值从 30% 提高到 40%，新增训练为零。对照完整 SURE（A）、既有 C30 和新阈值 C40，评价干净 Holdout、第十七轮受扰开发视图和第十八轮 2,000 张固定原图的 12 个历史 CIFAR-10-C 条件。[固定协议](plan.md)

**预设保留门槛未通过。** 四项质量检查都通过：C40 的干净准确率平均不降，两个 seed 的受扰 risk@90 分别只增加 0.023 和 0.032 pp，MSP≥0.95 错误事件数均低于 A；但受扰 AUROC 退化，batch 1 实测分别比 A 慢 9.53% 和 13.48%。原因是受扰数据的自然早退率只有 26.48%／27.11%，而开发集回放估计达到 10% 单图节省需要约 63.37%–64.86% 的早退率；路由开销超过浅层节省。完整主表、配对区间和统一输出合同计时见[结果](results.md)。

在项目根目录执行。原始入口会重新冻结 C40 阈值、执行冒烟、评价 13 个视图并计时；若运行目录已存在，第二条命令只从保存的缓存、预测和计时重建报告。

~~~powershell
conda activate ece4450j
python -m unittest discover -s tests -p test_early_exit_round21.py
python -m scripts.run_early_exit_round21 --run-name pilot-20261201-c40-latency-v7 --device cuda
python -m scripts.run_early_exit_round21 --recover pilot-20261201-c40-latency-v7 --device cuda
~~~

本地产物位于 `outputs/experiments/round21/runs/pilot-20261201-c40-latency-v7/`。固定 ID、阈值、逐图预测、独立质量审计、配对区间、逐请求计时和执行源码快照保存在该目录；文档目录保存一页结果、指标表、区间摘要和[登记凭证](registration.json)。CIFAR-10-C 只作锁定后的历史配对诊断。v1–v6 未完成迭代保留在本地作为调试证据，不计入登记。
