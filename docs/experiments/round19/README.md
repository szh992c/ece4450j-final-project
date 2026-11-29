# 第十九轮 SURE 高置信错误预实验

按固定协议比较原 SURE、去 CRL、面向 90% 覆盖率的排序、可微选择风险与联合选择头。高置信错误使用分类 MSP ≥0.95 和 ≥0.99 两档计数，分别报告高置信覆盖比例、高置信集合内错误率及固定 90% 覆盖率仍会放行的错误数。[固定协议](plan.md)

**扩展门槛未通过。** 两种子平均下，可微选择风险的受扰 AUROC 升到 0.88117，但 risk@90 从 15.437% 升到 15.651%；覆盖率排序降低高置信错误，却使 risk@90 升高 1.908 个百分点并损失干净准确率；联合选择头的风险头排序严重退化。完整主表、区间、图和案例见[结果](results.md)。运行登记保存 15 个完成阶段，[凭证](registration.json)记录既有 754 行保留、新增 15 行。

在项目根目录执行。原 SURE 复用第十七轮权重，另外四组各训练两个种子。

~~~powershell
conda activate ece4450j
python -m unittest discover -s tests -p test_sure_round19.py
python -m scripts.run_sure_round19 --run-name pilot-20261129
~~~

入口依次进行真实 CIFAR 冒烟、原权重重放、训练、冻结评价与报告。已有完成阶段核验后复用。每五轮保存训练 checkpoint，已有同配置 checkpoint 的中断阶段可以用相同命令接续。可用 `--mode preflight` 单独执行冒烟和基线检查，`--mode evaluate` 读取完成矩阵生成评价。

本地产物位于 `outputs/experiments/round19/runs/pilot-20261129/`。训练记录在 `training/`，完成后 `evaluation/` 保存逐图预测、两张图、逐条件高置信错误、2,000 次重抽样区间和配对案例。
