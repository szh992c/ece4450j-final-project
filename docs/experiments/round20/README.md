# 第二十轮轻量 early-exit

按固定协议比较完整 SURE、普通早退、蒸馏早退、普通门控和蒸馏门控。复用第十六轮 seed 142、242 冻结权重，只新增两个 2,570 参数 layer3 出口；门控在第十八轮干净 Fit 上拟合，干净 Holdout 的早退率统一冻结为 30%。[固定协议](plan.md)

**预设保留门槛未通过。** E 的质量略低于普通早退，真实条件计时也没有变快：E−B 的受扰 AUROC 差为 −0.00388（95% 区间 [−0.00535, −0.00237]），risk@90 差为 +0.097 pp（区间 [+0.063, +0.139] pp）；E−A 的受扰 AUROC 差为 −0.01592（区间 [−0.01854, −0.01338]），risk@90 差为 +0.116 pp（区间 [+0.079, +0.162] pp）。两个 seed 的 batch 1 平均时延分别劣化 23.50% 和 35.49%。完整主表、路由、门控诊断和计时见[结果](results.md)。运行登记保存 v14 和 v16 两个完整 manifest 阶段；v2–v13、v15 的未完成迭代留本地作为调试证据，[凭证](registration.json)记录新增范围。

在项目根目录执行。正式入口先做冻结主干和路由冒烟，再拟合出口、门控，冻结阈值，评价 13 个视图并生成报告。

~~~powershell
conda activate ece4450j
python -m unittest discover -s tests -p test_early_exit_light_round20.py
python -m scripts.run_early_exit_light_round20 --run-name pilot-20261201-light-exit-v16
~~~

本地产物位于 `outputs/experiments/round20/runs/pilot-20261201-light-exit-v16/`。固定 ID、出口和门控参数、逐图预测、接受集合、独立审计、配对区间和逐请求计时均保存在该目录；文档目录保存一页结果、指标表、高置信错误表、区间摘要和三张图。历史 CIFAR-10-C 只作锁定后的配对诊断。

