# 第十四轮交付核验

本目录保存完整接续结束后的实际测试、依赖检查、源码摘要及归档凭证小型副本。每份副本逐字节绑定本地产物；完整权重、预测、抽样与计时请求留在本地。

[交付审计](delivery-audit.json) · [接续摘要](continuation-summary.json) · [固定接续配置](continuation-config.json) · [归档审计](archive-audit.json)

实际完整测试为 254 项通过，见[原测试输出](test-output.txt)与[命令凭证](final-tests-command.json)。[依赖输出](pip-check-output.txt)与[依赖命令](final-dependencies-command.json)保存实际运行记录。

[正式源码摘要](execution-source-sha256.json)与[快照命令](final-source-snapshot-command.json)绑定用于正式运行的源码、测试、固定计划和依赖。曲线导出另由 [plot-binding.json](../curves/plot-binding.json) 绑定。

公开曲线摘要的 8,866 行均从十份原始曲线独立复算均值、样本标准差与实际接受数量；未执行新推理或 bootstrap。

[原始数值复核](raw-numerical-crosscheck.json)从 logits／标签和 JSON Scaler／LR 参数重建 MSP、C25-A/B、完整 R1-A/B 的分数、路由、整数错误数、接受集合、四组比较与区间，另核对两域 A/B 成本比例与门槛；[复算源码](raw-numerical-crosscheck-source.py)保留实际运行字节。

[完整连通组边界](combined-retained-boundaries.json)核对七个保留集合的全部 21 对组交集，均为零。[seed344 同设置恢复](observed-recovery-344.json)与[seed544 原始长 epoch 记录](observed-training-duration-544.json)完整保留；[后续训练睡眠证据](windows-training-sleep-evidence.json)确认seed544第186 epoch跨越约4,580.26秒睡眠，原epoch用时约4,592.08秒。训练轨迹时间包含该暂停，不能作为纯计算时间。

[成本异常记录](observed-cost-duration.json)保存 CINIC 首组完整 R1-A 一条约 22,303.5 秒单图请求。原始均值、节省比例与正式区间均包含该请求。[后续Windows睡眠证据](windows-sleep-evidence.json)确认同期睡眠22,303.757367秒，与该请求仅差约0.22秒。STL另有46.37秒请求，原因仍未知；数值审计通过仅确认计算一致，两域原始平均节省均须结合[共同去块点数](../cost-events/README.md)解释。

[逐文件绑定](publication-binding.json) · [结果](../results.md) · [复核](../review.md) · [归档与恢复](../archives.md)
