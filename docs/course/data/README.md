# 仓库内结果表与来源

本目录保存当前课程材料使用的小型CSV表和JSON汇总。历史实验副本从已完成实验逐字节复制，未重跑模型、训练或bootstrap，其原路径、大小和SHA-256见[资产清单](asset-manifest.json)。新增的课程附录核验记录另列下表；原逐图预测、模型、训练状态和抽样缓存保留本地。

| 文件 | 内容 |
| --- | --- |
| [original-metrics.csv](original-metrics.csv) | 两个原正式实验的逐条件、逐方法指标 |
| [ensemble-metrics.csv](ensemble-metrics.csv) | 三模型历史对照的逐条件、逐方法指标 |
| [ensemble-summary.json](ensemble-summary.json) | 三模型对照的汇总、比较区间和成本摘要 |
| [ensemble-cost.json](ensemble-cost.json) | 原评估保存的成本测量与统计口径 |
| [ensemble-audit.json](ensemble-audit.json) | 已完成模型审计的副本，绑定原评估来源 |
| [eda.json](eda.json) | 训练划分、错误比例和特征统计 |
| [cases.csv](cases.csv) | 三张原图在四种视图下的描述性案例 |
| [delivery-audit.json](delivery-audit.json) | 本次英文与署名更新后的材料检查摘要，完整日志保留本地 |
| [analysis-audit.json](analysis-audit.json) | 已完成EDA及案例来源检查的记录副本 |
| [demo-cpu-audit.json](demo-cpu-audit.json) | 原CPU Demo检查，保留严格概率一致性未通过的历史结果 |
| [results-explained.json](results-explained.json) | 本次从保存预测独立复算的结果、保留比例曲线及原配对区间 |
| [results-explained-manifest.json](results-explained-manifest.json) | 两张新解释图与复算数据的来源摘要 |
| [cifar10n-appendix-verification.json](cifar10n-appendix-verification.json) | Round 29 课程附录核验：19 页 PPT 原生渲染、16 页像素一致、A8 可编辑表及 12 页报告；统计由提交检查独立复算，未重跑模型 |
| [cifar10c-overview-evidence.json](cifar10c-overview-evidence.json) | 当前第 2／8 页和 A9 的官方图片像素、8 类扰动／3 档强度、两例标签与预测来源；旧记录概率的小幅差异保留，一位小数展示一致 |
| [cifar10c-overview-verification.json](cifar10c-overview-verification.json) | 前一版 20 页课件与隐藏状态、16 页像素一致、13 张数据图片来源及讲稿备注核验 |
| [rq-cifar-transition-verification.json](rq-cifar-transition-verification.json) | 当前第 2 页 RQ → CIFAR-10 训练／干净 Val 选模和标定 → CIFAR-10-C 仅测试的核验记录，以及其余 19 页一致性 |

三模型对照使用此前已查看的测试数据，不构成新的独立确认。仓库没有完整冻结缓存，独立回放保存结果需另取得复现包。JSON中的本机路径保留原记录含义，不能直接作为其他机器上的可用路径。
