# 第十三轮实验索引

[全部实验](../README.md) · [固定计划](plan.md) · [结果与数据表](results.md) · [复核](review.md)

本轮已封存为quality_and_cost_passed。开发固定选择25%档位，valid65,904原图的主版M相对MSP下降0.598510pp，95%区间［−0.684452，−0.519539］pp；与完整R1的质量容忍及44复验通过。三池单图均值相对完整R1节省38.04%／34.63%／29.65%，成本和决定独立重建通过。新增训练及LR拟合为0。

| 实体 | 状态 | 入口 |
| --- | --- | --- |
| conditional-auxiliary-20261120 | 完成；质量及三池成本通过 | [运行摘要](../../../outputs/experiments/round13/runs/conditional-auxiliary-20261120/summary.json) |
| develop-20261120 | 来源、特征、路由与质量独立复算通过 | [审计](../../../outputs/experiments/round13/audits/develop-20261120/audit.json) |
| confirm-20261120 | 来源、路由、质量及2,000次bootstrap重建通过；凭证发布曾失败后同字节恢复 | [审计](../../../outputs/experiments/round13/audits/confirm-20261120/audit.json) |
| continuation-verification-20261120 | 完整测试／依赖、失败与恢复日志保留 | [237测试复测](../../../outputs/experiments/round13/audits/continuation-verification-20261120/complete-tests-workspace-temp-command.json) |
| post-timing-engineering-20261120 | 标准轴发现已修复；原计时源码快照及隔离规格轴失败保留 | [审查范围与发现](../../../outputs/experiments/round13/history/post-timing-engineering-20261120/review-findings.json) |
| cost-20261120 | 250,560请求、六进程、三池bootstrap和不计时决定重放通过 | [成本审计](../../../outputs/experiments/round13/audits/cost-20261120/audit.json) |
| final-20261120 | 图表与质量／成本CSV | [分析](../../../outputs/experiments/round13/analysis/final-20261120/analysis.json) |
| risk-cost-readable-20261121 | 三池分面避免原图标签重叠，科学数据一致 | [图表绑定](../../../outputs/experiments/round13/analysis/risk-cost-readable-20261121/figure-verification.json) |
| delivery-final-20261121 | 243测试、161登记、历史摘要及1,575来源解析链接通过 | [交付核验](../../../outputs/experiments/round13/audits/delivery-final-20261121/delivery-verification.json) |

当前源码修订、副本和原prepare／评分字节均保留；不重开已完成评分阶段，不根据valid或成本选择其他档位。旧Demo、课程包与ZIP沿用原版本。第十二轮test与本轮train／valid的数据范围不同，跨分区绝对风险不作为方法增益。
