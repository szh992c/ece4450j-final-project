# b3-ensemble 实验索引

[全部实验](../README.md) · [计划](plan.md) · [结果](results.md) · [复核](review.md)

[固定答案评分对照](score-variants/results.md)：排除主模型自身评分后，三个主模型平均受扰 risk@90 上升 0.0861 pp，95% 配对区间 [+0.0153, +0.1962] pp；高置信错误拦截增加，但全部错误新放行更多，预设保留条件未通过。

[成员数扩展](member-scaling.md)固定每个成员的分类答案，比较一、二、三名成员评分。受扰 risk@90 的三成员相对两成员增量为 −0.2001 pp，95% 区间 [−0.2358, −0.1648] pp；第三名成员把高置信错误拦截从两成员均值提高到 576–599 量级，收益集中在至少一名成员存在分歧的错误上。

原时间戳名、冻结来源和失败状态保留。旧逻辑路径＋预期SHA-256由统一解析器校验，当前位置见下表。

| 运行 | 状态 | 当前实体 |
| --- | --- | --- |
| b3-member-43-20261117 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/member-43/summary.json) |
| b3-member-44-20261117 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/member-44/summary.json) |
| b3-ensemble-evaluation-v3-20261117 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/evaluation-v3/summary.json) |
| b3-ensemble-audit-verified-v2-20261117 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/audit-verified-v2/audit.json) |
| b3-analysis-v3-20261117 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/analysis/b3-analysis-20261117-v3/summary.json) |
| b3-fixed-answer-20261201-v5 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/analysis/b3-fixed-answer-20261201-v5/summary.json) |
| b3-member-scaling-20261201-v1 | 报告采用；已完成 | [入口](../../../outputs/experiments/b3-ensemble/analysis/b3-member-scaling-20261201-v1/summary.json) |
| b3-member-scaling-历史迭代 | 证据保留；v7 评分迭代与旧配色图已完成 | [v7](../../../outputs/experiments/b3-ensemble/history/b3-member-scaling-20261201-partial-v7/summary.json)、[旧图](../../../outputs/experiments/b3-ensemble/history/b3-member-scaling-20261201-v1-same-color-figure/summary.json) |
| course-delivery-20261117 | 报告采用；一页英文Proposal与两人署名成品完成；实质贡献、排练与平台提交待补 | [入口](../../../outputs/course-delivery-20261117/review/delivery-audit.json) |
| b3-package-replay-candidate-20261118 | 验证保留；已完成 | [入口](../../../outputs/_archive/course-builds/20261118-evening/review/package-replay-candidate-20261118.json) |
| b3-final-packages-20261118 | 历史交付快照；完成状态见关联记录 | [入口](../../../outputs/_archive/course-packages/20261118-1632/package-summary.json) |
| b3-package-replay-final-20261118 | 交付验证；完成状态见关联记录 | [入口](../../../outputs/_archive/course-builds/20261118-evening/review/package-replay-audit.json) |
| b3-ensemble-evaluation-v2-20261117 | 历史归档；已完成，严格重推失败后替换 | [入口](../../../outputs/experiments/b3-ensemble/history/b3-ensemble-evaluation-20261117-v2/summary.json) |
| b3-ensemble-audit-verified-20261117 | 历史归档；已完成，被v2审计替代 | [入口](../../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-unbound/audit.json) |
| b3-ensemble-audit-final-20261117 | 失败归档；失败，未形成完成manifest | [入口](../../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-layout/trajectory.jsonl) |
| b3-ensemble-evaluation-v1-20261117 | 历史归档；已完成，数值等价检查失败后替换 | [入口](../../../outputs/experiments/b3-ensemble/history/b3-ensemble-evaluation-20261117-v1/summary.json) |
| b3-analysis-20261117 | 历史归档；已完成，后续v3替代 | [入口](../../../outputs/experiments/b3-ensemble/history/b3-analysis-20261117/summary.json) |
| b3-analysis-20261117-v2 | 历史归档；已完成，后续v3替代 | [入口](../../../outputs/experiments/b3-ensemble/history/b3-analysis-20261117-v2/summary.json) |
| b3-ensemble-audit-20261117-first | 失败归档；失败，未形成完成manifest | [入口](../../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-first/trajectory.jsonl) |
| b3-ensemble-audit-20261117-preprocessing | 失败归档；失败，未形成完成manifest | [入口](../../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-preprocessing/trajectory.jsonl) |
| b3-slides-20261117-runtime-config | 失败归档；构建失败，后续独立构建替代 | [入口](../../../outputs/_archive/failed/b3-slides-20261117-runtime-config/content.json) |
