# shared 实验索引

[全部实验](../README.md) · [计划](plan.md) · [结果](results.md) · [复核](review.md)

原时间戳名、冻结来源和失败状态保留。旧逻辑路径＋预期SHA-256由统一解析器校验，当前位置见下表。

2026-11-21新增[方法盘点、重复实验与数据泄露审计](data-leakage-audit-20261121.md)：74,000张原图／当前CINIC完整来源、训练范围、门控与历史结果敏感性复算。近重复及旧比较模型训练重叠已发现，不能概括为“完全没有泄露”；未启动新训练。

| 运行 | 状态 | 当前实体 |
| --- | --- | --- |
| course-materials | 报告采用；已保存材料 | [入口](../../../outputs/course-materials/package-summary.json) |
| course-package-check | 验证归档；历史验证已完成 | [入口](../../../outputs/_archive/course-package-check/submission-replay-verified/summary.json) |
| directory-migration-20261119-v2 | 报告采用；完成 | [入口](../../../outputs/experiments/shared/audits/directory-migration-20261119-v2/final-migration-verification.json) |
| compatibility-final-20261119 | 报告采用；完成 | [入口](../../../outputs/experiments/shared/audits/compatibility-final-20261119/compatibility.json) |
| compatibility-20261119 | 失败保留；四个回放完成，Demo案例路径查找失败 | [入口](../../../outputs/experiments/shared/history/compatibility-20261119/round10-command.json) |
| compatibility-demo-20261119 | 验证保留；完成 | [入口](../../../outputs/experiments/shared/audits/compatibility-demo-20261119/compatibility.json) |
| directory-migration-20261119 | 失败保留；准备失败，未移动文件 | [入口](../../../outputs/experiments/shared/history/directory-migration-20261119/registry-before.json) |

补充文档：

- [2026-11-22后续整理、旧导航归档与可再生缓存清理](history/maintenance-20261122-followup/README.md)
- [Early-exit历史证据与第十四轮后的评估](../../research/early-exit-round14-assessment.md)
- [仓库长期维护与本次临时材料归档](../../guides/maintenance.md)
- [directory-migration.md](directory-migration.md)
- [cleanup-20261116.md](history/cleanup-20261116.md)
- [cleanup-20261117.md](history/cleanup-20261117.md)
- [cleanup-20261118-evening.md](history/cleanup-20261118-evening.md)
- [cleanup-20261118.md](history/cleanup-20261118.md)
