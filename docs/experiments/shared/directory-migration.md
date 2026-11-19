# 按实验分组的实体迁移与兼容验收

2026-11-19。目录实体迁移先于第十一轮评分器运行，使用经过清单核验的PowerShell原生命令，保留原时间戳名及运行内部结构；父子登记只移动一次实体。

[迁移清单](../../../outputs/experiments/shared/audits/directory-migration-20261119-v2/migration-plan.json) · [原132项登记快照](../../../outputs/experiments/shared/audits/directory-migration-20261119-v2/registry-before.json) · [原生移动收据](../../../outputs/experiments/shared/audits/directory-migration-20261119-v2/native-move-receipt.json) · [移动后逐字节核验](../../../outputs/experiments/shared/audits/directory-migration-20261119-v2/migration-verification.json) · [最终核验](../../../outputs/experiments/shared/audits/directory-migration-20261119-v2/final-migration-verification.json) · [兼容回放](../../../outputs/experiments/shared/audits/compatibility-final-20261119/compatibility.json)

| 口径 | 实测结果 |
| --- | ---: |
| 移动实体 | 177 |
| 迁移文件数 | 2,384 |
| 迁移逻辑字节数 | 2,407,364,668 |
| 保持原字节的实验产物 | 2,338文件／2,406,951,835字节 |
| 原文文档完整摘要快照 | 46份 |
| 兼容链接 | 177，目录junction、文件hardlink |
| 保护文件复查 | 1,550 |
| 原登记可定位 | 132／132 |
| 原恢复映射保留 | 98／98 |
| 追加本次实体迁移映射后 | 275项 |
| 再加本轮新增失败／中间材料归history | 279项 |

迁移前后全部2,384文件数量、大小和SHA-256一致。之后仅导航文档作可读修订；其迁移前原文保存在完整SHA绑定快照，不将导航后的摘要覆盖历史冻结摘要。源码／文档总248份迁移前快照另存，模型、预测、protocol、manifest、trajectory和ZIP原字节不变。后续新增运行／审计登记不混入迁移文件统计。

分组ID为baseline、main、round01至round11、b3-ensemble、diagnostics、cost；未登记的实验支持材料进入shared。每组文档有README／plan／results／review，原没有独立计划或评审的组用明确缺证据说明；输出为runs／audits／analysis／history。按原登记阶段分组，失败、试跑、替代版本归所属history，B3父目录及四个子登记只搬父实体一次。

课程成品、ZIP、数据、环境、第三方源码和.deja保持位置。原登记中两个课程回放文件的逻辑路径在此前归档已移走，本次由原恢复映射补记current_path，未补造文件。课程历史文档已有失效相对链接保持历史证据属性，当前更新导航链接全部另外核验。

统一解析器[src/asset_paths.py](../../../src/asset_paths.py)以原逻辑路径和预期SHA-256校验新实体，不把resolve后的路径用作冻结键。目录junction／文件hardlink供旧入口访问；历史源码快照与当前明确登记执行版本分开校验。原正式协议保留，另存[本地重绑定协议](../../../outputs/experiments/main/audits/migration-protocol-local-final-20261119.json)，保留设置与全部历史资产摘要。

主实验与B3各130,000条保存记录的指标CSV逐字节一致；第九轮Policy、第十轮Fit独立复算通过，Demo六图三方法18次类别、决定及概率与历史一致，最大概率差0。迁移不训练、不选模型。路径越界、目标冲突、摘要篡改、辅助seed替换、当前源码未知修改和跨工作区重复重绑定均有行为测试。

复核仅使用新审计目录；完成／失败目录不覆盖。第一次清单null字段失败和第一次Demo路径查找失败均保留并单独说明。迁移不是恢复缺失历史训练证据，也不改变已有独立性限制。
