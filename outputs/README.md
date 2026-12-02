# 本地实验输出

Round 23 和 Round 24 的未完成试跑已移入各自的 `history/maintenance-20261202/`。正式预测、统计和已登记预览沿用原路径。 [归档记录与恢复路径](../docs/experiments/shared/history/maintenance-20261202/README.md)

当前输出按 `experiments/<实验ID>/runs、audits、analysis、history` 分组。根目录中大量旧时间戳入口是指向这些实体的兼容 junction／hardlink，保留给历史协议和来源清单；查找实际位置先用[运行登记](../docs/experiments/runs.json)。课程材料生成器 `results-explained-20261118/` 也被课程清单按原路径引用。2026-11-25 的目录盘点和导航快照见[整理记录](../docs/experiments/shared/history/maintenance-20261125-navigation.md)。

GitHub保留本页及路径解析器需要的小型迁移清单／登记基线和摘要绑定源码快照（`experiments/shared/audits/directory-migration-20261119-v2`的两份JSON与`snapshots`、`entrypoint-sources-20261119`）。数据、模型、预测数组、日志、计时及ZIP按忽略规则留本地。最新[第十七轮配对受扰消融](../docs/experiments/round17/README.md)位于 `experiments/round17/`，第十六轮五种子结果位于 `experiments/round16/`。小型结果和证据在对应 `docs/` 中，[公开结果目录](../docs/experiments/publication/README.md)继续保留历史报告。

| 当前目录 | 内容 |
| --- | --- |
| `experiments/round17/runs/experiment-20261129/` | 两种子八组训练、预测与独立审计、固定门槛、10,000 次组 bootstrap、计时及实际批大小重放、完成报告和保留失败 |
| `experiments/round17/analysis/`、`audits/` | 开训与实际输入核验、紧凑证据的最终复核和完成阶段登记 |
| `experiments/round17/analysis/b3-metrics-20261129-final/` | 已封存 logits 的 B3 指标追加复算、逐 seed 完整曲线、干扰强度图及来源摘要，公开结果见[八组消融](../docs/experiments/round17/b3/README.md)与[五种子历史比较](../docs/experiments/round16/b3/README.md) |
| `experiments/round16/runs/training-20261125/` | 五个 SURE 种子的训练曲线、恢复点、在线／SWA 权重及 Validation logits |
| `experiments/round16/runs/comparison-20261126/` | 固定筛选、逐图预测、审计、五种子统计、原始计时及完成状态 |
| `experiments/round16/audits/`、`history/` | 开训核验、已有集成复算、真实输入冒烟、作者来源及恢复记录 |
| `experiments/round15/runs/` | 已完成分组、教师预测／权重、10次训练、五组拟合／评分、20新进程成本及退出状态 |
| `experiments/round15/audits/`、`analysis/`、`history/` | 完整测试、独立公式复算、筛选／统计／最终文件清单、烟测／恢复／来源失败；见[执行说明](../docs/experiments/round15/execution.md) |
| `experiments/round14/runs/` | 来源与分组、十五成员权重、五组拟合／阈值封存、75项评分、100块成本、完成态接续 |
| `experiments/round14/audits/`、`analysis/` | 六阶段独立审计、交付／归档核验与两域10,000次层次bootstrap |
| `experiments/round14/history/` | 试跑、失败、被替代审计、已退出的早期日志及临时核验；原字节与移动凭证同存 |
| `experiments/shared/history/` | 跨实验维护与泄露审计的历史辅助材料 |

维护与恢复从[维护指南](../docs/guides/maintenance.md)、[第十四轮执行说明](../docs/experiments/round14/execution.md)和[整理凭证](../docs/experiments/round14/repository/README.md)进入。先核对写入进程已退出，再归档并逐文件检查；旧兼容junction／hardlink按历史协议保留。

本次后续[仓库整理与early-exit复核](../docs/experiments/shared/history/maintenance-20261122-followup/README.md)的旧导航、逐文件缓存删除凭证及原始复算保存在`experiments/shared/history/maintenance-20261122-followup*`。只清理当前源码与本地工具环境的可再生字节码，封存实验history内容及历史恢复入口保留。

2026-11-19实验已迁移到`experiments/<实验ID>/runs、audits、analysis、history`，按原阶段分组，时间戳名称与内部结构保持不变。[分组索引](../docs/experiments/README.md)及[迁移／兼容核验](../docs/experiments/shared/directory-migration.md)记录177实体／2,384文件逐字节一致。旧目录为junction，旧文件为hardlink，原逻辑摘要保留。课程成品／ZIP／数据／环境未迁移。

第十一轮Fit／Policy／Check通过，独立确认因原生灰度输入失败停止；已封存原失败，无独立评分或计时。[结果](../docs/experiments/round11/results.md)。

报告采用的实验及其依赖按原时间戳路径保留。查找模型、结果与当前采用版本从[实验索引](../docs/experiments/README.md)进入；完整登记和当前路径见[产物清单](../docs/experiments/inventory.md)与[机器可读登记](../docs/experiments/runs.json)。

- `course-delivery-20261117/`：当前一页Proposal、报告、课件、正式ZIP及审计；从[交付入口](course-delivery-20261117/README.md)进入。
- `course-materials/`：原正式实验的旧课程材料和ZIP快照。
- `b3-ensemble-20261117-161741/`、`b3-analysis-20261117-v3/`：当前三成员权重、evaluation-v3／audit-verified-v2及EDA／案例。
- `final-*`：原正式主实验、协议与图表。
- `geometry-*`、`reliability-round*`、`confidnet-*`：前六轮探索和来源权重，具体采用版本见索引。
- `early-exit-*`、`early-error-*`：第七至九轮正式运行和最终核验。
- `_archive/superseded/`：被替代的历史版本；B3旧评估／审计已归入此处。
- `_archive/smoke/`：不用于正式结果的试跑。
- `_archive/failed/`：失败或未完成目录与B3预处理／布局失败轨迹。
- `_archive/course-package-check/`：复现包解包验证的独有文件。
- `_archive/chart-previews/`：从项目根目录移入的临时课件图表缓存。
- `_archive/course-builds/20261118/`：旧PDF／课件构建、预览及候选ZIP。
- `_archive/course-builds/20261118-evening/`：英文改写前的成品、旧构建与历史核验记录。
- `_archive/course-packages/20261118-1632/`：中文／未署名交付包原字节。
- `_archive/tools/course-tools-20261118/`：旧课程材料工具及依赖锁文件。
- `_archive/course-package-check/20261118-{candidate,final}/`：本次保留的两套独立解包回放文件。
- `_archive/maintenance/cleanup-20261116/`：本次移动映射、删除文件摘要和核验记录。

本目录只放行本说明、`.gitkeep`及开头列出的明确白名单。仓库内可直接阅读的实验图表／结果表在[第十四轮文档](../docs/experiments/round14/README.md)，课程成品在[docs/course](../docs/course/README.md)，上传范围见[GitHub说明](../docs/guides/github.md)。克隆仓库后，本页所列的本地完整实验目录需另行生成或从复现包取得。

不要改写冻结产物或随意移动其依赖。旧版本归档内部保留原路径记录；[晚间整理记录](../docs/experiments/cleanup-20261118-evening.md)说明1,029个归档文件、136个删除文件与恢复映射，较早记录见[此前整理](../docs/experiments/cleanup-20261118.md)。当前结果与待办见[进度总览](../docs/project-status.md)。历史ZIP保持打包时原字节，工作区导航可继续更新。
