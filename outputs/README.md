# 本地实验输出

GitHub仅保留入口，以及路径解析器需要的小型迁移清单／登记基线和摘要绑定源码快照（`experiments/shared/audits/directory-migration-20261119-v2`的两份JSON与`snapshots`、`entrypoint-sources-20261119`）。其余数据、模型、预测数组、日志、计时及ZIP按忽略规则留在本地。最新[第十三轮按需辅助调用](../docs/experiments/round13/README.md)产物位于`experiments/round13/`；[公开结果目录](../docs/experiments/publication/README.md)继续保留第十至十二轮原报告证据。

2026-11-19实验已迁移到`experiments/<实验ID>/runs、audits、analysis、history`，按原阶段分组，时间戳名称与内部结构保持不变。[分组索引](../docs/experiments/README.md)及[迁移／兼容核验](../docs/experiments/shared/directory-migration.md)记录177实体／2,384文件逐字节一致。旧目录为junction，旧文件为hardlink，原逻辑摘要保留。课程成品／ZIP／数据／环境未迁移。

第十一轮Fit／Policy／Check通过，独立确认因原生灰度输入失败停止；已封存原失败，无独立评分或计时。[结果](../docs/experiments/round11/results.md)。

报告采用的实验及其依赖按原时间戳路径保留。查找模型、结果与当前采用版本请从[实验索引](../docs/experiments/README.md)进入；完整的123项目录登记见[产物清单](../docs/experiments/inventory.md)。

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

本目录的实验内容不纳入Git，只放行本说明与`.gitkeep`。仓库内可直接阅读的成品、图表和小型数据表位于[docs/course](../docs/course/README.md)，上传范围见[GitHub说明](../docs/guides/github.md)。克隆仓库后，本页所列的本地实验目录需要另行生成或从复现包取得。

不要改写冻结产物或随意移动其依赖。旧版本归档内部保留原路径记录；[晚间整理记录](../docs/experiments/cleanup-20261118-evening.md)说明1,029个归档文件、136个删除文件与恢复映射，较早记录见[此前整理](../docs/experiments/cleanup-20261118.md)。当前结果与待办见[进度总览](../docs/project-status.md)。历史ZIP保持打包时原字节，工作区导航可继续更新。
