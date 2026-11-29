# 实验产物完整清单

第十七轮追加 83 个经过原 manifest 逐文件核验的完成阶段，登记总数为 751。既有 668 项与 279 条历史恢复映射逐项保留，重复执行登记新增 0。[机器登记](runs.json) · [本轮结果与复现](round17/README.md)

| 第十七轮产物 | 位置或入口 |
| --- | --- |
| 两种子八组训练、在线／SWA／最佳权重与完整恢复 | `outputs/experiments/round17/runs/experiment-20261129/pilot/training/` |
| 逐图 logits、自己的最终答案、风险曲线及独立审计 | 同一目录下 `pilot/evaluation/`、`pilot/audits/` |
| 固定筛选、10,000 次配对整组 bootstrap、原始计时和逐请求重放 | `pilot-gate/`、`pilot/statistics/`、`pilot/cost/`、`pilot/audits/cost/` |
| 冒烟、连续／恢复核验、计时校准及实际权重复核 | `smoke/`、`calibration/`、`verification/` |
| 完成报告与保留的跨批大小分数失败 | `delivery/`、`commands/report-001-*`、`interrupted/` |
| 小型结果与字节绑定 | [完整消融](round17/results.md)、[指标](round17/evidence/metrics.csv)、[区间](round17/evidence/paired-intervals.csv)、[成本](round17/evidence/cost.csv)、[绑定](round17/report-binding.json) |
| B3 指标、完整风险曲线与干扰强度追加复算 | `outputs/experiments/round17/analysis/b3-metrics-20261129-final/`，公开报告为[第十七轮八组](round17/b3/README.md)与[第十六轮五种子](round16/b3/README.md) |

## 第十六轮及此前登记

第十六轮追加 213 个完成阶段，当时登记总数为 668，既有 455 项与 279 条历史恢复映射逐项保留。[原登记凭证](round16/evidence/registration.json)

| 第十六轮产物 | 位置或入口 |
| --- | --- |
| 五种子训练、在线与 SWA 权重、完整恢复点 | `outputs/experiments/round16/runs/training-20261125/seed-*/` |
| 两种子固定筛选、77 组评价和独立审计 | `outputs/experiments/round16/runs/comparison-20261126/` |
| 五种子配对统计与原始推理计时 | 同一比较目录下 `statistics/`、`cost/` |
| 开训、真实输入和历史参照核验 | `outputs/experiments/round16/audits/` |
| 作者源码、冒烟与中断恢复记录 | `outputs/experiments/round16/history/` |
| GitHub 阅读与逐种子指标 | [实验入口](round16/README.md)、[指标表](round16/evidence/metrics.csv)、[区间](round16/evidence/paired-intervals.csv)、[成本](round16/evidence/cost.csv) |

## 第十五轮及此前登记

第十五轮追加238项已完成目录，机器可读[登记表](runs.json)现有455项；此前217项及279条历史恢复映射保持原内容。所有权重、教师预测、样本难度／权重、完整评分与统计数组留在本地。原第十四轮清单及历史说明保留如下。

| 第十五轮产物 | 内容与入口 |
| --- | --- |
| 正式训练与教师预测 | 10次训练、2,000 epoch；`outputs/experiments/round15/runs/training-20261124/` |
| 拟合、预评分封存与统一评价 | 五组LR／Scaler／阈值、全部baseline；`runs/fitting-20261124/`、`runs/evaluation-20261124/` |
| 正式统计与成本 | 三域各10,000次层次抽样、20进程／100块计时；`analysis/final-20261124/`、`runs/cost-20261124/` |
| 审计与历史证据 | `audits/formal-20261124/`保存完成审计，`history/`保留试跑／中断恢复／来源失败 |
| 最终完整清单 | `analysis/archive-20261124/inventory.json`；两遍逐文件SHA-256与执行命令见[归档核验／恢复](round15/execution.md) |
| GitHub阅读与小型证据 | [指标比较](round15/comparison.md)、[全指标表](round15/evidence/all-metrics.csv)、[成本明细](round15/evidence/all-costs.csv)、[恢复映射](round15/recovery-map.json) |

<!-- round14-inventory -->
第十四轮及其维护新增56项登记；共217项。原161项字段及279条历史恢复映射逐项保留。

| 运行／证据 | 状态 | 当前入口 |
| --- | --- | --- |
| 完整来源与固定分组划分 | 已完成 | [round14:runs/sources-20261121](../../outputs/experiments/round14/runs/sources-20261121/summary.json) |
| 十五个正式主干 | 已完成 | [round14:runs/pipelines-20261121](../../outputs/experiments/round14/runs/pipelines-20261121/summary.json) |
| 五组LR／Scaler／阈值预评分封存 | 已完成 | [round14:runs/fitting-20261121](../../outputs/experiments/round14/runs/fitting-20261121/summary.json) |
| 十五条件统一评分 | 已完成 | [round14:runs/evaluation-20261121](../../outputs/experiments/round14/runs/evaluation-20261121/summary.json) |
| seed与图片组层次统计 | 已完成 | [round14:analysis/final-20261121](../../outputs/experiments/round14/analysis/final-20261121/summary.json) |
| 五组双进程成本 | 已完成 | [round14:runs/cost-20261121](../../outputs/experiments/round14/runs/cost-20261121/summary.json) |
| 接续命令／轨迹与恢复 | 已完成；十五成员及全部六阶段核验／报告／归档 | [round14:runs/continuation-20261121](../../outputs/experiments/round14/runs/continuation-20261121/summary.json) |
| 非正式证据归档与登记核验 | 已完成 | [round14:audits/finalization-20261121](../../outputs/experiments/round14/audits/finalization-20261121/summary.json) |
| 独立cost核验 | 已完成 | [round14:audits/formal-20261121/cost](../../outputs/experiments/round14/audits/formal-20261121/cost/summary.json) |
| 独立evaluation核验 | 已完成 | [round14:audits/formal-20261121/evaluation](../../outputs/experiments/round14/audits/formal-20261121/evaluation/summary.json) |
| 独立fit核验 | 已完成 | [round14:audits/formal-20261121/fit](../../outputs/experiments/round14/audits/formal-20261121/fit/summary.json) |
| 独立sources核验 | 已完成 | [round14:audits/formal-20261121/sources](../../outputs/experiments/round14/audits/formal-20261121/sources/summary.json) |
| 独立statistics核验 | 已完成 | [round14:audits/formal-20261121/statistics](../../outputs/experiments/round14/audits/formal-20261121/statistics/summary.json) |
| 独立training核验 | 已完成 | [round14:audits/formal-20261121/training](../../outputs/experiments/round14/audits/formal-20261121/training/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-1/aux-A-143](../../outputs/experiments/round14/runs/pipelines-20261121/group-1/aux-A-143/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-1/aux-B-144](../../outputs/experiments/round14/runs/pipelines-20261121/group-1/aux-B-144/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-1/main-142](../../outputs/experiments/round14/runs/pipelines-20261121/group-1/main-142/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-2/aux-A-243](../../outputs/experiments/round14/runs/pipelines-20261121/group-2/aux-A-243/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-2/aux-B-244](../../outputs/experiments/round14/runs/pipelines-20261121/group-2/aux-B-244/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-2/main-242](../../outputs/experiments/round14/runs/pipelines-20261121/group-2/main-242/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-3/aux-A-343](../../outputs/experiments/round14/runs/pipelines-20261121/group-3/aux-A-343/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-3/aux-B-344](../../outputs/experiments/round14/runs/pipelines-20261121/group-3/aux-B-344/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-3/main-342](../../outputs/experiments/round14/runs/pipelines-20261121/group-3/main-342/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-4/aux-A-443](../../outputs/experiments/round14/runs/pipelines-20261121/group-4/aux-A-443/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-4/aux-B-444](../../outputs/experiments/round14/runs/pipelines-20261121/group-4/aux-B-444/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-4/main-442](../../outputs/experiments/round14/runs/pipelines-20261121/group-4/main-442/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-5/aux-A-543](../../outputs/experiments/round14/runs/pipelines-20261121/group-5/aux-A-543/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-5/aux-B-544](../../outputs/experiments/round14/runs/pipelines-20261121/group-5/aux-B-544/summary.json) |
| 正式主干／角色／seed | 已完成 | [round14:runs/pipelines-20261121/group-5/main-542](../../outputs/experiments/round14/runs/pipelines-20261121/group-5/main-542/summary.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261121-201549-987-11789007-archive-smoke](../../outputs/experiments/round14/history/20261121-201549-987-11789007-archive-smoke) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261121-212115-895-076a101e-archive-native-smoke-20261121](../../outputs/experiments/round14/history/20261121-212115-895-076a101e-archive-native-smoke-20261121) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261121-213650-623-244593b8-pipeline-preflight-20261121](../../outputs/experiments/round14/history/20261121-213650-623-244593b8-pipeline-preflight-20261121/config.json) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261121-213931-471-b65a35ce-pipeline-preflight-20261121](../../outputs/experiments/round14/history/20261121-213931-471-b65a35ce-pipeline-preflight-20261121/summary.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261122-133126-330-8e25c1e6-cost](../../outputs/experiments/round14/history/20261122-133126-330-8e25c1e6-cost/config.json) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261122-133904-552-56dd6a7e-smoke-fixed-142](../../outputs/experiments/round14/history/20261122-133904-552-56dd6a7e-smoke-fixed-142/summary.json) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261122-133905-821-8365aa5f-smoke-fixed-uninterrupted-142](../../outputs/experiments/round14/history/20261122-133905-821-8365aa5f-smoke-fixed-uninterrupted-142/summary.json) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261122-133906-988-fb81aecc-smoke-recovery-142](../../outputs/experiments/round14/history/20261122-133906-988-fb81aecc-smoke-recovery-142/summary.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261122-133908-003-33b6ee12-sources-independent-20261121](../../outputs/experiments/round14/history/20261122-133908-003-33b6ee12-sources-independent-20261121/failure.json) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261122-133908-720-80b4e03c-sources-independent-20261121-v2](../../outputs/experiments/round14/history/20261122-133908-720-80b4e03c-sources-independent-20261121-v2/summary.json) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261122-133909-433-55dfa407-sources-independent-20261121-v3](../../outputs/experiments/round14/history/20261122-133909-433-55dfa407-sources-independent-20261121-v3/summary.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261122-133910-110-67dcfdd7-spec-review-20261121](../../outputs/experiments/round14/history/20261122-133910-110-67dcfdd7-spec-review-20261121) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261122-133910-820-54c49a53-standards-review-20261121](../../outputs/experiments/round14/history/20261122-133910-820-54c49a53-standards-review-20261121) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/20261122-133911-635-633dafde-pipeline-preflight-20261121](../../outputs/experiments/round14/history/20261122-133911-635-633dafde-pipeline-preflight-20261121/summary.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/movement-receipts](../../outputs/experiments/round14/history/movement-receipts) |
| 历史／非正式验证；完整保留 | 已完成 | [round14:history/pipeline-smoke-20261121](../../outputs/experiments/round14/history/pipeline-smoke-20261121/summary.json) |
| 最终报告／原始统计／归档与复现交付核验 | 已完成 | [round14:audits/delivery-20261121](../../outputs/experiments/round14/audits/delivery-20261121/summary.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261122-135537-827-ecfc31ab-preflight-20261121](../../outputs/experiments/round14/history/20261122-135537-827-ecfc31ab-preflight-20261121/recovery-verification.json) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/20261122-135539-569-4318a64b-continuation-20261121](../../outputs/experiments/round14/history/20261122-135539-569-4318a64b-continuation-20261121) |
| 历史／非正式验证；完整保留 | 命令／恢复证据保留，完成状态见实际入口 | [round14:history/support-movement-receipts](../../outputs/experiments/round14/history/support-movement-receipts) |
| 已退出早期诊断／失败／日志的补充逐文件归档核验 | 已完成 | [round14:audits/support-archive-20261121](../../outputs/experiments/round14/audits/support-archive-20261121/summary.json) |
| 发布前临时材料／模拟核验原字节归档 | 移动与逐文件核验已完成 | [round14:round14/history/repository-move-smoke-20261122](../../outputs/experiments/round14/history/repository-move-smoke-20261122/movement-receipt.json) |
| 发布前临时材料／模拟核验原字节归档 | 移动与逐文件核验已完成 | [round14:round14/history/repository-temporary-materials-20261122](../../outputs/experiments/round14/history/repository-temporary-materials-20261122/movement-receipt.json) |
| 发布前临时材料／模拟核验原字节归档 | 移动与逐文件核验已完成 | [round14:shared/history/repository-temporary-materials-20261122](../../outputs/experiments/shared/history/repository-temporary-materials-20261122/movement-receipt.json) |
| 仓库整理原始移动凭证与历史登记保护 | 已完成 | [round14:round14/audits/repository-maintenance-20261122](../../outputs/experiments/round14/audits/repository-maintenance-20261122/summary.json) |
| 归档／登记／链接与完成态复现核验 | 已完成；归档／链接／完成态接续及9个CLI帮助通过 | [round14:round14/audits/repository-verification-20261122](../../outputs/experiments/round14/audits/repository-verification-20261122/summary.json) |
| 首次仓库核验遗漏维护映射解析的失败；修复前字节保留 | 失败保留；修正后同来源完整核验通过 | [round14:repository-verification-failed-20261122](../../outputs/experiments/round14/history/repository-verification-failed-20261122/failure.json) |
<!-- /round14-inventory -->

2026-11-21第十三轮追加9项正式运行、来源／质量／成本审计、图表、工程历史、命令与交付核验登记，当前161项。原152项完整字段和279条恢复映射保持不变；[第十三轮索引](round13/README.md)记录实际实体与[结果](round13/results.md)。25%档位质量与三池成本通过，无新训练／拟合，Demo和旧课程包不升级。

2026-11-19第十二轮新增8项独立确认／来源与质量／成本审计／分析／工程历史和交付核验登记，当前152项。前144项完整字段与279恢复映射逐项保留，没有新增迁移；结果和实体从[round12索引](round12/README.md)进入。冻结原预测不变，质量确认通过并完整计时，无新训练或LR拟合，Demo及课程包未升级。

2026-11-19第十一轮新增12项运行／独立审计／分析／迁移和兼容登记，当前144项。原132项原字段与98项恢复映射保留，177个实体迁移及4个本轮失败／中间材料归history后共279项映射；机器可读登记增加experiment_id、logical_path、current_path及current_entry。[按实验分组导航](README.md)和[迁移核验](shared/directory-migration.md)为当前实体入口，以下历史表按当时状态解释。

更新日期：2026-11-19，新增9项第十轮正式负结果、准备、失败／历史审计及最终验证记录，共132项登记；原123项登记和98项恢复映射逐项保留。**报告采用表示复现来源，不表示该方法性能最好。**

晚间归档更新：当前一页英文Proposal及两人署名成品见[课程入口](../course/README.md)；旧工具移至`outputs/_archive/tools/course-tools-20261118/`，中文／未署名包移至`outputs/_archive/course-packages/20261118-1632/`。下表中历史执行路径按当时解释，现存位置及98项恢复映射见[runs.json](runs.json)；本次新增24项映射，文件完整性见[整理记录](shared/history/cleanup-20261118-evening.md)。

[实验索引](README.md) · [机器可读登记表](runs.json) · [当前进度](../project-status.md)

## 2026-11-19 第十轮跨层统一评分

固定四组对照在Fit停止，没有合格候选；Policy／Check／CINIC／bootstrap／计时均未执行。最新24项相关测试、186项完整测试与pip check通过，独立复算145,784个指标字段和24,000个原始基线分数。原正式运行的嵌套summary不在旧manifest内，由最终验证清单补记摘要并核对阶段内容，不改写旧manifest。

| 目录／入口 | 使用状态 | 完成记录 | 核验与限制 |
| --- | --- | --- | --- |
| [cross-layer-round10-20261119-003000](../../outputs/experiments/round10/runs/cross-layer-round10-20261119-003000/summary.json) | 报告采用 | 已完成，Fit质量门槛未通过 | 108项原manifest摘要通过；B1的M增加0.037037pp、仅1/5折改善，B2／B3缺完整合格折。 |
| [audit-delivery](../../outputs/experiments/round10/audits/cross-layer-round10-audit-20261119-delivery/audit.json) | 报告采用 | 已完成 | 2项manifest及源运行摘要绑定；固定划分、选轮、15次LR、18个保存MLP及基线分数复算通过。 |
| [analysis-delivery](../../outputs/experiments/round10/analysis/cross-layer-round10-analysis-20261119-delivery/analysis.json) | 报告采用 | 已完成 | 7项manifest绑定，两张图已查看；B2局部3/5折不混入完整五折柱图。 |
| [verification](../../outputs/experiments/round10/audits/cross-layer-round10-verification-20261119/verification.json) | 验证采用 | 已完成 | 保存实际测试／审计／分析命令及日志、源码与阶段摘要、保护文件和登记保留核验。 |
| [prepare-001500](../../outputs/experiments/round10/history/cross-layer-round10-20261119-001500/config.json) | 准备保留 | 仅prepare | 11份现存文件另记摘要，无完成manifest、无训练质量结果。 |
| [audit-initial](../../outputs/experiments/round10/history/cross-layer-round10-audit-20261119-initial/failure-record.json) | 失败保留 | 失败，无完成manifest | 原工具输出从会话记录提取；19/1200分数差、最大4.76837158e-7，匹配训练单线程后精确一致。 |
| [audit-thread1](../../outputs/experiments/round10/history/cross-layer-round10-audit-20261119-thread1/audit.json) | 历史验证保留 | 已完成，由delivery补充 | 2项manifest通过；早于原始基线重算和部分最终门禁补丁。 |
| [audit-final](../../outputs/experiments/round10/history/cross-layer-round10-audit-20261119-final/audit.json) | 历史验证保留 | 已完成，由delivery补充 | 2项manifest通过；当前报告采用最终delivery审计，不覆写此中间产物。 |
| [analysis-initial](../../outputs/experiments/round10/history/cross-layer-round10-analysis-20261119/analysis.json) | 历史图表保留 | 已完成，由delivery替代 | 7项manifest通过；旧图包含B2部分折柱形，当前报告采用明确缺失折的新图。 |

[结果与过拟合限制](round10/results.md) · [批准计划](round10/plan.md) · [独立代码复核](round10/review.md)。

## 2026-11-18 B3与课程交付登记

本次补登记18项；各项采用状态与完成证据独立记录。正式ZIP的实际完成状态见包摘要和解包核验，候选执行记录保留。

| 目录／入口 | 阶段 | 使用状态 | 完成记录 | 产物／执行核验 | 说明 |
| --- | --- | --- | --- | --- | --- |
| [b3-member-43-20261117](../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/member-43/summary.json) | B3 Ensemble | 报告采用 | 已完成 | 5项manifest摘要核验通过 | seed43、固定split42；Validation选择epoch179，未做断电恢复演练。 |
| [b3-member-44-20261117](../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/member-44/summary.json) | B3 Ensemble | 报告采用 | 已完成 | 5项manifest摘要核验通过 | seed44、固定split42；Validation选择epoch182，未做断电恢复演练。 |
| [b3-ensemble-evaluation-v3-20261117](../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/evaluation-v3/summary.json) | B3 Ensemble | 报告采用 | 已完成 | 63项manifest摘要核验通过 | 13条件、每方法自己的类别／错误标签、保存2,000次bootstrap；不是新独立确认。 |
| [b3-ensemble-audit-verified-v2-20261117](../../outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/audit-verified-v2/audit.json) | B3 Ensemble | 报告采用 | 已完成 | 2项manifest及评估摘要绑定核验通过 | 历史审计686字段、45组显式bootstrap、540计时行和1,152个成员预测；续接未重跑图片推理。 |
| [b3-analysis-v3-20261117](../../outputs/experiments/b3-ensemble/analysis/b3-analysis-20261117-v3/summary.json) | B3 EDA与案例 | 报告采用 | 已完成 | 20项manifest摘要核验通过 | 案例解释固定原预测；交付审计核对像素、标签和分数。 |
| [course-delivery-20261117](../../outputs/course-delivery-20261117/review/delivery-audit.json) | B3课程交付 | 报告采用 | 成品完成，团队信息待补 | 31项交付来源、162测试日志和35张渲染证据核对通过 | 2026-11-18同步当前审计；旧审计保留，真实成员、排练和平台提交未核验。 |
| [b3-package-replay-candidate-20261118](../../outputs/_archive/course-builds/20261118-evening/review/package-replay-candidate-20261118.json) | B3课程交付 | 验证保留 | 已完成 | 103／538文件大小及SHA-256、两套CSV逐字节一致 | 两套各13条件／130,000条记录；不加载图片、不重拟合、不重跑bootstrap。 |
| [b3-final-packages-20261118](../../outputs/_archive/course-packages/20261118-1632/package-summary.json) | B3课程交付 | 交付采用 | 完成状态见关联记录 | 逐文件大小／SHA-256与ZIP摘要见package-summary | 原始CIFAR数据与环境不打包；含三成员权重和两套预测。 |
| [b3-package-replay-final-20261118](../../outputs/_archive/course-builds/20261118-evening/review/package-replay-audit.json) | B3课程交付 | 交付验证 | 完成状态见关联记录 | 逐文件及CSV一致性见解包核验 | 针对正式ZIP再次独立执行，记录实际命令、工作目录、日志及摘要。 |
| [b3-ensemble-evaluation-v2-20261117](../../outputs/experiments/b3-ensemble/history/b3-ensemble-evaluation-20261117-v2/summary.json) | B3 Ensemble | 历史归档 | 已完成，严格重推失败后替换 | 63项manifest核验通过；不表示数值等价通过 | 对应audit-final失败；当前采用evaluation-v3。 |
| [b3-ensemble-audit-verified-20261117](../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-unbound/audit.json) | B3 Ensemble | 历史归档 | 已完成，被v2审计替代 | 2项manifest核验通过 | 未绑定评估manifest／summary，不作为当前报告或打包来源。 |
| [b3-ensemble-audit-final-20261117](../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-layout/trajectory.jsonl) | B3 Ensemble | 失败归档 | 失败，未形成完成manifest | failed trajectory核对 | 重推logit不一致；保留失败数值和上下文。 |
| [b3-ensemble-evaluation-v1-20261117](../../outputs/experiments/b3-ensemble/history/b3-ensemble-evaluation-20261117-v1/summary.json) | B3 Ensemble | 历史归档 | 已完成，数值等价检查失败后替换 | 63项manifest摘要核验通过 | 归档位置已核对；GPU归一化与原正式CPU路径不同。 |
| [b3-analysis-20261117](../../outputs/experiments/b3-ensemble/history/b3-analysis-20261117/summary.json) | B3 EDA与案例 | 历史归档 | 已完成，后续v3替代 | 20项manifest摘要核验通过 | 归档内容保留；当前课程采用b3-analysis-20261117-v3。 |
| [b3-analysis-20261117-v2](../../outputs/experiments/b3-ensemble/history/b3-analysis-20261117-v2/summary.json) | B3 EDA与案例 | 历史归档 | 已完成，后续v3替代 | 20项manifest摘要核验通过 | 归档内容保留；当前课程采用b3-analysis-20261117-v3。 |
| [b3-ensemble-audit-20261117-first](../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-first/trajectory.jsonl) | B3 Ensemble | 失败归档 | 失败，未形成完成manifest | failed trajectory核对 | AssertionError数值和重推上下文保留，不描述为通过。 |
| [b3-ensemble-audit-20261117-preprocessing](../../outputs/experiments/b3-ensemble/history/b3-ensemble-audit-20261117-preprocessing/trajectory.jsonl) | B3 Ensemble | 失败归档 | 失败，未形成完成manifest | failed trajectory核对 | AssertionError数值和重推上下文保留，不描述为通过。 |
| [b3-slides-20261117-runtime-config](../../outputs/_archive/failed/b3-slides-20261117-runtime-config/content.json) | B3课程交付 | 失败归档 | 构建失败，后续独立构建替代 | 候选PPTX、inspect与content文件保留 | 未形成完成manifest，当前采用deliverables/presentation-final.pptx。 |

## 历史登记（2026-11-16及以前）

| 目录／入口 | 阶段 | 使用状态 | 完成记录 | 本次产物校验 | 说明 |
| --- | --- | --- | --- | --- | --- |
| [early-error-round9-20261116-170600](../../outputs/experiments/round09/runs/early-error-round9-20261116-170600/summary.json) | 第九轮 | 报告采用 | 已完成，Policy未通过 | 53项manifest与独立复算通过 | 11次LR、四个早拒份额；未进入Check或性能。 |
| [early-error-round9-audit-20261116-174900](../../outputs/experiments/round09/audits/early-error-round9-audit-20261116-174900/summary.json) | 第九轮 | 报告采用 | 已完成 | manifest核验通过 | 独立重算来源、标签、训练scaler/LR、全部指标与Policy门槛。 |
| [early-error-round9-analysis-20261116-174900](../../outputs/experiments/round09/analysis/early-error-round9-analysis-20261116-174900/summary.json) | 第九轮 | 报告采用 | 已完成 | manifest核验通过 | 完整基线、12,000条逐图模拟决定与图表；无新推理。 |
| [early-error-round9-audit-20261116-173600](../../outputs/experiments/round09/history/early-error-round9-audit-20261116-173600/summary.json) | 第九轮 | 历史归档 | 已完成 | manifest核验通过 | 修正家族分析与协议来源保护前的独立核验。 |
| [early-error-round9-analysis-20261116-173600](../../outputs/experiments/round09/history/early-error-round9-analysis-20261116-173600/summary.json) | 第九轮 | 历史归档 | 已完成 | manifest核验通过 | 本轮D1数值正确；最终版支持按家族分析并绑定协议来源。 |
| [early-error-round9-audit-20261116-172500](../../outputs/experiments/round09/history/early-error-round9-audit-20261116-172500/summary.json) | 第九轮 | 历史归档 | 已完成 | manifest核验通过 | 首版统计核验；最终版补充当前源码差异边界。 |
| [early-error-round9-20261116-165600](../../outputs/experiments/round09/history/early-error-round9-20261116-165600/trajectory.jsonl) | 第九轮 | 失败／未完成归档 | 失败，未拟合模型 | trajectory保留 | 首次Fit子集CUDA批次变化引发数值差。 |
| [early-error-round9-20261116-165900](../../outputs/experiments/round09/history/early-error-round9-20261116-165900/trajectory.jsonl) | 第九轮 | 失败／未完成归档 | 未完成，未拟合模型 | trajectory保留 | 末事件为feature_batch，无终止失败事件；固定乱序ID／受扰float32处理修正前，不计入正式数量。 |
| [early-exit-metric-confirmation-20261116-v2](../../outputs/experiments/round08/runs/early-exit-metric-confirmation-20261116-v2/summary.json) | 第八轮完整指标确认 | 报告采用 | 已完成 | manifest 校验通过 | 全部旧 bootstrap／来源通过；无新推理或独立确认 |
| [early-exit-metric-audit-20261116-final](../../outputs/experiments/round08/audits/early-exit-metric-audit-20261116-final/summary.json) | 第八轮完整指标确认 | 报告采用 | 已完成 | manifest 校验通过 | 320,000 条指标与实际决定核验；新增2,000次配对bootstrap |
| [early-exit-metric-confirmation-20261116](../../outputs/experiments/round08/history/early-exit-metric-confirmation-20261116) | 第八轮完整指标确认 | 失败／未完成归档 | 失败，未纳入正式统计 | 部分输出，无完成manifest | Trajectory 参数误用，保留部分 RM 缓存 |
| [early-exit-metric-confirmation-20261116-full](../../outputs/experiments/round08/history/early-exit-metric-confirmation-20261116-full/summary.json) | 第八轮完整指标确认 | 历史保留 | 已完成，审查后替换 | manifest 校验通过 | 同分曲线与统计边界修正前的版本 |
| [early-exit-metric-audit-20261116](../../outputs/experiments/round08/history/early-exit-metric-audit-20261116/summary.json) | 第八轮完整指标确认 | 历史归档 | 已完成，审查后替换 | manifest 校验通过 | 未包含最终评分重算与统计边界修正 |
| [early-exit-metric-audit-20261116-v2](../../outputs/experiments/round08/history/early-exit-metric-audit-20261116-v2/summary.json) | 第八轮完整指标确认 | 历史归档 | 已完成，元数据修正后替换 | manifest 校验通过 | 数值检查通过；final目录更正pooled来源元数据 |
| [early-exit-round8-20261116-111742-084042](../../outputs/experiments/round08/runs/early-exit-round8-20261116-111742-084042/summary.json) | 第八轮 | 报告采用 | 已完成，成本未通过 | 父目录／worker manifest 与独立回放通过 | 两版等价优化与固定路由诊断；无新增确认，保留失败记录。 |
| [augmentation-design-20261114-225435](../../outputs/experiments/baseline/runs/augmentation-design-20261114-225435/settings.json) | 基础 | 报告采用 | 已保存材料 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [baseline-audit-20261114-200444-035629](../../outputs/experiments/baseline/history/baseline-audit-20261114-200444-035629/audit.json) | 基础／支持 | 历史归档 | 已完成 | 未采用统一 manifest 格式 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [baseline-audit-20261114-202433-921169](../../outputs/experiments/baseline/audits/baseline-audit-20261114-202433-921169/audit.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [course-materials](../../outputs/course-materials/package-summary.json) | 课程交付 | 报告采用 | 已保存材料 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [course-tools](../../outputs/_archive/tools/course-tools-20261118) | 基础／支持 | 辅助工具 | 工具目录 | 未采用统一 manifest 格式 | 课程文档／课件构建依赖，不是实验结果。 |
| [demo-verification-20261115-002147-034575](../../outputs/experiments/main/history/demo-verification-20261115-002147-034575/summary.json) | 正式主实验 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [demo-verification-20261115-002923-990627](../../outputs/experiments/main/audits/demo-verification-20261115-002923-990627/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [final-analysis-20261115-000605-801215](../../outputs/experiments/main/history/final-analysis-20261115-000605-801215/summary.json) | 正式主实验 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [final-analysis-20261115-002450-037160](../../outputs/experiments/main/analysis/final-analysis-20261115-002450-037160/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [final-audit-20261115-002601-571285](../../outputs/experiments/main/audits/final-audit-20261115-002601-571285/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [final-experiments-20261114-235920-226123](../../outputs/experiments/main/runs/final-experiments-20261114-235920-226123/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [geometry-audit-20261115-123532-266525](../../outputs/experiments/round01/history/geometry-audit-20261115-123532-266525/summary.json) | 第一轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [geometry-audit-20261115-123725-090741](../../outputs/experiments/round01/audits/geometry-audit-20261115-123725-090741/summary.json) | 第一轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [geometry-round1-20261115-123225-092554](../../outputs/experiments/round01/history/geometry-round1-20261115-123225-092554/summary.json) | 第一轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [geometry-round1-20261115-123353-109561](../../outputs/experiments/round01/runs/geometry-round1-20261115-123353-109561/summary.json) | 第一轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-diagnostics-20261114-232701-361903](../../outputs/experiments/baseline/history/reliability-diagnostics-20261114-232701-361903/summary.json) | 基础／支持 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [reliability-diagnostics-20261114-233500-612119](../../outputs/experiments/baseline/analysis/reliability-diagnostics-20261114-233500-612119/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round2-20261115-135444-151748](../../outputs/experiments/round02/runs/reliability-round2-20261115-135444-151748/summary.json) | 第二轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round2-audit-20261115-135658-052839](../../outputs/experiments/round02/audits/reliability-round2-audit-20261115-135658-052839/summary.json) | 第二轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-audit-20261115-144811-370170](../../outputs/experiments/round03/history/reliability-round3-audit-20261115-144811-370170/summary.json) | 第三轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 被补齐历史缓存完整性检查后的两份审计替代。 |
| [reliability-round3-audit-20261115-144959-733928](../../outputs/experiments/round03/history/reliability-round3-audit-20261115-144959-733928/summary.json) | 第三轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 被补齐历史缓存完整性检查后的两份审计替代。 |
| [reliability-round3-audit-20261115-145327-868362](../../outputs/experiments/round03/audits/reliability-round3-audit-20261115-145327-868362/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-audit-20261115-145327-945749](../../outputs/experiments/round03/audits/reliability-round3-audit-20261115-145327-945749/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-development-20261115-144608-113741](../../outputs/experiments/round03/runs/reliability-round3-development-20261115-144608-113741/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-external-20261115-144901-075313](../../outputs/experiments/round03/runs/reliability-round3-external-20261115-144901-075313/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-analysis-20261115-153856-797887](../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-audit-20261115-153224-665387](../../outputs/experiments/round04/audits/reliability-round4-audit-20261115-153224-665387/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-audit-20261115-153856-932264](../../outputs/experiments/round04/audits/reliability-round4-audit-20261115-153856-932264/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-auxiliary-20261115-152324-474409](../../outputs/experiments/round04/runs/reliability-round4-auxiliary-20261115-152324-474409/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-external-20261115-153734-369950](../../outputs/experiments/round04/runs/reliability-round4-external-20261115-153734-369950/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-finish-20261115-153056-846355](../../outputs/experiments/round04/runs/reliability-round4-finish-20261115-153056-846355/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-nonlinear-20261115-151850-177482](../../outputs/experiments/round04/history/reliability-round4-nonlinear-20261115-151850-177482/summary.json) | 第四轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 补齐诊断字段和输入摘要前的运行；数值相同，采用后续 152224 版本。 |
| [reliability-round4-nonlinear-20261115-152224-905566](../../outputs/experiments/round04/runs/reliability-round4-nonlinear-20261115-152224-905566/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-train-20261114-204959-216744](../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [rm-augmented-20261114-230651-475966](../../outputs/experiments/baseline/runs/rm-augmented-20261114-230651-475966/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [rm-clean-mvp-20261114-211955-308506](../../outputs/experiments/baseline/history/rm-clean-mvp-20261114-211955-308506/summary.json) | 基础／支持 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [rm-clean-mvp-20261114-212830-479925](../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [smoke-20261113-195101-823499](../../outputs/experiments/baseline/runs/smoke-20261113-195101-823499/summary.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [smoke-20261113-195535-785094](../../outputs/experiments/baseline/history/smoke-20261113-195535-785094/summary.json) | 基础／支持 | 试跑归档 | 已完成 | 未采用统一 manifest 格式 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [train-20261114-154340-749171](../../outputs/experiments/baseline/runs/train-20261114-154340-749171/summary.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [validation-baselines-20261114-194944-904381](../../outputs/experiments/baseline/history/validation-baselines-20261114-194944-904381/summary.json) | 基础／支持 | 历史保留 | 已完成 | 未采用统一 manifest 格式 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [validation-baselines-20261114-202251-733905](../../outputs/experiments/baseline/runs/validation-baselines-20261114-202251-733905/summary.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [geometry-round1-20261115-123123-271625](../../outputs/experiments/round01/history/geometry-round1-20261115-123123-271625/trajectory.jsonl) | 第一轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round4-auxiliary-20261115-152129-983856](../../outputs/experiments/round04/history/reliability-round4-auxiliary-20261115-152129-983856/trajectory.jsonl) | 第四轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round4-external-20261115-153316-318096](../../outputs/experiments/round04/history/reliability-round4-external-20261115-153316-318096/trajectory.jsonl) | 第四轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round4-external-20261115-153448-729593](../../outputs/experiments/round04/history/reliability-round4-external-20261115-153448-729593/trajectory.jsonl) | 第四轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round5-analysis-20261115-173426-754623](../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-audit-20261115-172902-002512](../../outputs/experiments/round05/history/reliability-round5-audit-20261115-172902-002512/summary.json) | 第五轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 条件集合、尺度与完整候选集合检查补齐前的早期审计，采用后续 173244 版本。 |
| [reliability-round5-audit-20261115-173244-634367](../../outputs/experiments/round05/audits/reliability-round5-audit-20261115-173244-634367/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-audit-20261115-173244-665368](../../outputs/experiments/round05/audits/reliability-round5-audit-20261115-173244-665368/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-development-20261115-172015-478587](../../outputs/experiments/round05/history/reliability-round5-development-20261115-172015-478587/summary.json) | 第五轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 零接受家族字段修复前的早期运行；修复后同设置数值不变，采用后续 172552 版本。 |
| [reliability-round5-development-20261115-172552-446143](../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-followup-20261115-172901-913994](../../outputs/experiments/round05/runs/reliability-round5-followup-20261115-172901-913994/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [confidnet-literature-check](../../outputs/experiments/round06/runs/confidnet-literature-check) | 第六轮 | 辅助材料 | 已保存材料 | 不采用实验 manifest 格式 | 原补充材料、页图、文本及环境检查记录；不是实验模型。 |
| [confidnet-original-audit-20261115-203031-153265](../../outputs/experiments/round06/history/confidnet-original-audit-20261115-203031-153265) | 第六轮 | 失败／未完成归档 | 未完成 | 无最终产物 manifest | 旧 NumPy reshape 关键字不兼容；后续兼容层修正。 |
| [confidnet-original-audit-20261115-203131-845288](../../outputs/experiments/round06/history/confidnet-original-audit-20261115-203131-845288/summary.json) | 第六轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | CPU softmax／sigmoid 版本；最终采用全 GPU 指标输入版本。 |
| [confidnet-original-audit-20261115-204041-758282](../../outputs/experiments/round06/audits/confidnet-original-audit-20261115-204041-758282/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 完整 GPU 前向；原始指标核验，risk@90 与论文差异保留。 |
| [confidnet-r18-analysis-20261115-204711-132640](../../outputs/experiments/round06/analysis/confidnet-r18-analysis-20261115-204711-132640/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 六条件风险与 AUROC 图，已看图检查。 |
| [confidnet-r18-audit-20261115-204710-746466](../../outputs/experiments/round06/history/confidnet-r18-audit-20261115-204710-746466) | 第六轮 | 失败／未完成归档 | 未完成 | 无最终产物 manifest | GPU 与 CPU 除法逐位相等断言失败，最大舍入差 5.96e-8。 |
| [confidnet-r18-audit-20261115-204826-360430](../../outputs/experiments/round06/history/confidnet-r18-audit-20261115-204826-360430) | 第六轮 | 失败／未完成归档 | 未完成 | 无最终产物 manifest | 发现 Tensor／PIL 旋转边界像素差异；最终审计明确记录此限制。 |
| [confidnet-r18-audit-20261115-205111-007901](../../outputs/experiments/round06/audits/confidnet-r18-audit-20261115-205111-007901/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 选模／重载／指标／区间回放通过；Tensor 与 PIL 的像素差异已量化。 |
| [confidnet-r18-evaluation-20261115-204509-932949](../../outputs/experiments/round06/runs/confidnet-r18-evaluation-20261115-204509-932949/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 11 方法、六条件、2,000 次配对 bootstrap；均为已使用数据。 |
| [confidnet-r18-smoke-20261115-203245-988449](../../outputs/experiments/round06/history/confidnet-r18-smoke-20261115-203245-988449/summary.json) | 第六轮 | 试跑归档 | 已完成 | 产物 manifest 校验通过 | 各一轮头训练和微调；不用于正式结果。 |
| [confidnet-r18-train-20261115-203353-588203](../../outputs/experiments/round06/runs/confidnet-r18-train-20261115-203353-588203/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 500＋20 轮完成；头选 epoch102，微调选 epoch0，单 seed。 |
| [confidnet-upstream-release-v0.1.0](../../outputs/experiments/round06/runs/confidnet-upstream-release-v0.1.0) | 第六轮 | 辅助材料 | 已保存材料 | 不采用实验 manifest 格式 | 保留发布权重、配置与索引；SHA-256 和 CRC32 已校验。 |
| [rm-improvement-diagnosis-20261115-212017-213854](../../outputs/experiments/diagnostics/history/rm-improvement-diagnosis-20261115-212017-213854/summary.json) | 第六轮后诊断 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 连续覆盖率上界的早期版本，其余指标与采用版本一致。 |
| [rm-improvement-diagnosis-20261115-212532-925225](../../outputs/experiments/diagnostics/analysis/rm-improvement-diagnosis-20261115-212532-925225/summary.json) | 第六轮后诊断 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 剩余错误、互补性及两个固定特征方案的分组 CV；未升级主模型。 |
| [rm-cost-smoke-20261115-230552-287217](../../outputs/experiments/cost/history/rm-cost-smoke-20261115-230552-287217/trajectory.jsonl) | 工程成本补测 | 失败／未完成归档 | 失败 | 仅轨迹 | 划分 JSON 层级错误，修正后重跑；未进入正式计时。 |
| [rm-cost-smoke-20261115-230724-607197](../../outputs/experiments/cost/history/rm-cost-smoke-20261115-230724-607197/summary.json) | 工程成本补测 | 试跑归档 | 已完成 | 产物 manifest 校验通过 | 评分与计时流程 smoke，不用于正式速度结论。 |
| [rm-cost-benchmark-20261115-230804-236857](../../outputs/experiments/cost/runs/rm-cost-benchmark-20261115-230804-236857/summary.json) | 工程成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 四方法、三轮、2,640 次完整路径计时，质量沿用历史数据。 |
| [rm-cost-audit-20261115-230951-150259](../../outputs/experiments/cost/audits/rm-cost-audit-20261115-230951-150259/summary.json) | 工程成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 独立重算时延／吞吐／显存，核对来源和六条件历史质量。 |
| [rm-variants-cost-smoke-20261115-233439-194989](../../outputs/experiments/cost/history/rm-variants-cost-smoke-20261115-233439-194989/summary.json) | 早期 RM 成本补测 | 试跑归档 | 已完成 | 产物 manifest 校验通过 | 旧 RM／原型在线评分与计时流程 smoke。 |
| [rm-variants-cost-benchmark-20261115-233509-886703](../../outputs/experiments/cost/runs/rm-variants-cost-benchmark-20261115-233509-886703/summary.json) | 早期 RM 成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 八方法、三轮、5,280 次计时，无重训或新质量评估。 |
| [rm-variants-cost-audit-20261115-233820-637453](../../outputs/experiments/cost/audits/rm-variants-cost-audit-20261115-233820-637453/summary.json) | 早期 RM 成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 全部计时统计回放及 23 份来源检查。 |

## 2026-11-15 目录整理时的归档与移动

有效实验路径、模型和协议未改。失败目录只有轨迹且无复现链引用；下列文件移动前后 SHA-256 一致。

| 原路径 | 当前位置 |
| --- | --- |
| `docs/1903.12261v1.pdf` | [docs/references/1903.12261v1.pdf](../references/1903.12261v1.pdf) |
| `docs/1910.04851v2.pdf` | [docs/references/1910.04851v2.pdf](../references/1910.04851v2.pdf) |
| `docs/2211.15259v2.pdf` | [docs/references/2211.15259v2.pdf](../references/2211.15259v2.pdf) |
| `outputs/geometry-round1-20261115-123123-271625` | [outputs/_archive/failed/geometry-round1-20261115-123123-271625](../../outputs/experiments/round01/history/geometry-round1-20261115-123123-271625) |
| `outputs/reliability-round4-auxiliary-20261115-152129-983856` | [outputs/_archive/failed/reliability-round4-auxiliary-20261115-152129-983856](../../outputs/experiments/round04/history/reliability-round4-auxiliary-20261115-152129-983856) |
| `outputs/reliability-round4-external-20261115-153316-318096` | [outputs/_archive/failed/reliability-round4-external-20261115-153316-318096](../../outputs/experiments/round04/history/reliability-round4-external-20261115-153316-318096) |
| `outputs/reliability-round4-external-20261115-153448-729593` | [outputs/_archive/failed/reliability-round4-external-20261115-153448-729593](../../outputs/experiments/round04/history/reliability-round4-external-20261115-153448-729593) |
| `.chart-data-PjfLsl` | [outputs/_archive/chart-previews/.chart-data-PjfLsl](../../outputs/_archive/chart-previews/.chart-data-PjfLsl) |
| `.chart-data-qp6fEV` | [outputs/_archive/chart-previews/.chart-data-qp6fEV](../../outputs/_archive/chart-previews/.chart-data-qp6fEV) |
| `.chart-data-qUZczm` | [outputs/_archive/chart-previews/.chart-data-qUZczm](../../outputs/_archive/chart-previews/.chart-data-qUZczm) |

两个课程 ZIP 保持原样，仍是原正式实验的提交快照。后续探索与本次目录整理没有自动重打包。

## 第七轮 SDN 提前退出

| 目录／入口 | 用途 | 使用状态 | 完成记录 | 校验 |
| --- | --- | --- | --- | --- |
| [early-exit-round7-analysis-20261116-011308-505067](../../outputs/experiments/round07/analysis/early-exit-round7-analysis-20261116-011308-505067/summary.json) | 结果报告与图表 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010349-527431](../../outputs/experiments/round07/audits/early-exit-round7-audit-20261116-010349-527431/summary.json) | 独立审计 feasibility | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010356-445071](../../outputs/experiments/round07/audits/early-exit-round7-audit-20261116-010356-445071/summary.json) | 独立审计 training | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010403-597273](../../outputs/experiments/round07/audits/early-exit-round7-audit-20261116-010403-597273/summary.json) | 独立审计 development | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010410-576623](../../outputs/experiments/round07/audits/early-exit-round7-audit-20261116-010410-576623/summary.json) | 独立审计 check | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010419-727776](../../outputs/experiments/round07/history/early-exit-round7-audit-20261116-010419-727776/summary.json) | 独立审计 confirmation | 历史归档 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010524-515253](../../outputs/experiments/round07/audits/early-exit-round7-audit-20261116-010524-515253/summary.json) | 独立审计 confirmation | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010819-194812](../../outputs/experiments/round07/audits/early-exit-round7-audit-20261116-010819-194812/summary.json) | 独立审计 history | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-check-20261116-005945-510211](../../outputs/experiments/round07/runs/early-exit-round7-check-20261116-005945-510211/summary.json) | 一次性内部Check | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-confirmation-20261116-010057-111908](../../outputs/experiments/round07/runs/early-exit-round7-confirmation-20261116-010057-111908/summary.json) | 10,000张新增确认 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-development-20261116-005608-600403](../../outputs/experiments/round07/runs/early-exit-round7-development-20261116-005608-600403/summary.json) | Fit拟合与Policy固定选择 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-feasibility-20261116-004336-111830](../../outputs/experiments/round07/runs/early-exit-round7-feasibility-20261116-004336-111830/summary.json) | 无标签成本可行性 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-history-20261116-010301-826597](../../outputs/experiments/round07/runs/early-exit-round7-history-20261116-010301-826597/summary.json) | 冻结后19条件历史比较 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-smoke-20261116-004255-859391](../../outputs/experiments/round07/history/early-exit-round7-smoke-20261116-004255-859391/summary.json) | 短计时smoke（不作速度结论） | 试跑归档 | 已完成 | manifest通过 |
| [early-exit-round7-training-20261116-004442-922319](../../outputs/experiments/round07/runs/early-exit-round7-training-20261116-004442-922319/summary.json) | 六个固定25轮出口头 | 报告采用 | 已完成 | manifest通过 |

## 2026-11-16 归档与清理

32个旧运行归入superseded（20）、smoke（5）与failed（7）；两份被旧审计引用的输入保留原路径。移动映射与逐文件SHA-256见[runs.json](runs.json)的relocations，删除范围与恢复方式见[整理记录](shared/history/cleanup-20261116.md)。

| 目录／入口 | 用途 | 状态 |
| --- | --- | --- |
| [course-package-check](../../outputs/_archive/course-package-check/submission-replay-verified/summary.json) | 原复现包解包检查的15个独有文件 | 验证归档；未重打包 |


## 2026-11-18 课程构建与重复解包整理

当前成品和两个正式ZIP路径保留；30项移动共326个文件归档，1,437个已核对的ZIP副本／缓存文件删除，按逻辑大小释放1.505 GiB。实验登记仍为123项，3个B3历史／失败入口更新为归档路径；30项移动及逐文件摘要追加到runs.json的relocations，原有记录保留。

| 内容 | 当前位置 |
| --- | --- |
| 当前课程文件入口 | [course-delivery-20261117](../../outputs/course-delivery-20261117/README.md) |
| 旧构建、预览和候选ZIP | [course-builds/20261118](../../outputs/_archive/course-builds/20261118) |
| 候选／正式独有回放产物 | [candidate](../../outputs/_archive/course-package-check/20261118-candidate)、[final](../../outputs/_archive/course-package-check/20261118-final) |
| 本次逐文件计划与验证 | [plan](../../outputs/experiments/shared/history/cleanup-20261118/plan.json)、[verification](../../outputs/experiments/shared/history/cleanup-20261118/verification.json) |

[Proposal一页核对、清理范围及恢复说明](shared/history/cleanup-20261118.md)。历史审计内cwd不改写；需要原执行目录时从保留ZIP恢复重复文件，并将独有回放文件按映射复制回去。
