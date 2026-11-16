# 实验产物完整清单

更新日期：2026-11-16，含第九轮提前识错、独立审计与失败记录，共 105 项登记。**报告采用表示复现来源，不表示该方法性能最好。**

[实验索引](README.md) · [机器可读登记表](runs.json) · [当前进度](../project-status.md)

| 目录／入口 | 阶段 | 使用状态 | 完成记录 | 本次产物校验 | 说明 |
| --- | --- | --- | --- | --- | --- |
| [early-error-round9-20261116-170600](../../outputs/early-error-round9-20261116-170600/summary.json) | 第九轮 | 报告采用 | 已完成，Policy未通过 | 53项manifest与独立复算通过 | 11次LR、四个早拒份额；未进入Check或性能。 |
| [early-error-round9-audit-20261116-174900](../../outputs/early-error-round9-audit-20261116-174900/summary.json) | 第九轮 | 报告采用 | 已完成 | manifest核验通过 | 独立重算来源、标签、训练scaler/LR、全部指标与Policy门槛。 |
| [early-error-round9-analysis-20261116-174900](../../outputs/early-error-round9-analysis-20261116-174900/summary.json) | 第九轮 | 报告采用 | 已完成 | manifest核验通过 | 完整基线、12,000条逐图模拟决定与图表；无新推理。 |
| [early-error-round9-audit-20261116-173600](../../outputs/_archive/superseded/early-error-round9-audit-20261116-173600/summary.json) | 第九轮 | 历史归档 | 已完成 | manifest核验通过 | 修正家族分析与协议来源保护前的独立核验。 |
| [early-error-round9-analysis-20261116-173600](../../outputs/_archive/superseded/early-error-round9-analysis-20261116-173600/summary.json) | 第九轮 | 历史归档 | 已完成 | manifest核验通过 | 本轮D1数值正确；最终版支持按家族分析并绑定协议来源。 |
| [early-error-round9-audit-20261116-172500](../../outputs/_archive/superseded/early-error-round9-audit-20261116-172500/summary.json) | 第九轮 | 历史归档 | 已完成 | manifest核验通过 | 首版统计核验；最终版补充当前源码差异边界。 |
| [early-error-round9-20261116-165600](../../outputs/_archive/failed/early-error-round9-20261116-165600/trajectory.jsonl) | 第九轮 | 失败／未完成归档 | 失败，未拟合模型 | trajectory保留 | 首次Fit子集CUDA批次变化引发数值差。 |
| [early-error-round9-20261116-165900](../../outputs/_archive/failed/early-error-round9-20261116-165900/trajectory.jsonl) | 第九轮 | 失败／未完成归档 | 未完成，未拟合模型 | trajectory保留 | 末事件为feature_batch，无终止失败事件；固定乱序ID／受扰float32处理修正前，不计入正式数量。 |
| [early-exit-metric-confirmation-20261116-v2](../../outputs/early-exit-metric-confirmation-20261116-v2/summary.json) | 第八轮完整指标确认 | 报告采用 | 已完成 | manifest 校验通过 | 全部旧 bootstrap／来源通过；无新推理或独立确认 |
| [early-exit-metric-audit-20261116-final](../../outputs/early-exit-metric-audit-20261116-final/summary.json) | 第八轮完整指标确认 | 报告采用 | 已完成 | manifest 校验通过 | 320,000 条指标与实际决定核验；新增2,000次配对bootstrap |
| [early-exit-metric-confirmation-20261116](../../outputs/_archive/failed/early-exit-metric-confirmation-20261116/) | 第八轮完整指标确认 | 失败／未完成归档 | 失败，未纳入正式统计 | 部分输出，无完成manifest | Trajectory 参数误用，保留部分 RM 缓存 |
| [early-exit-metric-confirmation-20261116-full](../../outputs/early-exit-metric-confirmation-20261116-full/summary.json) | 第八轮完整指标确认 | 历史保留 | 已完成，审查后替换 | manifest 校验通过 | 同分曲线与统计边界修正前的版本 |
| [early-exit-metric-audit-20261116](../../outputs/_archive/superseded/early-exit-metric-audit-20261116/summary.json) | 第八轮完整指标确认 | 历史归档 | 已完成，审查后替换 | manifest 校验通过 | 未包含最终评分重算与统计边界修正 |
| [early-exit-metric-audit-20261116-v2](../../outputs/_archive/superseded/early-exit-metric-audit-20261116-v2/summary.json) | 第八轮完整指标确认 | 历史归档 | 已完成，元数据修正后替换 | manifest 校验通过 | 数值检查通过；final目录更正pooled来源元数据 |
| [early-exit-round8-20261116-111742-084042](../../outputs/early-exit-round8-20261116-111742-084042/summary.json) | 第八轮 | 报告采用 | 已完成，成本未通过 | 父目录／worker manifest 与独立回放通过 | 两版等价优化与固定路由诊断；无新增确认，保留失败记录。 |
| [augmentation-design-20261114-225435](../../outputs/augmentation-design-20261114-225435/settings.json) | 基础 | 报告采用 | 已保存材料 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [baseline-audit-20261114-200444-035629](../../outputs/_archive/superseded/baseline-audit-20261114-200444-035629/audit.json) | 基础／支持 | 历史归档 | 已完成 | 未采用统一 manifest 格式 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [baseline-audit-20261114-202433-921169](../../outputs/baseline-audit-20261114-202433-921169/audit.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [course-materials](../../outputs/course-materials/package-summary.json) | 课程交付 | 报告采用 | 已保存材料 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [course-tools](../../outputs/course-tools) | 基础／支持 | 辅助工具 | 工具目录 | 未采用统一 manifest 格式 | 课程文档／课件构建依赖，不是实验结果。 |
| [demo-verification-20261115-002147-034575](../../outputs/_archive/superseded/demo-verification-20261115-002147-034575/summary.json) | 正式主实验 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [demo-verification-20261115-002923-990627](../../outputs/demo-verification-20261115-002923-990627/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [final-analysis-20261115-000605-801215](../../outputs/_archive/superseded/final-analysis-20261115-000605-801215/summary.json) | 正式主实验 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [final-analysis-20261115-002450-037160](../../outputs/final-analysis-20261115-002450-037160/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [final-audit-20261115-002601-571285](../../outputs/final-audit-20261115-002601-571285/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [final-experiments-20261114-235920-226123](../../outputs/final-experiments-20261114-235920-226123/summary.json) | 正式主实验 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [geometry-audit-20261115-123532-266525](../../outputs/_archive/superseded/geometry-audit-20261115-123532-266525/summary.json) | 第一轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [geometry-audit-20261115-123725-090741](../../outputs/geometry-audit-20261115-123725-090741/summary.json) | 第一轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [geometry-round1-20261115-123225-092554](../../outputs/_archive/superseded/geometry-round1-20261115-123225-092554/summary.json) | 第一轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [geometry-round1-20261115-123353-109561](../../outputs/geometry-round1-20261115-123353-109561/summary.json) | 第一轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-diagnostics-20261114-232701-361903](../../outputs/_archive/superseded/reliability-diagnostics-20261114-232701-361903/summary.json) | 基础／支持 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [reliability-diagnostics-20261114-233500-612119](../../outputs/reliability-diagnostics-20261114-233500-612119/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round2-20261115-135444-151748](../../outputs/reliability-round2-20261115-135444-151748/summary.json) | 第二轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round2-audit-20261115-135658-052839](../../outputs/reliability-round2-audit-20261115-135658-052839/summary.json) | 第二轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-audit-20261115-144811-370170](../../outputs/_archive/superseded/reliability-round3-audit-20261115-144811-370170/summary.json) | 第三轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 被补齐历史缓存完整性检查后的两份审计替代。 |
| [reliability-round3-audit-20261115-144959-733928](../../outputs/_archive/superseded/reliability-round3-audit-20261115-144959-733928/summary.json) | 第三轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 被补齐历史缓存完整性检查后的两份审计替代。 |
| [reliability-round3-audit-20261115-145327-868362](../../outputs/reliability-round3-audit-20261115-145327-868362/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-audit-20261115-145327-945749](../../outputs/reliability-round3-audit-20261115-145327-945749/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-development-20261115-144608-113741](../../outputs/reliability-round3-development-20261115-144608-113741/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round3-external-20261115-144901-075313](../../outputs/reliability-round3-external-20261115-144901-075313/summary.json) | 第三轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-analysis-20261115-153856-797887](../../outputs/reliability-round4-analysis-20261115-153856-797887/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-audit-20261115-153224-665387](../../outputs/reliability-round4-audit-20261115-153224-665387/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-audit-20261115-153856-932264](../../outputs/reliability-round4-audit-20261115-153856-932264/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-auxiliary-20261115-152324-474409](../../outputs/reliability-round4-auxiliary-20261115-152324-474409/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-external-20261115-153734-369950](../../outputs/reliability-round4-external-20261115-153734-369950/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-finish-20261115-153056-846355](../../outputs/reliability-round4-finish-20261115-153056-846355/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-round4-nonlinear-20261115-151850-177482](../../outputs/_archive/superseded/reliability-round4-nonlinear-20261115-151850-177482/summary.json) | 第四轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 补齐诊断字段和输入摘要前的运行；数值相同，采用后续 152224 版本。 |
| [reliability-round4-nonlinear-20261115-152224-905566](../../outputs/reliability-round4-nonlinear-20261115-152224-905566/summary.json) | 第四轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [reliability-train-20261114-204959-216744](../../outputs/reliability-train-20261114-204959-216744/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [rm-augmented-20261114-230651-475966](../../outputs/rm-augmented-20261114-230651-475966/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [rm-clean-mvp-20261114-211955-308506](../../outputs/_archive/superseded/rm-clean-mvp-20261114-211955-308506/summary.json) | 基础／支持 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [rm-clean-mvp-20261114-212830-479925](../../outputs/rm-clean-mvp-20261114-212830-479925/summary.json) | 基础 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [smoke-20261113-195101-823499](../../outputs/smoke-20261113-195101-823499/summary.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [smoke-20261113-195535-785094](../../outputs/_archive/smoke/smoke-20261113-195535-785094/summary.json) | 基础／支持 | 试跑归档 | 已完成 | 未采用统一 manifest 格式 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [train-20261114-154340-749171](../../outputs/train-20261114-154340-749171/summary.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [validation-baselines-20261114-194944-904381](../../outputs/validation-baselines-20261114-194944-904381/summary.json) | 基础／支持 | 历史保留 | 已完成 | 未采用统一 manifest 格式 | 早期产物；当前结果以同阶段报告采用目录为准。 |
| [validation-baselines-20261114-202251-733905](../../outputs/validation-baselines-20261114-202251-733905/summary.json) | 基础 | 报告采用 | 已完成 | 未采用统一 manifest 格式 | 本阶段报告采用的复现来源；不代表模型性能最佳。 |
| [geometry-round1-20261115-123123-271625](../../outputs/_archive/failed/geometry-round1-20261115-123123-271625/trajectory.jsonl) | 第一轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round4-auxiliary-20261115-152129-983856](../../outputs/_archive/failed/reliability-round4-auxiliary-20261115-152129-983856/trajectory.jsonl) | 第四轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round4-external-20261115-153316-318096](../../outputs/_archive/failed/reliability-round4-external-20261115-153316-318096/trajectory.jsonl) | 第四轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round4-external-20261115-153448-729593](../../outputs/_archive/failed/reliability-round4-external-20261115-153448-729593/trajectory.jsonl) | 第四轮 | 失败归档 | 失败 | 未采用统一 manifest 格式 | 仅保留失败轨迹，不用于结果比较。 |
| [reliability-round5-analysis-20261115-173426-754623](../../outputs/reliability-round5-analysis-20261115-173426-754623/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-audit-20261115-172902-002512](../../outputs/_archive/superseded/reliability-round5-audit-20261115-172902-002512/summary.json) | 第五轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 条件集合、尺度与完整候选集合检查补齐前的早期审计，采用后续 173244 版本。 |
| [reliability-round5-audit-20261115-173244-634367](../../outputs/reliability-round5-audit-20261115-173244-634367/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-audit-20261115-173244-665368](../../outputs/reliability-round5-audit-20261115-173244-665368/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-development-20261115-172015-478587](../../outputs/_archive/superseded/reliability-round5-development-20261115-172015-478587/summary.json) | 第五轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 零接受家族字段修复前的早期运行；修复后同设置数值不变，采用后续 172552 版本。 |
| [reliability-round5-development-20261115-172552-446143](../../outputs/reliability-round5-development-20261115-172552-446143/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [reliability-round5-followup-20261115-172901-913994](../../outputs/reliability-round5-followup-20261115-172901-913994/summary.json) | 第五轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 本轮完整表示头对照的报告复现来源；不表示性能最佳。 |
| [confidnet-literature-check](../../outputs/confidnet-literature-check) | 第六轮 | 辅助材料 | 已保存材料 | 不采用实验 manifest 格式 | 原补充材料、页图、文本及环境检查记录；不是实验模型。 |
| [confidnet-original-audit-20261115-203031-153265](../../outputs/_archive/failed/confidnet-original-audit-20261115-203031-153265) | 第六轮 | 失败／未完成归档 | 未完成 | 无最终产物 manifest | 旧 NumPy reshape 关键字不兼容；后续兼容层修正。 |
| [confidnet-original-audit-20261115-203131-845288](../../outputs/_archive/superseded/confidnet-original-audit-20261115-203131-845288/summary.json) | 第六轮 | 历史归档 | 已完成 | 产物 manifest 校验通过 | CPU softmax／sigmoid 版本；最终采用全 GPU 指标输入版本。 |
| [confidnet-original-audit-20261115-204041-758282](../../outputs/confidnet-original-audit-20261115-204041-758282/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 完整 GPU 前向；原始指标核验，risk@90 与论文差异保留。 |
| [confidnet-r18-analysis-20261115-204711-132640](../../outputs/confidnet-r18-analysis-20261115-204711-132640/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 六条件风险与 AUROC 图，已看图检查。 |
| [confidnet-r18-audit-20261115-204710-746466](../../outputs/_archive/failed/confidnet-r18-audit-20261115-204710-746466) | 第六轮 | 失败／未完成归档 | 未完成 | 无最终产物 manifest | GPU 与 CPU 除法逐位相等断言失败，最大舍入差 5.96e-8。 |
| [confidnet-r18-audit-20261115-204826-360430](../../outputs/_archive/failed/confidnet-r18-audit-20261115-204826-360430) | 第六轮 | 失败／未完成归档 | 未完成 | 无最终产物 manifest | 发现 Tensor／PIL 旋转边界像素差异；最终审计明确记录此限制。 |
| [confidnet-r18-audit-20261115-205111-007901](../../outputs/confidnet-r18-audit-20261115-205111-007901/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 选模／重载／指标／区间回放通过；Tensor 与 PIL 的像素差异已量化。 |
| [confidnet-r18-evaluation-20261115-204509-932949](../../outputs/confidnet-r18-evaluation-20261115-204509-932949/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 11 方法、六条件、2,000 次配对 bootstrap；均为已使用数据。 |
| [confidnet-r18-smoke-20261115-203245-988449](../../outputs/_archive/smoke/confidnet-r18-smoke-20261115-203245-988449/summary.json) | 第六轮 | 试跑归档 | 已完成 | 产物 manifest 校验通过 | 各一轮头训练和微调；不用于正式结果。 |
| [confidnet-r18-train-20261115-203353-588203](../../outputs/confidnet-r18-train-20261115-203353-588203/summary.json) | 第六轮 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 500＋20 轮完成；头选 epoch102，微调选 epoch0，单 seed。 |
| [confidnet-upstream-release-v0.1.0](../../outputs/confidnet-upstream-release-v0.1.0) | 第六轮 | 辅助材料 | 已保存材料 | 不采用实验 manifest 格式 | 保留发布权重、配置与索引；SHA-256 和 CRC32 已校验。 |
| [rm-improvement-diagnosis-20261115-212017-213854](../../outputs/_archive/superseded/rm-improvement-diagnosis-20261115-212017-213854/summary.json) | 第六轮后诊断 | 历史归档 | 已完成 | 产物 manifest 校验通过 | 连续覆盖率上界的早期版本，其余指标与采用版本一致。 |
| [rm-improvement-diagnosis-20261115-212532-925225](../../outputs/rm-improvement-diagnosis-20261115-212532-925225/summary.json) | 第六轮后诊断 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 剩余错误、互补性及两个固定特征方案的分组 CV；未升级主模型。 |
| [rm-cost-smoke-20261115-230552-287217](../../outputs/_archive/failed/rm-cost-smoke-20261115-230552-287217/trajectory.jsonl) | 工程成本补测 | 失败／未完成归档 | 失败 | 仅轨迹 | 划分 JSON 层级错误，修正后重跑；未进入正式计时。 |
| [rm-cost-smoke-20261115-230724-607197](../../outputs/_archive/smoke/rm-cost-smoke-20261115-230724-607197/summary.json) | 工程成本补测 | 试跑归档 | 已完成 | 产物 manifest 校验通过 | 评分与计时流程 smoke，不用于正式速度结论。 |
| [rm-cost-benchmark-20261115-230804-236857](../../outputs/rm-cost-benchmark-20261115-230804-236857/summary.json) | 工程成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 四方法、三轮、2,640 次完整路径计时，质量沿用历史数据。 |
| [rm-cost-audit-20261115-230951-150259](../../outputs/rm-cost-audit-20261115-230951-150259/summary.json) | 工程成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 独立重算时延／吞吐／显存，核对来源和六条件历史质量。 |
| [rm-variants-cost-smoke-20261115-233439-194989](../../outputs/_archive/smoke/rm-variants-cost-smoke-20261115-233439-194989/summary.json) | 早期 RM 成本补测 | 试跑归档 | 已完成 | 产物 manifest 校验通过 | 旧 RM／原型在线评分与计时流程 smoke。 |
| [rm-variants-cost-benchmark-20261115-233509-886703](../../outputs/rm-variants-cost-benchmark-20261115-233509-886703/summary.json) | 早期 RM 成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 八方法、三轮、5,280 次计时，无重训或新质量评估。 |
| [rm-variants-cost-audit-20261115-233820-637453](../../outputs/rm-variants-cost-audit-20261115-233820-637453/summary.json) | 早期 RM 成本补测 | 报告采用 | 已完成 | 产物 manifest 校验通过 | 全部计时统计回放及 23 份来源检查。 |

## 2026-11-15 目录整理时的归档与移动

有效实验路径、模型和协议未改。失败目录只有轨迹且无复现链引用；下列文件移动前后 SHA-256 一致。

| 原路径 | 当前位置 |
| --- | --- |
| `docs/1903.12261v1.pdf` | [docs/references/1903.12261v1.pdf](../../docs/references/1903.12261v1.pdf) |
| `docs/1910.04851v2.pdf` | [docs/references/1910.04851v2.pdf](../../docs/references/1910.04851v2.pdf) |
| `docs/2211.15259v2.pdf` | [docs/references/2211.15259v2.pdf](../../docs/references/2211.15259v2.pdf) |
| `outputs/geometry-round1-20261115-123123-271625` | [outputs/_archive/failed/geometry-round1-20261115-123123-271625](../../outputs/_archive/failed/geometry-round1-20261115-123123-271625) |
| `outputs/reliability-round4-auxiliary-20261115-152129-983856` | [outputs/_archive/failed/reliability-round4-auxiliary-20261115-152129-983856](../../outputs/_archive/failed/reliability-round4-auxiliary-20261115-152129-983856) |
| `outputs/reliability-round4-external-20261115-153316-318096` | [outputs/_archive/failed/reliability-round4-external-20261115-153316-318096](../../outputs/_archive/failed/reliability-round4-external-20261115-153316-318096) |
| `outputs/reliability-round4-external-20261115-153448-729593` | [outputs/_archive/failed/reliability-round4-external-20261115-153448-729593](../../outputs/_archive/failed/reliability-round4-external-20261115-153448-729593) |
| `.chart-data-PjfLsl` | [outputs/_archive/chart-previews/.chart-data-PjfLsl](../../outputs/_archive/chart-previews/.chart-data-PjfLsl) |
| `.chart-data-qp6fEV` | [outputs/_archive/chart-previews/.chart-data-qp6fEV](../../outputs/_archive/chart-previews/.chart-data-qp6fEV) |
| `.chart-data-qUZczm` | [outputs/_archive/chart-previews/.chart-data-qUZczm](../../outputs/_archive/chart-previews/.chart-data-qUZczm) |

两个课程 ZIP 保持原样，仍是原正式实验的提交快照。后续探索与本次目录整理没有自动重打包。

## 第七轮 SDN 提前退出

| 目录／入口 | 用途 | 使用状态 | 完成记录 | 校验 |
| --- | --- | --- | --- | --- |
| [early-exit-round7-analysis-20261116-011308-505067](../../outputs/early-exit-round7-analysis-20261116-011308-505067/summary.json) | 结果报告与图表 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010349-527431](../../outputs/early-exit-round7-audit-20261116-010349-527431/summary.json) | 独立审计 feasibility | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010356-445071](../../outputs/early-exit-round7-audit-20261116-010356-445071/summary.json) | 独立审计 training | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010403-597273](../../outputs/early-exit-round7-audit-20261116-010403-597273/summary.json) | 独立审计 development | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010410-576623](../../outputs/early-exit-round7-audit-20261116-010410-576623/summary.json) | 独立审计 check | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010419-727776](../../outputs/_archive/superseded/early-exit-round7-audit-20261116-010419-727776/summary.json) | 独立审计 confirmation | 历史归档 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010524-515253](../../outputs/early-exit-round7-audit-20261116-010524-515253/summary.json) | 独立审计 confirmation | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-audit-20261116-010819-194812](../../outputs/early-exit-round7-audit-20261116-010819-194812/summary.json) | 独立审计 history | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-check-20261116-005945-510211](../../outputs/early-exit-round7-check-20261116-005945-510211/summary.json) | 一次性内部Check | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-confirmation-20261116-010057-111908](../../outputs/early-exit-round7-confirmation-20261116-010057-111908/summary.json) | 10,000张新增确认 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-development-20261116-005608-600403](../../outputs/early-exit-round7-development-20261116-005608-600403/summary.json) | Fit拟合与Policy固定选择 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-feasibility-20261116-004336-111830](../../outputs/early-exit-round7-feasibility-20261116-004336-111830/summary.json) | 无标签成本可行性 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-history-20261116-010301-826597](../../outputs/early-exit-round7-history-20261116-010301-826597/summary.json) | 冻结后19条件历史比较 | 报告采用 | 已完成 | manifest通过 |
| [early-exit-round7-smoke-20261116-004255-859391](../../outputs/_archive/smoke/early-exit-round7-smoke-20261116-004255-859391/summary.json) | 短计时smoke（不作速度结论） | 试跑归档 | 已完成 | manifest通过 |
| [early-exit-round7-training-20261116-004442-922319](../../outputs/early-exit-round7-training-20261116-004442-922319/summary.json) | 六个固定25轮出口头 | 报告采用 | 已完成 | manifest通过 |

## 2026-11-16 归档与清理

32个旧运行归入superseded（20）、smoke（5）与failed（7）；两份被旧审计引用的输入保留原路径。移动映射与逐文件SHA-256见[runs.json](runs.json)的relocations，删除范围与恢复方式见[整理记录](cleanup-20261116.md)。

| 目录／入口 | 用途 | 状态 |
| --- | --- | --- |
| [course-package-check](../../outputs/_archive/course-package-check/submission-replay-verified/summary.json) | 原复现包解包检查的15个独有文件 | 验证归档；未重打包 |
