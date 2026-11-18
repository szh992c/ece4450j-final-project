# 实验与产物索引

[当前进度](../project-status.md) · [完整目录清单](inventory.md) · [机器可读登记表](runs.json) · [运行指南](../guides/running.md)

最新目录整理：[2026-11-18晚间记录](cleanup-20261118-evening.md)。归档1,029个旧课程构建／工具／包文件，删除136个核对一致的副本或缓存，释放175.82 MiB；2,673个保护文件摘要一致。当前一页英文Proposal、两人署名成品和35张检查预览留在course-delivery，旧中文包已归档。[文件夹说明](../guides/folders.md)列用途与恢复方法。较早1.505 GiB清理见[此前记录](cleanup-20261118.md)，实际个人贡献仍待补。

最新课程扩展：[B3三成员Ensemble结果](b3-ensemble-results.md)，seed43／44各200轮、13个历史条件、各方法自己的错误标签及配对区间；质量收益伴随三次前向成本。严格审计、一页Proposal／七分钟成品和两套解包回放见[课程交付](../course/README.md)，[新整理记录](cleanup-20261117.md)。B3采用版本、被替代评估、失败审计及交付检查已补入[完整清单](inventory.md)和[runs.json](runs.json)。

最新完成：[第九轮提前识错与拒答结果](round9-results.md)。D1 五折筛查通过，Policy 2%／5%／8%早拒都未达到 0.20 pp M 改善门槛，按[计划](round9-early-error-plan.md)停止；Check／历史确认／性能未执行。[运行产物](../../outputs/early-error-round9-20261116-170600/summary.json)、[独立审计](../../outputs/early-error-round9-audit-20261116-174900/summary.json)、[分析](../../outputs/early-error-round9-analysis-20261116-174900/summary.json)。

后续研究：[剪枝与拒答质量](../research/pruning-and-selective-quality.md)，核查动态跳块、跨出口复用、自蒸馏、选择性风险与通道剪枝。建议先分别检验增量信号与训练目标；没有新增实验运行或登记为合格候选。

最新补充：[第八轮完整指标复核与 early-stop 机制](round8-metric-confirmation.md)。固定阈值下 E-A 历史干净／受扰覆盖为 74.50%／56.82%；同 90% 接受预算没有证实超越正式 RM-Clean。全部原始计时与质量 bootstrap 重新回放，并新增独立指标公式核验。

最新已完成：[第八轮结果](round8-results.md)，产物见[独立运行目录](../../outputs/early-exit-round8-20261116-111742-084042/summary.json)。公平优化后E-A在开发／历史输入平均快17.87%／10.13%，未通过完整成本门槛；固定路由换回原A-LR减少历史风险退化，但不是新的独立确认。两版等价实现、失败记录、原始计时与完整bootstrap独立审计均保留。[执行计划](round8-cost-first-plan.md)

报告采用的输出与依赖保留原来的 `outputs/时间戳目录/`，因为配置、审计及冻结协议引用这些路径。被替代版本、试跑与已结束的失败／未完成目录归入 `outputs/_archive/`；仍被旧审计直接引用的两份输入继续保留原路径。下面列出报告实际采用的版本；“采用”指复现来源，不是性能排名。完整位置见[清单](inventory.md)与[本次整理记录](cleanup-20261116.md)。

已完成[第七轮实现与实验](round7-results.md)，包括六个 SDN 头、退出门控、末层 RM、Check、10,000 张一次性新增确认及独立审计。冻结候选实测加速，但新增确认的 M 风险超限，不升级正式 Demo。执行依据见[批准计划](round7-low-cost-plan.md)，命令与边界见[方法适配](round7-method-adaptation.md)。

已补充已有方法的[推理成本分析](reliability-cost-analysis.md)：[正式计时](../../outputs/rm-cost-benchmark-20261115-230804-236857/)与[独立核验](../../outputs/rm-cost-audit-20261115-230951-150259/)。这项运行不包含第七轮候选训练，质量数字沿用第六轮历史结果。

早期方案另有[八方法成本与文献核查](../research/rm-cost-and-prior-art.md)：[本轮计时](../../outputs/rm-variants-cost-benchmark-20261115-233509-886703/)及[统计回放](../../outputs/rm-variants-cost-audit-20261115-233820-637453/)。不同运行的时延需各自使用同轮基线，不将负载波动称为模型加速。

## 正式主实验与基础资产

| 用途 | 入口 |
| --- | --- |
| 主 ResNet-18，第 194 轮 | [训练目录](../../outputs/train-20261114-154340-749171/) |
| 完整性修正后的 Validation 缓存 | [20261114-202251](../../outputs/validation-baselines-20261114-202251-733905/) |
| 6,000 张干净 RM 训练特征 | [20261114-204959](../../outputs/reliability-train-20261114-204959-216744/) |
| RM-Clean／NoNorm MVP | [20261114-212830](../../outputs/rm-clean-mvp-20261114-212830-479925/) |
| 原增强 RM 与统一模型包 | [20261114-230651](../../outputs/rm-augmented-20261114-230651-475966/) |
| 正式冻结协议 | [final-protocol-v1.json](../../outputs/final-protocol-v1.json) |
| 13 万条正式预测 | [final-experiments](../../outputs/final-experiments-20261114-235920-226123/) |
| 正式图表与六类案例 | [final-analysis](../../outputs/final-analysis-20261115-002450-037160/) |
| 当前B3课程材料及两个ZIP | [course-delivery-20261117](../../outputs/course-delivery-20261117/)、[提交说明](../course/README.md)；[旧course-materials](../../outputs/course-materials/)保留历史版本 |

## 六轮探索

| 阶段 | 主要运行 | 审计／分析 | 报告 |
| --- | --- | --- | --- |
| 第一轮 | [原型／kNN](../../outputs/geometry-round1-20261115-123353-109561/) | [审计](../../outputs/geometry-audit-20261115-123725-090741/) | [结果](../geometry-round1-results.md) |
| 第二轮 | [A–D 模型](../../outputs/reliability-round2-20261115-135444-151748/) | [审计](../../outputs/reliability-round2-audit-20261115-135658-052839/) | [结果](../reliability-round2-results.md) |
| 第三轮 | [开发](../../outputs/reliability-round3-development-20261115-144608-113741/)、[CIFAR-10.1](../../outputs/reliability-round3-external-20261115-144901-075313/) | [开发审计](../../outputs/reliability-round3-audit-20261115-145327-945749/)、[外部审计](../../outputs/reliability-round3-audit-20261115-145327-868362/) | [结果](../reliability-round3-results.md) |
| 第四轮 | [非线性 CV](../../outputs/reliability-round4-nonlinear-20261115-152224-905566/)、[辅助 ResNet-20](../../outputs/reliability-round4-auxiliary-20261115-152324-474409/)、[融合与冻结](../../outputs/reliability-round4-finish-20261115-153056-846355/)、[CIFAR-10.2](../../outputs/reliability-round4-external-20261115-153734-369950/) | [CV／开发审计](../../outputs/reliability-round4-audit-20261115-153224-665387/)、[外部审计](../../outputs/reliability-round4-audit-20261115-153856-932264/)、[汇总图表](../../outputs/reliability-round4-analysis-20261115-153856-797887/) | [结果](../reliability-round4-results.md) |
| 第五轮 | [CV／开发与九个头](../../outputs/reliability-round5-development-20261115-172552-446143/)、[已见数据后续比较](../../outputs/reliability-round5-followup-20261115-172901-913994/) | [开发审计](../../outputs/reliability-round5-audit-20261115-173244-634367/)、[后续比较审计](../../outputs/reliability-round5-audit-20261115-173244-665368/)、[汇总图表](../../outputs/reliability-round5-analysis-20261115-173426-754623/) | [结果](round5-results.md) |
| 第六轮 | [ConfidNet 500＋20 轮训练](../../outputs/confidnet-r18-train-20261115-203353-588203/)、[11 方法×6 条件比较](../../outputs/confidnet-r18-evaluation-20261115-204509-932949/) | [作者发布模型核验](../../outputs/confidnet-original-audit-20261115-204041-758282/)、[审计](../../outputs/confidnet-r18-audit-20261115-205111-007901/)、[图表](../../outputs/confidnet-r18-analysis-20261115-204711-132640/) | [结果](round6-results.md) |

## 文件分别做什么

第六轮后的补充诊断：[RM 改进空间分析](rm-improvement-analysis.md)，产物见[诊断目录](../../outputs/rm-improvement-diagnosis-20261115-212532-925225/)。包括两个固定特征探针的分组 CV 和开发结果，不作为新的外部验证或主模型升级。

| 常见文件 | 内容 |
| --- | --- |
| `summary.json` | 完成状态、主要指标及检查摘要 |
| `config.json` | 设置、输入／源码摘要与来源路径 |
| `manifest.json` | 该次运行实际产物的 SHA-256 |
| `models.joblib`／`models.json` | RM、scaler 和参数；不同轮次的模型包结构不一定相同 |
| `best.pt`／`last.pt` | 主分类器或辅助分类器权重，不能互换 |
| `frozen-protocol.json` | 外部数据评估前固定的模型、阈值与摘要 |
| `records.npz`／`scores.npz`／`predictions.csv` | 逐图输入、分数、正确性和接受决定 |
| `bootstrap*.npz` | 配对抽样计数或指标数组 |
| `trajectory.jsonl` | 按时间记录的执行事件；失败目录可能只有此文件 |

没有 `summary.json` 不自动表示失败：早期基线审计使用 `audit.json`，课程目录使用 `package-summary.json`。完成记录也不等于新方法有效，应结合指标和对应报告。

## 归档与维护

归档包括 `superseded/`（被替代版本）、`smoke/`（试跑）、`failed/`（失败／未完成）、`course-package-check/`（复现包独有验证记录）、`course-builds/`（旧课程构建）、`course-packages/`（旧ZIP）、`tools/`（旧工具）和`chart-previews/`（课件缓存），均在本地`outputs/_archive/`。移动映射与逐文件SHA-256在[runs.json](runs.json)的`relocations`中；历史实验文件保持原字节，删除范围限于已核验的重复副本、下载副本与可再生成缓存。

本索引更新于 2026-11-18；它是人工登记，不是自动发现服务。后续实验完成后，应更新本页、`runs.json` 和进度总览。历史产物内部仍记录原路径；需要回放被移动的旧版本时，按[整理记录](cleanup-20261116.md)恢复依赖，不改写冻结配置或 manifest。
