# 实验与产物索引

第十四轮完整实验已完成：[五组 pipeline 与 STL 确认](round14/README.md)。C25-A 相对 MSP 的五组平均 M 差为 CINIC -0.6689 pp、STL 九类 -0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。 STL 原始单图相对完整 R1-A 平均节省 42.61%，相对 MSP 耗时 1.326 倍。CINIC 原始节省 98.10% 含一条与Windows睡眠对应的 22,303.5 秒请求，STL 原值另含原因未知的46.37秒请求。事后共同去除含超过1秒请求的块后，CINIC／STL 节省点数为 34.69%／38.33%，不替代正式区间或判据。 [独立复核](round14/review.md)与[归档／恢复](round14/archives-support.md)保存全部证据。

第十三轮历史结果：[按需辅助调用](round13/results.md)，开发选25%档位，valid质量／复验与三池成本全通过；主版M比MSP低0.598510pp，单图均值比完整R1节省38.04%／34.63%／29.65%，全部记录和区间独立核验。完整模型、数组及ZIP留在本地。[复核](round13/review.md)保留隔离规格轴额度失败、临时目录和凭证恢复记录，历史运行不改字节。

最新[方法与数据泄露审计](shared/data-leakage-audit-20261121.md)：重读74,000张旧原图与当前CINIC两阶段完整来源，发现旧跨集合近重复、Fit内3对跨CV折近重复和正式RM对旧Policy／Check的训练重叠；当前CINIC排重与路由阈值复核通过。审计、事后敏感性分析和完整pipeline seed建议分别记录，不能把多轮探索当作训练重复。

2026-11-19已[按实验实体分组](shared/directory-migration.md)，文档为`<ID>/README.md、plan.md、results.md、review.md`，输出为`outputs/experiments/<ID>/runs、audits、analysis、history`。时间戳名称／原冻结字节保留；旧路径兼容链接、[逻辑路径解析表](path-map.json)与[当前执行源码修订](execution-sources.json)分别记录。

历史[第十二轮结果](round12/results.md)：复用冻结R1模型与阈值，CINIC排重后69,373原图独立确认及44复验通过；主版M下降0.273880pp，95%差值区间［−0.362036，−0.189855］pp，完整成本与2,000次bootstrap独立复算。没有新增训练或LR拟合。原[第十一轮灰度失败](round11/results.md)及144项登记／279映射保留，该轮追加8项，当时为152项。当前217项登记与279条历史恢复映射见[runs.json](runs.json)，Demo和课程包沿用历史版本。

| 分组 | 导航 |
| --- | --- |
| 基础／正式主实验 | [baseline](baseline/README.md)、[main](main/README.md) |
| 第一至四轮 | [round01](round01/README.md)、[round02](round02/README.md)、[round03](round03/README.md)、[round04](round04/README.md) |
| 第五至八轮 | [round05](round05/README.md)、[round06](round06/README.md)、[round07](round07/README.md)、[round08](round08/README.md) |
| 第九至十一轮 | [round09](round09/README.md)、[round10](round10/README.md)、[round11](round11/README.md) |
| 第十二轮独立确认 | [round12](round12/README.md) |
| 第十三轮按需辅助调用 | [round13](round13/README.md) |
| 第十四轮五组训练与STL确认 | [round14](round14/README.md) |
| Ensemble／诊断／成本／共享 | [b3-ensemble](b3-ensemble/README.md)、[diagnostics](diagnostics/README.md)、[cost](cost/README.md)、[shared](shared/README.md) |

[当前进度](../project-status.md) · [完整目录清单](inventory.md) · [机器可读登记表](runs.json) · [运行指南](../guides/running.md)

最新完成：[第十轮跨层统一评分](round10/results.md)。16维LR未改善M，B2/B3缺完整合格五折，按[批准计划](round10/plan.md)停于Fit；原图分组、训练内选轮、全部曲线及独立审计保留。[运行](../../outputs/experiments/round10/runs/cross-layer-round10-20261119-003000/summary.json)、[审计](../../outputs/experiments/round10/audits/cross-layer-round10-audit-20261119-delivery/audit.json)、[图表](../../outputs/experiments/round10/analysis/cross-layer-round10-analysis-20261119-delivery/analysis.json)。未执行CINIC确认或成本。

最新仓库整理：[2026-11-22发布前凭证](round14/repository/README.md)记录206个文件的原生移动、临时材料收拢、217项登记与核验入口。[维护指南](../guides/maintenance.md)说明封存边界与发布检查。

历史[2026-11-18晚间整理](shared/history/cleanup-20261118-evening.md)归档1,029个旧课程构建／工具／包文件，删除136个核对一致的副本或缓存，释放175.82 MiB；2,673个保护文件摘要一致。一页英文Proposal、两人署名成品和35张检查预览留在course-delivery，旧中文包已归档。[文件夹说明](../guides/folders.md)列用途与恢复方法。较早1.505 GiB清理见[此前记录](shared/history/cleanup-20261118.md)，实际个人贡献仍待补。

最新课程扩展：[B3三成员Ensemble结果](b3-ensemble/results.md)，seed43／44各200轮、13个历史条件、各方法自己的错误标签及配对区间；质量收益伴随三次前向成本。严格审计、一页Proposal／七分钟成品和两套解包回放见[课程交付](../course/README.md)，[新整理记录](shared/history/cleanup-20261117.md)。B3采用版本、被替代评估、失败审计及交付检查已补入[完整清单](inventory.md)和[runs.json](runs.json)。

最新完成：[第九轮提前识错与拒答结果](round09/results.md)。D1 五折筛查通过，Policy 2%／5%／8%早拒都未达到 0.20 pp M 改善门槛，按[计划](round09/plan.md)停止；Check／历史确认／性能未执行。[运行产物](../../outputs/experiments/round09/runs/early-error-round9-20261116-170600/summary.json)、[独立审计](../../outputs/experiments/round09/audits/early-error-round9-audit-20261116-174900/summary.json)、[分析](../../outputs/experiments/round09/analysis/early-error-round9-analysis-20261116-174900/summary.json)。

后续研究：[剪枝与拒答质量](../research/pruning-and-selective-quality.md)，核查动态跳块、跨出口复用、自蒸馏、选择性风险与通道剪枝。建议先分别检验增量信号与训练目标；没有新增实验运行或登记为合格候选。

最新补充：[第八轮完整指标复核与 early-stop 机制](round08/round8-metric-confirmation.md)。固定阈值下 E-A 历史干净／受扰覆盖为 74.50%／56.82%；同 90% 接受预算没有证实超越正式 RM-Clean。全部原始计时与质量 bootstrap 重新回放，并新增独立指标公式核验。

最新已完成：[第八轮结果](round08/results.md)，产物见[独立运行目录](../../outputs/experiments/round08/runs/early-exit-round8-20261116-111742-084042/summary.json)。公平优化后E-A在开发／历史输入平均快17.87%／10.13%，未通过完整成本门槛；固定路由换回原A-LR减少历史风险退化，但不是新的独立确认。两版等价实现、失败记录、原始计时与完整bootstrap独立审计均保留。[执行计划](round08/plan.md)

正式输出集中在`outputs/experiments/<ID>/`，旧`outputs/时间戳目录/`通过兼容链接和逻辑路径摘要供历史配置访问。试跑、失败与被替代版本归入所属实验history；旧课程／工具归档仍在`outputs/_archive/`。下面列出报告实际采用的版本；“采用”指复现来源，当前路径见[清单](inventory.md)。

已完成[第七轮实现与实验](round07/results.md)，包括六个 SDN 头、退出门控、末层 RM、Check、10,000 张一次性新增确认及独立审计。冻结候选实测加速，但新增确认的 M 风险超限，不升级正式 Demo。执行依据见[批准计划](round07/plan.md)，命令与边界见[方法适配](round07/round7-method-adaptation.md)。

已补充已有方法的[推理成本分析](cost/results.md)：[正式计时](../../outputs/experiments/cost/runs/rm-cost-benchmark-20261115-230804-236857)与[独立核验](../../outputs/experiments/cost/audits/rm-cost-audit-20261115-230951-150259)。这项运行不包含第七轮候选训练，质量数字沿用第六轮历史结果。

早期方案另有[八方法成本与文献核查](../research/rm-cost-and-prior-art.md)：[本轮计时](../../outputs/experiments/cost/runs/rm-variants-cost-benchmark-20261115-233509-886703)及[统计回放](../../outputs/experiments/cost/audits/rm-variants-cost-audit-20261115-233820-637453)。不同运行的时延需各自使用同轮基线，不将负载波动称为模型加速。

## 正式主实验与基础资产

| 用途 | 入口 |
| --- | --- |
| 主 ResNet-18，第 194 轮 | [训练目录](../../outputs/experiments/baseline/runs/train-20261114-154340-749171) |
| 完整性修正后的 Validation 缓存 | [20261114-202251](../../outputs/experiments/baseline/runs/validation-baselines-20261114-202251-733905) |
| 6,000 张干净 RM 训练特征 | [20261114-204959](../../outputs/experiments/baseline/runs/reliability-train-20261114-204959-216744) |
| RM-Clean／NoNorm MVP | [20261114-212830](../../outputs/experiments/baseline/runs/rm-clean-mvp-20261114-212830-479925) |
| 原增强 RM 与统一模型包 | [20261114-230651](../../outputs/experiments/baseline/runs/rm-augmented-20261114-230651-475966) |
| 正式冻结协议 | [final-protocol-v1.json](../../outputs/experiments/main/runs/final-protocol-v1.json) |
| 13 万条正式预测 | [final-experiments](../../outputs/experiments/main/runs/final-experiments-20261114-235920-226123) |
| 正式图表与六类案例 | [final-analysis](../../outputs/experiments/main/analysis/final-analysis-20261115-002450-037160) |
| 当前B3课程材料及两个ZIP | [course-delivery-20261117](../../outputs/course-delivery-20261117)、[提交说明](../course/README.md)；[旧course-materials](../../outputs/course-materials)保留历史版本 |

## 六轮探索

| 阶段 | 主要运行 | 审计／分析 | 报告 |
| --- | --- | --- | --- |
| 第一轮 | [原型／kNN](../../outputs/experiments/round01/runs/geometry-round1-20261115-123353-109561) | [审计](../../outputs/experiments/round01/audits/geometry-audit-20261115-123725-090741) | [结果](round01/results.md) |
| 第二轮 | [A–D 模型](../../outputs/experiments/round02/runs/reliability-round2-20261115-135444-151748) | [审计](../../outputs/experiments/round02/audits/reliability-round2-audit-20261115-135658-052839) | [结果](round02/results.md) |
| 第三轮 | [开发](../../outputs/experiments/round03/runs/reliability-round3-development-20261115-144608-113741)、[CIFAR-10.1](../../outputs/experiments/round03/runs/reliability-round3-external-20261115-144901-075313) | [开发审计](../../outputs/experiments/round03/audits/reliability-round3-audit-20261115-145327-945749)、[外部审计](../../outputs/experiments/round03/audits/reliability-round3-audit-20261115-145327-868362) | [结果](round03/results.md) |
| 第四轮 | [非线性 CV](../../outputs/experiments/round04/runs/reliability-round4-nonlinear-20261115-152224-905566)、[辅助 ResNet-20](../../outputs/experiments/round04/runs/reliability-round4-auxiliary-20261115-152324-474409)、[融合与冻结](../../outputs/experiments/round04/runs/reliability-round4-finish-20261115-153056-846355)、[CIFAR-10.2](../../outputs/experiments/round04/runs/reliability-round4-external-20261115-153734-369950) | [CV／开发审计](../../outputs/experiments/round04/audits/reliability-round4-audit-20261115-153224-665387)、[外部审计](../../outputs/experiments/round04/audits/reliability-round4-audit-20261115-153856-932264)、[汇总图表](../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887) | [结果](round04/results.md) |
| 第五轮 | [CV／开发与九个头](../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143)、[已见数据后续比较](../../outputs/experiments/round05/runs/reliability-round5-followup-20261115-172901-913994) | [开发审计](../../outputs/experiments/round05/audits/reliability-round5-audit-20261115-173244-634367)、[后续比较审计](../../outputs/experiments/round05/audits/reliability-round5-audit-20261115-173244-665368)、[汇总图表](../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623) | [结果](round05/results.md) |
| 第六轮 | [ConfidNet 500＋20 轮训练](../../outputs/experiments/round06/runs/confidnet-r18-train-20261115-203353-588203)、[11 方法×6 条件比较](../../outputs/experiments/round06/runs/confidnet-r18-evaluation-20261115-204509-932949) | [作者发布模型核验](../../outputs/experiments/round06/audits/confidnet-original-audit-20261115-204041-758282)、[审计](../../outputs/experiments/round06/audits/confidnet-r18-audit-20261115-205111-007901)、[图表](../../outputs/experiments/round06/analysis/confidnet-r18-analysis-20261115-204711-132640) | [结果](round06/results.md) |

## 文件分别做什么

第六轮后的补充诊断：[RM 改进空间分析](diagnostics/results.md)，产物见[诊断目录](../../outputs/experiments/diagnostics/analysis/rm-improvement-diagnosis-20261115-212532-925225)。包括两个固定特征探针的分组 CV 和开发结果，不作为新的外部验证或主模型升级。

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

本索引更新于2026-11-19。历史产物内部保留原逻辑路径，现通过兼容链接或逻辑路径＋预期SHA-256解析新实体；不改写冻结配置或manifest。后续新增产物更新本页、登记及当前状态，失败／替代版本使用所属history。
