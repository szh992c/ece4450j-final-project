# 实验进度总览

更新日期为 2026-12-02。本页汇总当前状态，各轮原方案、报告、模型和协议保持历史版本。

## 方法定位

第二十四轮把 Round 23 的预测拆成“答案”和“排序”：固定 SURE 分类答案，用冻结受扰 CE 给该答案的概率拒答。新增四类扰动的宏平均 risk@90 从 29.5463% 降到 27.9630%（−1.5899 pp，95% 区间 [−1.7940, −1.4005]），MSP≥0.95 错误从 1,985 降到 1,352，分类 accuracy 逐位不变；预设拒答门槛通过。它需要第二次主干前向，属于约两倍推理成本的后处理方案。`pair` 评分同样通过但只降 0.3278 pp。[协议](experiments/round24/plan.md) · [结果](experiments/round24/results.md)

第二十三轮新增扰动收尾实验冻结 SURE、受扰 CE、`pair` 和 `pair_asymmetric`。在新用的 impulse noise、snow、contrast、pixelate 上，`pair` 相对 SURE 的宏平均 risk@90 改善 1.023 pp（95% 配对区间 [−1.282, −0.759] pp），高置信错误也降低；但干净 accuracy 下降 0.700 pp，未通过 0.30 pp 保留门槛。受扰 CE 的 risk@90 改善更强（7.118 pp），但干净 accuracy 下降 0.550 pp，同样失败。`pair_asymmetric` 区间跨零。结论：排序方向有可迁移风险收益，但未满足工程保留门槛；受扰 CE 是更强的简单对照。[协议](experiments/round23/plan.md) · [结果](experiments/round23/results.md)

B3 固定答案评分对照已完成：排除主模型自评分使受扰平均 risk@90 上升 0.0861 pp（95% 配对区间 [+0.0153, +0.1962] pp）；尽管高置信错误拦截增加，全部错误新放行更多，预设保留条件未通过。[结果](experiments/b3-ensemble/score-variants/results.md)

第二十二轮测试单向同图排序：只让错误端接收排序梯度后，受扰 risk@90 相对双向排序两 seed 分别上升 1.5665／1.6235 pp（平均 +1.5950 pp，95% 配对区间 [+1.1256, +2.0813] pp），MSP≥0.95 的错误与错误率也劣化；预设工程门槛未通过。双向排序仍是本轮最佳，受扰 risk@90 12.2472%，优于原 SURE 15.4372%。历史 CIFAR-10-C 只作锁定后配对诊断。[协议](experiments/round22/plan.md) · [结果](experiments/round22/results.md)

Round 22 成本复测显示推理开销基本相同：2,600 个测试视图上 batch1 均值约 2.91–3.08 ms，batch128 吞吐约 7,126–7,269 img/s；训练峰值分配显存从 SURE 约 1.45 GiB 增至排序变体约 2.01 GiB。训练墙钟受恢复和运行环境影响明显，只作封存实测记录。[成本结果](experiments/round22/cost.md)

第二十一轮把第二十轮蒸馏出口的干净阈值从 30% 提高到 40%。四项质量保持检查通过，但受扰自然早退率只有 26.48%／27.11%，低于开发集估计的 63.37%–64.86% 加速所需率；batch 1 分别比完整 SURE 慢 9.53%／13.48%，预设保留门槛未通过。历史 CIFAR-10-C 只作锁定后配对诊断。[协议](experiments/round21/plan.md) · [结果](experiments/round21/results.md)

第二十轮用冻结 SURE 训练轻量 layer3 出口，对照普通早退、蒸馏早退和逻辑回归门控。E 相对 B 的受扰 AUROC 差为 −0.00388、risk@90 差为 +0.097 pp，两个 seed 的 batch 1 时延分别劣化 23.50%／35.49%；相对完整 SURE 的质量差也为负，预设保留门槛未通过。历史 CIFAR-10-C 只作锁定后配对诊断。[协议](experiments/round20/plan.md) · [结果](experiments/round20/results.md)

第十八轮在两个冻结 SURE 模型上比较 MSP、置信度回归头与内部特征回归头。12 个历史 CIFAR-10-C 条件的宏平均 AUROC 由 0.85979 升到 0.85995，risk@90 由 20.218% 升到 20.220%，扩展门槛未通过。[结果与复现](experiments/round18/README.md)

第十九轮在两种子固定协议中新增覆盖率排序、可微选择风险和联合选择头，并以去 CRL 作为归因对照。四组均未通过扩展门槛：可微选择风险的受扰 AUROC 提高到 0.88117，但 risk@90 增加 0.214 个百分点且区间跨零；覆盖率排序把 MSP ≥0.95 错误从 116 降到 15，代价是 risk@90 增加 1.908 个百分点、干净准确率下降 1.50 个百分点；联合选择头的风险排序退化。历史 CIFAR-10-C 只作锁定后的诊断，不改变通过判断。[固定协议](experiments/round19/plan.md) · [完整结果](experiments/round19/results.md)

C25-A 为已经完成五组评价的项目按需辅助方案，实测收益有限，最终主方法待进一步验证。SURE 保留为有来源引用的文献 baseline，其原算法贡献归作者，项目记录适配、训练与对照评价。第十七轮的受扰监督和正确性定向排序属于项目组合改进探索，完整组合未通过固定门槛，仅同图正确性排序有两种子小规模正向结果。已有模块、组合设计与实验结论按具体来源和证据归属。[按需辅助结果](experiments/round14/README.md) · [SURE 来源与组合先例](research/sure-extensions-and-prior-art.md)

B3 成员数扩展固定每个成员的分类答案，三名评分成员轮流作为主模型。两成员相对单成员的受扰 risk@90 平均下降 0.6605 pp，三成员相对两成员再下降 0.2001 pp，后者的 95% 区间为 [−0.2358, −0.1648] pp。高置信错误增量集中在至少一名成员分歧的事件；三成员一致选错时拦截率仅 0.37%。[结果](experiments/b3-ensemble/member-scaling.md)

用户选定的 B3 指标展示已完成，包含 Accuracy、ECE15、error-detection AUROC、完整风险—覆盖率曲线及 MSP ≥ 0.99 的高置信错误数。保存 logits 的 91 组评价共复算 392 行指标、5,847,592 次预测事件。第十七轮采用历史 Validation 的两个视图，第十六轮提供四类 CIFAR-10-C 强度 1、3、5 的已有结果。[八组消融](experiments/round17/b3/README.md) · [五种子及干扰强度](experiments/round16/b3/README.md)

第十七轮已完成 12,000 张 Train、3,901 张 Validation 上的两种子八组预实验，共 16 次训练、960 epoch、4.845 GPU 小时。SURE、受扰 CE、仅同图正确性排序和组合的平均 M 为 10.5597%、6.8143%、8.9291%、7.5619%。组合相对 SURE 的 M 下降 2.9977 pp，干净准确率下降 1.5637 pp，相对受扰 CE 的 M 增加 0.7477 pp，配对组 bootstrap95 为 [+0.4272, +1.1250] pp。准确率保持及排序增量门槛未通过，本轮结束于预实验。仅排序相对 SURE 的 M 差为 −1.6306 pp，准确率差为 −0.0128 pp。完整 BN／JSD／固定／跨图片消融及区间采用历史 Validation 范围。[结果与复现](experiments/round17/README.md)

第十六轮 SURE 已完成两种子筛选和五种子历史比较，各训练 200 轮。CIFAR-10、CINIC valid、STL 的五种子平均 M 分别为 4.72%、28.26%、17.80%，相对同种子 MSP 降低 1.50、2.87、2.22 个百分点。三域各五个种子均改善，配对种子与近重复组 bootstrap95 区间均低于零。CIFAR-10-C 的 12 条件中有 10 条降低 risk@90，高斯噪声强度 1 和 3 分别增加 0.23、1.35 个百分点。五次训练曲线累计 16.72 小时，SURE 平均单图 15.62 ms。CINIC、STL 本轮属于历史数据比较。[结果与逐种子证据](experiments/round16/README.md)

第十五轮全部正式阶段已完成：10次训练、2,000 epoch累计3.8034小时，两组开发筛选后固定原辅助、现行风险调用与按需概率平均；加权和轻量辅助均未入选。新增STL纳入4,458张同来源新样本、4,451独立组，五组封存后统一评价。干净准确率82.2746%→83.0462%，M为18.6444%→18.6594%；分类纠错通过，主要质量、历史平均不退化及质量保持未通过，继续保留第十四轮现行方案。正式20个先后新进程、100个计时块与成本独立复算完成；CINIC／STL单图相对原全量辅助节省36.36%／39.10%，预定单图成本通过。267项完整测试、35,279,590分数字段、三域各10,000次统计、1,032,000计时请求及真实权重重放通过。三折为13,000／12,998／12,994张，CINIC校准／筛选为33,714／33,710张。详见[指标比较](experiments/round15/comparison.md)、[完整结果](experiments/round15/results.md)、[开发比较](experiments/round15/development.md)、[审计](experiments/round15/review.md)及[归档核验与恢复](experiments/round15/execution.md)。

此前仓库管理已归档旧导航、补充可再生缓存清理入口，并集中说明[early-exit 历史结果与后续取舍](research/early-exit-round14-assessment.md)；删除数量、来源及核验见[整理记录](experiments/shared/history/maintenance-20261122-followup/README.md)。双语演示与课程 presentation 已重构为11主讲＋5隐藏问答，使用第十四轮结果与错误案例，PowerPoint原生渲染和16页PDF／Poppler核验已完成，见[下载和验证](presentations/current-method-20261120/README.md)。其他课程PDF／历史ZIP保留各自B3版本；第十五至十七轮结果尚未同步课件。

第十四轮已完成十五个主干 3,000 epoch、五组拟合封存、75 项评分、两域统计与 20 进程／100 块成本。C25-A 相对 MSP 的五组平均 M 差为 CINIC -0.6689 pp、STL 九类 -0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。 STL 原始单图相对完整 R1-A 平均节省 42.61%，相对 MSP 耗时 1.326 倍。CINIC 原始节省 98.10% 含一条与Windows睡眠对应的 22,303.5 秒请求，STL 原值另含原因未知的46.37秒请求。事后共同去除含超过1秒请求的块后，CINIC／STL 节省点数为 34.69%／38.33%，不替代正式区间或判据。 [正式结果](experiments/round14/results.md) · [原始数值复核](experiments/round14/delivery/README.md) · [精度恢复](experiments/round14/cost-precision/README.md) · [支持归档](experiments/round14/archives-support.md)。

历史实验与停止原因集中在[实验索引](experiments/README.md)，数据使用状态见下表及[泄露审计](experiments/shared/data-leakage-audit-20261121.md)。2026-11-22原发布前已归档206个支持／临时文件；本次另保存旧导航快照并清理当前可再生缓存，两次凭证分别保留，不合并修改旧记录。[原发布前整理](experiments/round14/repository/README.md) · [本次整理](experiments/shared/history/maintenance-20261122-followup/README.md)。

## 收尾评估

截至 2026-11-29，第十七轮已按固定门槛完成预实验终点。以取得效果较强的自主方法为目标，当前结果尚不足以结束方法研究或确定最终主方法。C25-A 收益有限，完整组合相对受扰 CE 退步，仅同图正确性排序有正向预实验结果。当前证据覆盖五种子 baseline、八组消融、B3 指标和高置信错误统计。

仅排序相对同规模 SURE 的干净 accuracy 变化 −0.0128 pp，受扰 accuracy 提高 3.4350 pp，M 差为 −1.6306 pp，配对组 bootstrap95 为 [−1.9615, −1.2671] pp。它尚未接受完整规模训练验证，区间条件于固定两个 seed 和历史 Validation。完整组合相对受扰 CE 的干净／受扰 accuracy 下降 1.1920／0.9997 pp，M 增加 0.7477 pp。后续候选的完整验证需另行固定开发规模、对照及扩展规则。[已完成消融](experiments/round17/results.md)

课程交付仍有以下待办，依据当前材料和记录核对。

- Final Report 及其他课程 PDF 保留 2026-11-18 版本，当前 presentation 使用第十四轮结果。采用最新实验结论交付时，需要同步来源稿和成品。
- 两位成员的实际贡献与人工核验记录仍为待填写，排练只有时间预算。
- 最新 Canvas 安排和课程平台提交尚未核验，GitHub 发布状态由实际远端提交核对。

[最新五种子指标](experiments/round16/b3/README.md) · [八组消融](experiments/round17/b3/README.md) · [课程交付与版本](course/README.md)

## 1. 目前做到哪里

| 阶段 | 状态 | 已完成内容与主要结论 | 详细记录 |
| --- | --- | --- | --- |
| B3 成员数扩展 | 固定答案、三个主模型、2000 次配对 bootstrap 完成 | 两成员和三成员评分均降低受扰 risk@90；第三名成员的受扰增量区间低于零，高置信错误收益集中在成员分歧事件 | [结果](experiments/b3-ensemble/member-scaling.md) |
| 第二十一轮蒸馏出口 C40 | 两种子质量、统计与统一合同计时完成 | 干净准确率、risk@90 和高置信错误保持通过；受扰自然早退率约 26%–27%，路由开销使真实时延未加速 | [结果](experiments/round21/results.md)、[固定计划](experiments/round21/plan.md) |
| 第二十轮轻量 early-exit | 两种子五组策略、冻结评价、统计与计时完成 | 蒸馏改善干净排序但不足以超过完整模型；门控纠正案例极少，质量与真实时延门槛未通过 | [结果](experiments/round20/results.md)、[固定计划](experiments/round20/plan.md) |
| 第十九轮 SURE 高置信错误改法 | 两种子四组训练、评价、统计与审计完成 | 覆盖率排序、可微选择风险和联合选择头均未通过 risk@90／高置信错误双门槛；去 CRL 也恶化高置信错误 | [结果](experiments/round19/results.md)、[固定计划](experiments/round19/plan.md) |
| 第十七轮 SURE 配对受扰消融 | 两种子八组预实验、统计、成本与审计完成 | 组合相对 CE 的 M 增加 0.7477 pp，准确率保持及排序增量筛选未通过；仅排序有小规模改善 | [结果与证据](experiments/round17/README.md)、[固定计划](experiments/round17/plan.md) |
| 第十六轮 SURE 单模型 | 两种子筛选、五种子训练／评价／统计／成本完成 | 三域平均 M 比 MSP 低 1.50／2.87／2.22 pp；高斯噪声两个条件风险升高 | [结果与证据](experiments/round16/README.md)、[固定计划](experiments/round16/plan.md) |
| 第十五轮：辅助差异化与按需纠错 | 训练、五组评价、统计、成本及审计完成 | 新辅助未胜；原辅助概率平均提高准确率，单图成本通过，保留质量未稳定改善，继续保留现行方案 | [前后指标](experiments/round15/comparison.md)、[全结果](experiments/round15/results.md)、[审计](experiments/round15/review.md) |
| 第十四轮：五组完整pipeline与STL确认 | 完整实验／六阶段审计／归档完成 | 15成员3000epoch；C25-A主收益两域通过，完整R1质量保持未通过，完整成本含保留异常 | [结果](experiments/round14/results.md)、[成本观察](experiments/round14/cost-events/README.md)、[归档](experiments/round14/archives-support.md) |
| 第十三轮：按需调用辅助模型 | 完成，质量、复验与三池成本通过 | 25%开发档位；valid主版M相对MSP下降0.598510pp，实际调用19.33%／25.30%；三池单图节省29.65%–38.04% | [结果](experiments/round13/results.md)、[复核](experiments/round13/review.md) |
| 第十二轮：冻结R1独立确认 | 完成，质量及复验通过，成本已测 | CINIC同预算M下降0.273880pp，配对区间支持正收益；两次前向单图约为同轮正式RM的1.75倍，高置信漏错仍多 | [结果](experiments/round12/results.md)、[计划](experiments/round12/plan.md)、[复核](experiments/round12/review.md) |
| 第十一轮：独立模型识错 | 完成，独立质量未确认 | R1-43／44通过内部三阶段，CINIC灰度输入失败停止，无独立评分或成本 | [结果](experiments/round11/results.md)、[计划](experiments/round11/plan.md) |
| 分类器与数据划分 | 完成 | CIFAR-10 40,000／6,000／4,000 固定分层划分；ResNet-18 训练 200 轮，采用第 194 轮，Validation 准确率 95.50% | [分类器](experiments/baseline/classifier-training.md) |
| 可靠性基线 | 完成 | MSP、Margin、Entropy、DOCTOR；Validation 中 Margin AUROC 0.930876。完整性修正后的缓存可回放 | [基线](experiments/baseline/results.md) |
| 原 RM 与消融 | 完成 | 干净／增强 LR、去 Norm 消融、瓶颈诊断；干净 RM 训练集 6,000 张，5,704 正确、296 错误 | [MVP](experiments/baseline/rm-clean-mvp.md)、[诊断](experiments/diagnostics/reliability-bottlenecks.md) |
| 正式主实验 | 完成并冻结 | 10,000 张干净测试＋12 个受扰条件，共 13 万预测；RM-Clean 干净 AUROC 0.924725，四特征增强未确认主指标增益 | [正式结果](experiments/main/results.md) |
| B3 Ensemble与课程材料 | 扩展完成，两人署名已填写，实际贡献待补 | 新增seed43／44独立200轮、13条件对照及严格审计；一页英文Proposal、当前报告、EDA、8＋2页PPTX及本地复现包 | [结果](experiments/b3-ensemble/results.md)、[交付](course/README.md) |
| 第一轮：原型／kNN | 完成 | 原型信号改善排序；kNN 一致率饱和，未带来额外收益 | [第一轮](experiments/round01/results.md) |
| 第二轮：距离／稳定性 A–D | 完成 | C 加稳定性后，增强 Validation 在 90% 保留率处接受错误从 A 的 407 降至 374；D 干净排序更高 | [第二轮](experiments/round02/results.md) |
| 第三轮：增强训练／阈值／CIFAR-10.1 | 完成 | C-Augmented 没有稳定额外收益；干净验证的 90% 阈值迁移后不保持 90% 覆盖 | [第三轮](experiments/round03/results.md) |
| 第四轮：树融合／辅助模型／CIFAR-10.2 | 完成 | 嵌套 CV、120 轮独立 ResNet-20 及新数据验证完成；新增模型未稳定减少 risk@90 | [第四轮](experiments/round04/results.md) |
| 第五轮：完整隐藏表示置信度头 | 完成 | 三个家族×三个 seed、嵌套分组选 epoch、九个最终头及六条件比较完成；risk@90 未超过 C-LR | [第五轮](experiments/round05/results.md)、[研究依据](research/confidence-heads-and-related-work.md) |
| 第六轮：ConfidNet 原法核验与适配 | 完成 | 作者源码与发布权重核验；500＋20 轮训练及 11 方法×6 条件比较；微调选回 epoch0，受扰排序局部改善、主要拒答指标未稳定改善 | [第六轮](experiments/round06/results.md) |
| 补充：RM 改进空间诊断 | 完成 | 计算完美排序下限、高置信错误和模型互补；两个固定特征方案的五折分组诊断完成，尚无稳定替代结果 | [数据分析](experiments/diagnostics/results.md) |
| 第七轮：SDN／退出门控／轻量 RM 组合 | 实现和有界实验完成，新增确认未通过 | 相对完整 Margin 平均仅快3.58%；组合相对原 A-LR 快16.2%，M增加0.178pp | [结果](experiments/round07/results.md)、[批准计划](experiments/round07/plan.md) |
| 第八轮：成本优先与固定路由诊断 | 完成，完整成本门槛未通过 | E-A在开发／历史平均快17.87%／10.13%；历史M仅增加0.027778pp，但无新增确认，按计划停止 | [结果](experiments/round08/results.md)、[计划](experiments/round08/plan.md) |
| 第九轮：提前识别最终错误与拒答剪枝 | 完成，Policy 质量门槛未通过 | D1五折M改善0.333333pp，早拒Policy最多改善0.148148pp，未达0.20pp；按计划停止，没有新增确认或性能结果 | [结果](experiments/round09/results.md)、[计划](experiments/round09/plan.md) |
| 第十轮：跨层统一评分与过拟合控制 | 完成，Fit质量门槛未通过 | B1的M增加0.037037pp；两个MLP未取得完整合格五折，未进入Policy／CINIC | [结果](experiments/round10/results.md)、[计划](experiments/round10/plan.md) |
| 补充：已有方法推理成本 | 完成 | 四方法、三轮、batch1／128 共 2,640 次计时；C版主要成本是五次主干前向，历史收益不足以证明整体性价比 | [成本分析](experiments/cost/results.md) |
| 补充：早期 RM 成本与先例 | 完成 | 八方法共 5,280 次计时与统计回放；六篇原文核查，早期轻量方案成本较低，核心思想已有先例 | [成本与文献重合](research/rm-cost-and-prior-art.md) |

## 2. 模型与使用入口

| 名称 | 含义 | 当前用途 | 权重／模型入口 |
| --- | --- | --- | --- |
| 第十七轮 SURE 扩展 | 配对受扰 CE、正确性排序及八组增量对照 | 12k 两种子预实验完成，完整训练筛选未通过 | [结果与本地产物](experiments/round17/README.md) |
| SURE ResNet-18，第十六轮 | RegMixup、CRL、余弦头、SAM 和 SWA 的十分类器，以自身最终类别和 MSP 计算风险 | 文献 baseline，已完成五种子历史比较 | [训练与权重入口](experiments/round16/README.md#执行与产物) |
| C25-A／B，第十四轮 | 完整main前向后按R0阈值调用对应辅助；输出main类别 | 按需辅助固定五组参照；A为正式版，B为预定复验 | [五组拟合／封存入口](experiments/round14/execution.md) |
| R0／R1-A／B，第十四轮 | 每组用相同Fit重新拟合；R1全量调用对应辅助 | 本轮完整质量与成本对照 | [正式结果与全部baseline](experiments/round14/results.md) |
| 历史主 ResNet-18 | 冻结的十分类器 | 第十三轮及以前与Demo；第十四轮另按新分组重训五组main/A/B | [训练与本地权重说明](experiments/baseline/classifier-training.md) |
| RM-Clean | 最初的四特征 LR（包含 Feature Norm） | 正式主实验与 Demo 默认方法 | [冻结协议与复现说明](experiments/main/results.md) |
| C／C-Clean／C-LR | 三个输出摘要＋原型差＋两个稳定性信号，共六列 | 历史结果参照，后续取消其多次变换新实验；三个名字指同一方案 | [第二轮模型包中的 C](experiments/round02/results.md) |
| A-LR | 三个输出摘要＋原型差，共四列；一次主干 | 后续低成本完整推理参照；内部开发比较时按当前 Fit 重拟合 | [第二轮模型包中的 A](experiments/round02/results.md) |
| D／D-Clean／D-LR | C 再加两列连续距离，共八列 | 保留对照，存在域间取舍 | [第二轮模型包中的 D](experiments/round02/results.md) |
| C-HGB、Aux-LR、Aux-HGB | 树融合或独立辅助模型的分歧特征 | 第四轮已评估候选，未升级为正式主模型 | [第四轮融合模型包与恢复](experiments/round04/results.md) |
| 辅助 ResNet-20 | 272,474 参数、独立初始化、固定 120 轮 | 只为第四轮提供额外信号；不修改主预测类别 | [第四轮辅助训练与权重](experiments/round04/results.md) |
| Linear-BCE／MLP-BCE／MLP-TCP | 完整 512 维表示上的三个头家族，各三个 seed | 第五轮已评估；未替换 C-LR 或正式方法 | [九个头及训练折 scaler](experiments/round05/results.md) |
| ConfidNet-Head／ConfidNet-FT20 | 原版 400 宽深头及独立置信度编码器流程的 ResNet-18 适配，seed=42 | 第六轮已评估；最佳头 epoch102，微调选回 epoch0，两个选优版本分数相同 | [权重与训练记录](experiments/round06/results.md) |

“正式 RM-Clean”与“探索 C-Clean／C-LR”不是同一个模型，不能因名字相近混用。风险、覆盖率和 AUROC 也分别回答不同问题。

## 3. 历史对照与补充结果

以下来自第四轮的 **CIFAR-10.2，2,000 个原图及其配对轻中度扰动视图**。每域保留 90%，接受错误越少越好；不能与上一轮 CIFAR-10.1 的数字当成同一测试集上的前后变化。

| 方法 | 干净接受错误 | 受扰接受错误 | 干净 AUROC | 受扰 AUROC |
| --- | ---: | ---: | ---: | ---: |
| MSP | 230 | 449 | 0.838475 | 0.815328 |
| Margin | 232 | 457 | 0.844054 | 0.812972 |
| 原 C-LR | 222 | 440 | 0.851677 | 0.821087 |
| C-HGB | 223 | 443 | 0.848648 | 0.819635 |
| Aux-LR | 222 | 447 | 0.856834 | 0.821883 |
| Aux-HGB | 224 | 454 | 0.851791 | 0.817422 |

Aux-LR 的干净 AUROC 相比 C-LR 增加约 0.0052，配对区间支持小幅收益；主要拒答指标没有确认的额外改善。高置信错误仍大量漏检。完整区间、固定阈值迁移结果及限制见[第四轮报告](experiments/round04/results.md)。

第五轮在相同已使用数据上补充完整表示头。CIFAR-10.2 的干净／受扰接受错误（90% 保留率，三个 seed 指标均值）为：Linear-BCE 267.7／470.0，MLP-BCE 236.3／457.7，MLP-TCP 237.3／460.3，均未优于 C-LR 的 222／440。新头最终都选到预定上限 200 epochs，不能据此否定更大预算或完整 ConfidNet；本轮已按有界方案收尾，不继续扩展搜索。[完整第五轮结果](experiments/round05/results.md)

第六轮已补 ConfidNet 原结构与复制编码器流程。CIFAR-10.2 干净／受扰接受错误为 **240／440**，C-LR 为 **222／440**；CIFAR-10.1 受扰接受错误 363，少于 C-LR 的 372，但配对区间不确认 risk@90 改善。作者发布模型 AUROC／AP 接近论文，risk@90 未复现补充表数值；Tensor／PIL 增强后端有少量像素差异。原方法与项目适配的完整边界见[第六轮报告](experiments/round06/results.md)。

## 4. 历史数据使用状态

| 数据 | 已有用途 | 后续应如何理解 |
| --- | --- | --- |
| Classifier Train 40,000 | 主分类器、参考库、辅助分类器及六个 SDN 出口头训练 | 训练数据 |
| Reliability Train 6,000 | RM／ConfidNet 开发；第七轮 Fit 3,000／Policy 1,500／Check 1,500，受扰视图跟随原图 | 历史开发数据；正式RM见过全部6,000图，旧Policy／Check对它不是留出，Fit内另有3对近重复跨CV折 |
| Validation 4,000 | 主模型选择、RM 开发、阈值选择及 ConfidNet AP 选模，多轮已查看 | 开发数据 |
| 官方 CIFAR-10 Test 10,000 | 正式主实验、作者 ConfidNet 发布权重核验 | 已用测试；76张有主训练pHash近邻，精确像素不同仍存在近重复；本轮过滤复算仅为事后敏感性分析 |
| CIFAR-10-C 选定 12 条件 | 正式主实验，共享上述测试原图 | 已使用的测试证据；不是 12 万个独立原图 |
| CIFAR-10.1 v6，2,000 | 第三轮首次外部评估 | 已使用；不再是未见选模数据 |
| CIFAR-10.2 test，2,000 | 第四轮首次外部评估，0 个精确重复 | 已用历史数据；与10.2 train有39对pHash近邻，来源ID互斥不足以保证图片独立 |
| CIFAR-10.2 train，10,000 | 第七轮冻结后一次性干净／受扰确认，精确去重后全部纳入 | 已用、确认未通过；近重复与旧10.2 test交叉，不能称全新独立原图 |
| CINIC test ImageNet来源，69,373排重原图 | 第十二轮冻结R1首次评分、配对受扰及分组确认 | 本次固定质量门槛通过；此后成为已用确认数据，不能在调参后复用为新的独立确认 |
| CINIC train ImageNet来源，67,458排重原图 | 第十三轮开发选择调用档位与阈值 | 已用开发数据；本轮完整来源／排重重建通过 |
| CINIC valid ImageNet来源，65,904排重原图 | 第十三轮冻结档位确认、44复验及成本 | 已用确认数据；本轮对全部旧来源的精确像素／pHash≤4排重重建通过，后续改法须另用未参与新调参的数据确认 |

第十四轮另按近重复连通组划分Train 38,992／Validation 3,901／Fit 2,926／开发留出2,921，共用同一划分；CINIC train开发67,424、历史确认65,897、STL九类7,172。所有模型和阈值在确认评分前封存。上述CINIC确认与STL现在均已评分，后续调参复用只能作历史比较。[本轮来源与隔离](experiments/round14/results.md)

第十五轮沿用上述划分，将CINIC开发按完整组拆为校准33,714／筛选33,710张。新增确认使用来源审计通过的STL官方train九类4,458张／4,451组，属于同来源新样本，已在配方冻结后评分；后续使用也应标为历史数据。[辅助训练比较](experiments/round15/development.md) · [本轮完整指标](experiments/round15/results.md)

后续可用已有数据继续开发诊断，但不能把反复选模后的同一批结果重新称为独立新验证。

## 5. 尚未做的事情

1. **新增开发需要新的有界计划**：第九轮保留停止状态，第十二轮固定候选独立确认已完成；进一步改变特征、覆盖预算、辅助seed或路线后，需要未使用的确认数据。完整重训作者VGG、ConfidNet多训练种子与其他微调配方未执行；本次未自动升级Demo或课程材料。
2. **团队人工核验与排练**：当前双语课件为11页主讲＋5页隐藏问答，使用第十四轮方法与错误案例；尚无真实团队排练时长记录，需各成员解释完整流程与问答。MC dropout未做，温度缩放仍为可选项，无课程要求继续剪枝。
3. **团队贡献与提交证据**：两位成员的姓名／学号已填写，实质贡献表与人工核验记录待补，平台提交和最新Canvas安排尚未核验。课程PDF的日期、7＋3分钟时长与AI允许范围已记录，报告页数和幻灯片数量没有规定上限。
4. **材料同步**：第十五轮代码、中文报告与小型证据已于2026-11-25正常发布，实验提交为`eba339b`，远端main核对一致；第十四轮正式实验及旧公开文件保持原字节。第十五轮结果尚未同步课件，数据、权重和大型输出继续留本地。

## 6. 证据与当前限制

第十七轮保存 32 行逐 seed／视图指标、16 行训练与有效配对、65 行增量区间和 32 行成本。294 项主测试、2 项既有精度补充测试及依赖检查通过。训练标签、组隔离、损失、SAM／BN、SWA 与恢复通过审计，4,096 次最佳权重预测逐位重放一致。24,768 次计时请求和 49,152 次预测按原批大小重放一致，计时池的接受集合与完整错误风险曲线一致。初次跨批分数检查失败、最大 4.8728841×10⁻⁶ 差异及隔离审查工具解析失败均保留，实际采用本地审查。[完整报告与来源](experiments/round17/results.md)

第十六轮原实验的 274 项测试、77 组逐图评价、15 组统计和 30,960 次推理计时已复核。两开发种子平均 M 比 MSP 低 3.6908 pp，干净 accuracy 高 3.5509 pp，按固定工程门槛补齐后三个种子。配方固定后在历史数据上统一比较，区间条件于开发筛选后的配方。[原始复算与证据](experiments/round16/README.md)

第十四轮254项完整测试、2项补充精度回归与六阶段审计已通过；从logits／标签复算22,337,590个分数、统计重建2,200,000个风险字段、成本重建2,088,000个请求并有真实权重重放。睡眠／慢请求和原精度失败保留；隔离子agent评审未完成。[实际凭证](experiments/round14/delivery/README.md)

历史第十二轮：217项完整测试与pip check通过，来源、585指标字段／2,000配对bootstrap、125,280成本调用／84统计字段独立复算；49,267原图视图案例及历史摘要保护的最终核验见[交付与复核说明](experiments/round12/review.md)，完整本地凭证为 `outputs/experiments/round12/audits/delivery-20261119/delivery-verification.json`。prepare遗漏的间接源码绑定以评分后工程修订保存，不能称起跑时已有完整冻结；高置信错误和固定阈值覆盖迁移完整报告。

历史B3：686个指标字段独立复算、全部保存比较区间／540行计时复算、45组显式bootstrap核对与1,152个预测重推，最大logit差0。来源关联回归测试防止混用评估和审计；当前完整测试、成品／ZIP与解包回放检查见课程交付记录。原始数据不打包，恢复训练状态保留但未断电演练。

历史第八轮：99项测试、pip check通过；独立复算208,800次正式计时、两集各全部10,000次延迟bootstrap、288,000条质量记录及四条件各7组全部2,000次风险bootstrap，36张校准表和划分交叉数核验通过。保留profile CSV保存失败、初版GPU预处理改变决定及审查修正前产物；正式运行没有按结果删长尾或追加第三版优化。成本未通过不是实现或审计失败。

最新第七轮验证：92 项测试、pip check、作者 SDN 头／交叉熵／梯度／Adam 一步、主干与 BN 冻结、真实后缀跳过及输出顺序恢复通过。独立审计复算 28,380 次正式计时、约 140 万条逐图记录，以及 Check／新增确认三种子的完整 2,000 次配对 bootstrap；15 组运行 manifest 与图表核对通过。新增确认失败是实验结果，不是审计失败。

第六轮历史验证：82 项测试、作者原始头／loss／梯度／Adam 一步一致、发布 VGG 完整推理、20 个 BN 冻结、模型重载和六条件全部 bootstrap 回放通过。当时对 16,000 条旧条件输入重新进行 ResNet 推理，类别／正确性与既有缓存完全一致；旧基线分数保持不变。PIL 增强逐像素一致性及原论文 risk@90 数值没有完全复现，已在报告中量化。

后续 RM 诊断完成来源核验、15 个外层模型重载、独立指标／显式抽样核验及图表检查；仅使用既有缓存，没有重跑全套单元测试或新增分类器推理。

成本补测完成在线评分／预测／阈值一致性、模型冻结与来源核验，并独立重算 24 组、2,640 次计时和六条件历史效果；26 份输入／源码及 manifest 检查通过，未重跑全套单元测试。

早期 RM 的后续补测完成 48 组、5,280 次计时统计重算、变体在线评分／历史缓存核对和 23 份来源检查；本次未重训或新增质量评估。

提前退出研究阶段完成八项相关工作的原文核查及 SDN／EERO／RC-EENN 关键代码阅读，复算本项目卷积／线性层共 555,422,720 MACs。CalexNet 文中作者仓库访问返回 404；研究阶段未运行作者训练或硬件加速实验。随后第七轮的实测时延见结果报告，结构成本不能替代实测。

仍保留的边界：CIFAR-10-C 整包 MD5 未验证；课程包的 CPU Demo 类别／决定一致，但严格概率逐位一致性未通过；跨系统协议迁移未全面验证。精确像素排重不保证不存在近重复。原报告中的限制继续适用。

本轮数据审计补充：旧原图近重复与正式RM训练重叠已实际发现，不能停留在泛化提醒。当前CINIC按既定规则排重通过，并不证明所有语义近重复都消失，也不替代完整训练seed重复。[证据、敏感性复算和下一步](experiments/shared/data-leakage-audit-20261121.md)
