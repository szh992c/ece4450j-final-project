# 实验与产物索引

Round 29 真实标签噪声测评固定 2 数据集 × 3 方法 × 2 种子（142、242）。按用户要求先冻结并评测已完成的 CIFAR 六组，[CIFAR 结果](round29/cifar10n-results.md)来自官方测试逐图复算；Animal 尚未完成。协议与执行状态见 [Round 29](round29/README.md)。

## 主线实验（Round 27 & B3 基准）

第二十七轮（Phase 0–2 全部完成，已通过五种子独立复算审计）在严格满足“100% 干净训练 + 推理 1× 前向”约束下改进 SURE：`sure_apr + SIRC-Norm` 五种子 12 条件受扰准确率达 **79.344%**（`gaussian_noise-3` `36.630% → 50.128%`）、`risk@90` 降至 **16.460%**（相对原 SURE **−3.7094 pp**，相对 3 成员 Ensemble **−5.5628 pp**）、Error AUROC **0.87881**；GPU `batch 1` 均值 **`2.912 ms`**（对比 3 成员集成 `7.058 ms`），`batch 128` 吞吐达集成 **3.14×**。另附 2 种子 `sure_apr_fast` 训练提速 `37.80%` 权衡消融。[Round 27 索引](round27/README.md) · [Phase 2 五种子与审计](round27/phase2-results.md) · [Phase 1 消融](round27/phase1-results.md) · [Phase 0 零训练 SIRC](round27/phase0-sirc-results.md) · [固定协议](round27/plan.md)

B3 课程基准线（3 成员 Deep Ensemble、固定 seed 42 答案对照与成员数扩展）：[主实验索引](b3-ensemble/README.md) · [固定答案结果](b3-ensemble/fixed-answer.md) · [成员数扩展](b3-ensemble/member-scaling.md)

## 历史探索与基线归档（Round 01–26）

第二十六轮把单向和双向排序统一为可调 α 排序。α=0.25 的同图路线相对匹配梯度强度的双向降权对照，受扰开发 risk@90 升高 0.292 pp；原始 CRL 路线只降 0.050 pp 且区间跨零。两条路线干净准确率保留，但质量与高置信条件未同时通过，不继续扫描 α。 [复现](round26/README.md) · [结果](round26/results.md)

第二十五轮比较循环复用 CNN 参数与同深度独立参数。独立头 B−A 只提高 0.0396 pp（95% 区间跨零），干净 accuracy 与真实时延劣化，预设扩大训练门槛未通过。C−A 提高 0.7042 pp 但区间仍跨零。 [复现](round25/README.md) · [结果](round25/results.md)

第二十四轮固定 SURE 答案，用冻结受扰 CE 给该答案评分。四类补充扰动的宏平均 risk@90 降低 1.5833 pp（95% 区间 [−1.7940, −1.4005] pp），每张图需要第二次主干前向。`pair` 评分降低 0.3287 pp。 [复现](round24/README.md) · [结果与勘误](round24/results.md)

第二十三轮冻结 SURE、受扰 CE、`pair` 和 `pair_asymmetric`，评价训练未用的 impulse noise、snow、contrast、pixelate。`pair` 相对 SURE 的宏平均 risk@90 改善 1.023 pp（95% 区间 [−1.282, −0.759] pp），但干净 accuracy 下降 0.700 pp，未通过 0.30 pp 保留门槛；受扰 CE 的风险收益更强，同样因干净 accuracy 下降失败。[固定协议与复现](round23/README.md)、[结果](round23/results.md)

第二十二轮比较原 SURE、双向同图排序和只让错误端接收排序梯度的单向排序。单向相对双向受扰 risk@90 平均上升 1.5950 pp（95% 配对区间 [+1.1256, +2.0813] pp），高置信错误也劣化，预设工程门槛未通过；双向排序仍优于原 SURE。[固定协议与复现](round22/README.md)、[结果](round22/results.md)

第二十一轮把蒸馏出口的干净目标早退率从 30% 提高到 40%。按 batch 1 逐请求记录复算，历史计时池早退率为 13.04%／13.35%，两个 seed 分别慢 9.53% 和 13.48%，未达保留门槛。 [复现](round21/README.md) · [结果与勘误](round21/results.md)

第二十轮实现轻量 layer3 early-exit，比较普通出口、蒸馏出口和逻辑回归门控。预设保留门槛未通过：E−B 的受扰 AUROC 与 risk@90 均劣化，batch 1 实测反而变慢。[固定协议与复现](round20/README.md)、[结果](round20/results.md)

B3 新增固定 seed 42 答案的集成评分对照。该对照把受扰 risk@90 从 23.8611% 降到 23.1435%，95% 区间为 [−0.8241, −0.6203] pp，并拦住 583 个单模型 MSP ≥0.95 错误事件，仅新放行 7 个。[固定答案结果](b3-ensemble/fixed-answer.md)

B3 成员数扩展固定每个成员的分类答案并比较一、二、三名成员评分。三个主模型平均后，三成员相对两成员的受扰 risk@90 增量为 −0.2001 pp，95% 区间 [−0.2358, −0.1648] pp；高置信错误拦截增量集中在成员分歧事件上。[结果与复现](b3-ensemble/member-scaling.md)

第十九轮比较 SURE 的三种训练改法，跟踪 0.95 与 0.99 两档高置信错误和 90% 覆盖率风险。四组变体均未通过双指标扩展门槛；可微选择风险提高受扰 AUROC，但 risk@90 和相对去 CRL 的增量失败。[固定协议与复现](round19/README.md)、[结果](round19/results.md)

第十八轮完成两份冻结 SURE 权重上的轻量错误预测头预实验。受扰 AUROC 小幅提高，risk@90 微升，未通过预设扩展门槛。[结果与复现](round18/README.md)

SURE 作为文献 baseline，第十七轮受扰监督与正确性排序属于项目组合改进探索。C25-A 为已经评价、收益有限的既有方案，最终主方法待进一步验证。按需辅助质量与成本见[第十四轮](round14/README.md)，当前归属与交付状态见[方法定位](../project-status.md#方法定位)。

第十七轮完成两个种子、八组 60 轮 SURE 配对受扰预实验。组合相对受扰 CE 的 M 增加 0.7477 pp，准确率保持和排序增量门槛未通过，本轮结束于预实验。全部消融、近重复组区间、实际权重及计时重放和成本完成。[结果与复现入口](round17/README.md)。

按 B3 推荐补齐的 Accuracy、ECE15、error-detection AUROC、完整风险—覆盖率曲线及高置信错误见[第十七轮八组指标](round17/b3/README.md)。CIFAR-10-C 强度 1、3、5 的准确率和五种子历史对照见[第十六轮 B3 指标](round16/b3/README.md)。

第十六轮 SURE 已完成两种子筛选与五种子历史比较。三个历史域平均 M 均低于同种子 MSP，完整指标、区间、成本和实现配方见[第十六轮入口](round16/README.md)。实验与产物由 `python -m scripts.repository list` 统一查看，核验及追加登记见[维护指南](../guides/maintenance.md#统一管理入口)。

## 最近实验与既有结果

第十五轮10次训练、两组开发筛选、五组正式评价、统计及成本审计已完成。新加权／轻量辅助未胜，入选原辅助、现行风险调用与按需概率平均。新增STL干净准确率提高0.7716 pp，但M增加0.0150 pp；分类纠错及单图成本通过，主要质量与质量保持未通过，继续保留现行方案。CINIC／STL单图相对原全量辅助节省36.36%／39.10%。见[前后指标与全部baseline](round15/comparison.md)、[自动正式报告](round15/results.md)、[开发结果](round15/development.md)、[审计](round15/review.md)和[归档核验／恢复](round15/execution.md)。

按需辅助方法来自[第十四轮五组pipeline与STL确认](round14/README.md)。C25-A相对MSP的平均M差为CINIC **−0.6689 pp**、STL **−0.6305 pp**，五组均改善，seed t95与层次bootstrap95均低于零；相对完整R1质量保持未通过。原始成本含睡眠及慢请求，事后共同去块节省点数为**34.69%／38.33%**，不替代正式区间。[正式结果](round14/results.md) · [独立复核](round14/review.md) · [成本异常](round14/cost-events/README.md)。

第十七轮追加 83 个原 manifest 核验通过的完成阶段，[运行登记](runs.json)现有 751 项，既有 668 项及 279 条历史恢复映射逐项保留，重复登记新增 0。[新增凭证](round17/evidence/registration.json)记录本次范围。第十六轮曾追加 213 个阶段，其[登记凭证](round16/evidence/registration.json)按原范围保留。各轮实体路径见[完整清单](inventory.md)，代码修订与历史快照见[执行源码记录](execution-sources.json)。此前[整理凭证](shared/history/maintenance-20261122-followup/README.md)保存旧导航快照和缓存删除证据。

## 按实验查看

| 实验 | 已完成范围与结论 | 入口 |
| --- | --- | --- |
| 第二十八轮（扩展消融） | 零重训 5 种子正交三信号（`TempScale + SIRC-Norm + PCA 正交残差`）与 `SURE+` 文献对标；全局 `AURC` 降至 `0.08047 / 0.06807`，确认 `SIRC-Norm + Cosine(8.0)` 在 `risk@90` 与受扰校准上仍占优，独立审计 750 行 `max_diff = 0.0` | [索引](round28/README.md)、[结果与机理](round28/results.md) |
| 第二十七轮（主线） | Clean-APR + SIRC-Norm 五种子全量完成（`142..542`）、同合同 GPU 计时与独立审计（全部最大差 `0.0`）；另含 2 种子 `sure_apr_fast` 提速 `37.80%` 消融 | [索引](round27/README.md)、[Phase 2 结果](round27/phase2-results.md)、[固定协议](round27/plan.md) |
| 第二十六轮 | 可调 α 排序完成 10 次训练、双组历史评价、统计与成本；α=0.25 两路线均未通过继续门槛 | [结果](round26/results.md)、[固定协议](round26/plan.md) |
| 第二十五轮 | 小型循环 CNN 完成 6 次训练、冻结头、统计与计时；B−A 未过 0.50 pp 门槛，不继续扫描循环次数 | [结果](round25/results.md)、[固定协议](round25/plan.md) |
| 第二十四轮 | 固定答案外部评分诊断完成；CE 评分通过拒答门槛，pair 评分收益较小，两者都需要二次前向 | [结果](round24/results.md)、[固定协议](round24/plan.md) |
| 第二十三轮 | 四类补充扰动泛化与单模型时延 | [结果](round23/results.md) · [固定协议](round23/plan.md) |
| 第二十二轮 | 双向和单向同图排序及真实成本 | [结果](round22/results.md) · [成本](round22/cost.md) |
| 第二十一轮 | 两种子 C40 质量、统计与统一合同计时完成；质量保持通过，自然早退率不足，真实时延门槛未通过 | [结果](round21/results.md)、[固定协议](round21/plan.md) |
| 第二十轮 | 两种子五组早退策略完成；蒸馏有一定干净排序收益，门控几乎未改变路由，质量与时延门槛未通过 | [结果](round20/results.md)、[固定协议](round20/plan.md) |
| 第十八轮 | 冻结 SURE 的轻量错误预测头 | [结果与复现](round18/README.md) |
| 第十九轮 | 两种子四组高置信错误改法完成；8 次训练后全部未通过扩展门槛，可微选择风险仅 AUROC 有诊断性提高 | [结果](round19/results.md)、[固定协议](round19/plan.md) |
| 第十七轮 | 两种子八组消融完成；组合相对受扰 CE 退步，完整训练筛选未通过，仅排序有小规模改善 | [结果与复现](round17/README.md)、[固定协议](round17/plan.md) |
| 第十六轮 | SURE 通过开发筛选；五种子平均 M 在历史 CIFAR-10、CINIC、STL 分别比 MSP 低 1.50、2.87、2.22 个百分点 | [结果与证据](round16/README.md)、[固定计划](round16/plan.md) |
| 第十五轮 | 全部正式阶段完成；分类纠错及单图成本通过，质量未通过，保留现行方案 | [指标比较](round15/comparison.md)、[全部结果](round15/results.md)、[审计](round15/review.md) |
| 基础与原正式实验 | 主模型、RM-Clean／RM-Augmented、13条件与Demo；历史协议 | [baseline](baseline/README.md)、[main](main/README.md) |
| 第一轮 | 原型与kNN；原型有排序线索 | [round01](round01/README.md) |
| 第二轮 | 距离与稳定性；开发期受扰风险有改善 | [round02](round02/README.md) |
| 第三轮 | 增强训练／阈值／CIFAR-10.1；未确认稳定额外收益 | [round03](round03/README.md) |
| 第四轮 | 非线性／辅助模型／CIFAR-10.2；未确认主指标改善 | [round04](round04/README.md) |
| 第五轮 | 冻结表示置信度头；未改善risk@90 | [round05](round05/README.md) |
| 第六轮 | ConfidNet适配与作者权重核验；未确认稳定risk@90收益 | [round06](round06/README.md) |
| 第七轮 | 六个SDN出口头、真实提前分类与10,000张确认；加速但风险超限 | [round07](round07/README.md) |
| 第八轮 | 公平优化计时与固定路由诊断；完整成本门槛未通过 | [round08](round08/README.md)、[完整指标补充](round08/round8-metric-confirmation.md) |
| 第九轮 | 提前识错／拒答；D1五折通过，Policy早拒未过线，未计时 | [round09](round09/README.md) |
| 第十轮 | 完整前向跨层评分；Fit未过线，未开后续确认／计时 | [round10](round10/README.md) |
| 第十一轮 | 独立辅助识错；内部通过，CINIC灰度输入失败停止 | [round11](round11/README.md) |
| 第十二轮 | 冻结R1的CINIC独立确认与完整成本；无新训练或LR拟合 | [round12](round12/README.md) |
| 第十三轮 | 固定C25按需辅助调用；历史确认与三池成本完成 | [round13](round13/README.md) |
| 第十四轮 | 15模型／五组重拟与封存／两域确认；MSP收益达标、R1质量保持未通过 | [round14](round14/README.md) |
| 课程三成员Ensemble | 固定历史质量／成本、EDA、课程成品与回放 | [b3-ensemble](b3-ensemble/README.md) |
| 诊断／成本／共享维护 | 模型瓶颈、历史推理成本、路径迁移与数据审计 | [diagnostics](diagnostics/README.md)、[cost](cost/README.md)、[shared](shared/README.md) |

[Early-exit综合判断](../research/early-exit-round14-assessment.md)按原始指标与源码区分提前分类、提前拒答及C25跳过辅助。历史探索不能合并为独立训练重复；已用确认集后续比较继续按历史诊断解释。2026-11-21[泄露审计](shared/data-leakage-audit-20261121.md)发现旧跨集合近重复及RM对旧Policy／Check训练重叠，第十四轮随后使用新的近重复组隔离协议。

## 本地布局与复现

| 路径／文件 | 用途 |
| --- | --- |
| `docs/experiments/<ID>/` | 同轮计划、结果、复核、图表及小型证据 |
| `outputs/experiments/<ID>/runs/` | 正式训练、模型、拟合封存、预测与计时 |
| `audits/`、`analysis/` | 独立复算、统计抽样、来源与完整验证 |
| `history/` | 试跑、失败、被替代版本与已退出辅助材料 |
| `summary.json／audit.json` | 实际完成状态与核验摘要；缺少summary不自动等于失败 |
| `config.json／manifest.json／source/` | 实际配置、产物摘要与执行源码快照 |
| `best.pt／last.pt／models.joblib` | 模型与Scaler；角色和协议必须匹配 |
| `records.npz／predictions.csv／bootstrap*.npz` | 原始logits／决定与共享统计抽样 |

2026-11-19的[实体迁移](shared/directory-migration.md)已核对177实体／2,384文件。旧`outputs/时间戳`junction／hardlink、[路径解析表](path-map.json)和预期SHA-256供原协议兼容访问，不能作为垃圾目录递归删除。第十四轮[正式](round14/recovery-map.json)、[支持](round14/recovery-map-support.json)和[维护](round14/recovery-map-maintenance.json)恢复清单保留原字节。

第十四轮已封存122份正式执行源码与自动报告，维护只新增解释、导航和独立检查。五组正式权重、预测、阈值、抽样、轨迹、失败与成本异常留本地。GitHub范围、运行入口及归档规则见[维护指南](../guides/maintenance.md)和[上传说明](../guides/github.md)。历史清理记录从[shared](shared/README.md)进入，课程与双语演示使用各自版本清单。

[当前状态](../project-status.md) · [文档索引](../README.md) · [历史公开报告](publication/README.md) · [运行指南](../guides/running.md)
