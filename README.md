# ECE4450J Final Project

图像分类错误检测与低可靠性拒答项目。已实现**风险引导的按需辅助错误检测（Risk-Guided Conditional Auxiliary Error Detection，C25-A）**，根据主模型风险评分决定是否调用辅助模型。SURE 作为文献 baseline 参与五种子比较，配对受扰监督与正确性排序作为项目改进探索，已完成八组小规模消融。当前自主方案的收益仍有限，最终主方法待进一步验证。

第二十四轮固定 SURE 答案后，用冻结受扰 CE 给该答案的概率拒答。新增四类扰动的 risk@90 降低 1.5899 pp，高置信错误减少，分类 accuracy 逐位不变；预设拒答门槛通过，但需要第二次主干前向。[协议、结果与复现](docs/experiments/round24/README.md)

第十八轮在两个冻结 SURE 分类器上比较了 MSP 与轻量错误预测头。加入内部特征后，历史 CIFAR-10-C 条件的错误检测 AUROC 微升，risk@90 同时微升，未达到扩展门槛。[结果、图表与复现](docs/experiments/round18/README.md)

第二十轮在两个冻结 SURE 的 layer3 后增加 2,570 参数早退出口，并以学习式门控路由到完整主干。干净 Holdout 的 30% 早退率冻结后，E−B 的受扰 AUROC 差为 −0.00388、risk@90 差为 +0.097 pp，两个 seed 的真实 batch 1 时延分别劣化 23.50% 和 35.49%，轻量 early-exit 保留门槛未通过。[协议、结果与复现](docs/experiments/round20/README.md)

第二十一轮复用同一蒸馏出口，把干净阈值提高到 40%。质量检查通过，但受扰数据自然早退率仅 26.48%／27.11%，低于开发集估计的 63.37%–64.86% 加速所需率；两个 seed 的真实 batch 1 时延分别劣化 9.53% 和 13.48%，保留门槛仍未通过。[协议、结果与复现](docs/experiments/round21/README.md)

## 项目方法与贡献归属

| 方案 | 项目中的角色 | 来源与实测状态 |
| --- | --- | --- |
| C25-A 按需辅助 | 已完成的项目方案 | 本项目组合主模型风险评分、条件辅助调用和错误检测，五组收益有限，已完成质量／成本评价 |
| MSP、Margin、Entropy、DOCTOR、三成员 Deep Ensemble、SURE | 文献 baseline | 按原方法引用，SURE 已完成五种子适配与历史比较 |
| SURE 加受扰监督、正确性定向同图排序及组合 | 项目改进探索与消融 | 仅排序有小规模正向结果，完整组合未通过训练扩展门槛，最终主方法待验证 |

项目工作包括调用策略与模块组合、适配实现、受控消融、分组统计和失败分析。使用的已有模块逐项标明来源，具体组合的原创性和增量效果需要先例核查与实验支撑。[按需辅助方案](docs/experiments/round14/README.md) · [模块来源与先例](docs/research/sure-extensions-and-prior-art.md)

## 已有按需辅助方案的效果

C25-A 先执行主模型和 R0 风险评分，风险超过冻结阈值时调用辅助模型并改用 R1 风险评分，最后根据评分接受或拒绝预测。分类答案来自主模型，Accuracy、分类 ECE15 和高置信错误使用该分类概率，AUROC 和风险—覆盖率曲线使用 C25-A 评分。

五组评价中，C25-A 相对 MSP 的平均 M 在 CINIC 和 STL 九类分别降低 0.6689、0.6305 个百分点，五组均改善，配对层次 bootstrap95 区间分别为 [−0.7908, −0.5584] 和 [−0.8398, −0.4195] 个百分点。M 为干净与配对受扰 risk@90 的平均。相对全量辅助的质量保持门槛未通过，事后共同去除含超长请求的块后，两域单图成本节省点数为 34.69%、38.33%。[五组正式结果与区间](docs/experiments/round14/README.md) · [完整成本与异常](docs/experiments/round14/cost-events/README.md)

CIFAR-10 干净／配对受扰的 Error AUROC，MSP 为 0.9274／0.8904，C25-A 为 0.9314／0.8957。CINIC 对应为 0.8084／0.7896 与 0.8141／0.7961，STL 对应为 0.8632／0.8257 与 0.8664／0.8311。风险排序改善幅度有限，SURE 文献 baseline 的整体分类与可靠性指标更高。[B3 完整指标与曲线](docs/experiments/round16/b3/README.md)

固定 seed 42 分类答案的 B3 对照显示，三名成员给该答案的平均概率能把 12 个受扰条件的 risk@90 从 23.8611% 降到 23.1435%，95% 配对区间为 [−0.8241, −0.6203] 个百分点。该评分把 583 个 seed 42 的 MSP ≥0.95 错误事件新拦下，只新放行 7 个，表明集成收益包含独立于改答案的错误排序信号。历史 CIFAR-10-C 仍只作固定模型配对诊断。[固定答案对照](docs/experiments/b3-ensemble/fixed-answer.md)

固定答案的成员数扩展轮流使用 seed 42、43、44 作为主模型。三个主模型平均后，两名评分成员把受扰 risk@90 降低 0.6605 个百分点，第三名成员再降低 0.2001 个百分点，后者 95% 区间为 [−0.2358, −0.1648] 个百分点。第三名成员对高置信错误的增量集中在成员存在分歧的错误上；三名成员一致选错时拦截率仍只有 0.37%。[成员数扩展](docs/experiments/b3-ensemble/member-scaling.md)

## 改进探索与八组消融

**结果按 B3 推荐的 Accuracy、calibration、error-detection AUROC 和 risk–coverage curve 展示，并增加高置信错误数。** Calibration 采用分类 MSP 的 15 箱等宽 ECE，高置信错误采用分类 MSP ≥ 0.99。

第十七轮两种子、八组预实验已完成，共 16 次训练、960 epoch。Train 使用 12,000 张完整近重复组图片，Validation 使用原划分的 3,901 张。下表数值依次为干净／配对受扰，Accuracy、ECE15 和 AUROC 为 seed 142、242 的等权平均，高置信错误为两种子合计。各方法使用自己的最终分类答案。

| 预实验方法 | Accuracy ↑ | ECE15 ↓ | Error AUROC ↑ | 高置信错误数 |
| --- | ---: | ---: | ---: | ---: |
| SURE | 89.75% / 79.34% | 1.91% / 6.80% | 0.9110 / 0.8747 | 8 / 8 |
| SURE + 受扰 CE | 89.37% / 87.85% | 2.44% / 2.46% | 0.9095 / 0.8980 | 6 / 8 |
| SURE + 同图正确性排序 | 89.73% / 82.77% | 1.21% / 2.12% | 0.9085 / 0.8812 | 3 / 5 |
| SURE + 受扰 CE + 正确性定向同图排序 | 88.18% / 86.85% | 1.76% / 1.61% | 0.9094 / 0.8927 | 1 / 2 |

每视图每种方法共 7,802 次预测，高置信预测总数与逐 seed 的整数错误数见完整表。受扰 CE 提高受扰分类和识错表现，仅排序改善校准并保持接近 SURE 的干净准确率。组合的校准误差和高置信错误更少，同时其干净及受扰准确率低于受扰 CE。八组均已展示。[完整 B3 指标与风险—覆盖率曲线](docs/experiments/round17/b3/README.md)

仅同图正确性排序相对同规模 SURE，干净 accuracy 变化 −0.0128 pp，受扰 accuracy 提高 3.4350 pp，M 从 10.5597% 降至 8.9291%，配对组 bootstrap95 差值区间为 [−1.9615, −1.2671] pp。该候选的完整规模训练尚待验证。完整组合相对受扰 CE，M 增加 0.7477 pp，干净 accuracy 下降 1.1920 pp，受扰 accuracy 下降 0.9997 pp。以上结果来自固定两个 seed、12,000 张 Train 的历史 Validation。[消融与区间](docs/experiments/round17/results.md)

原固定筛选使用 M，即干净与配对受扰 risk@90 的平均值。组合相对 SURE 的平均 M 降低 3.00 pp，干净准确率下降 1.56 pp，相对受扰 CE 的 M 增加 0.75 pp，配对近重复组 bootstrap95 为 [+0.43, +1.13] pp。准确率保持和排序增量两个门槛未通过，本轮止于预实验。区间条件于两个固定种子及历史 Validation。[已执行协议、消融与区间](docs/experiments/round17/results.md)

16 次训练曲线累计 4.845 GPU 小时。SURE、受扰 CE、仅排序和组合的平均单图延迟分别为 2.633、2.629、2.623、2.638 ms。24,768 次计时请求经原批大小重放，分类答案及分数逐位一致，初次跨批大小分数检查失败和最大 4.87×10⁻⁶ 差异保留在报告中。[训练与成本](docs/experiments/round17/results.md#训练和推理成本) · [复现入口](docs/experiments/round17/README.md#入口和复现)

## SURE 文献 baseline 与五种子历史比较

SURE 的方法贡献归原论文作者，本项目完成配方适配、训练和对照评价。第十六轮的两个开发种子通过预设扩展门槛，随后补齐五个种子，每个训练 200 轮。下表展示历史 CIFAR-10 干净图像结果，各指标按五种子等权平均，高置信计数合计 50,000 次预测事件。[SURE 原论文](https://arxiv.org/html/2403.00543)

| 方法 | Accuracy ↑ | ECE15 ↓ | Error AUROC ↑ | 高置信错误数 | 高置信预测数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 ResNet-18 + MSP | 94.73% | 3.04% | 0.9274 | 476 | 42,952 |
| C25-A | 94.73% | 3.04% | 0.9314 | 476 | 42,952 |
| 三成员 Deep Ensemble | 95.55% | 1.05% | 0.9431 | 180 | 40,913 |
| SURE 文献 baseline | 95.80% | 0.94% | 0.9494 | 17 | 29,189 |

CIFAR-10-C 四类干扰的强度 1、3、5 准确率及各强度 ECE15、AUROC、高置信错误已补齐。SURE 在运动模糊、雾和 JPEG 压缩上准确率更高，高斯噪声三个强度的准确率均低于普通 MSP。CIFAR-10、CINIC valid 与 STL 的干净／配对受扰风险—覆盖率曲线和逐种子表见[B3 历史比较](docs/experiments/round16/b3/README.md)。

原协议中，SURE 相对同种子 MSP 的平均 M 在 CIFAR-10、CINIC valid、STL 分别降低 1.50、2.87、2.22 个百分点。种子与近重复组配对 bootstrap 的 95% 区间分别为 [−1.83, −1.17]、[−3.29, −2.44]、[−2.80, −1.64] 个百分点。CINIC 和 STL 已参与多轮实验，采用历史数据比较范围。[已执行实验与原统计证据](docs/experiments/round16/README.md)

五次 SURE 训练的各轮耗时合计 16.72 小时。RTX 5070 Ti Laptop GPU 上，五种子平均单图延迟分别为 SURE 15.62 ms、MSP 14.80 ms、C25-A 21.21 ms、三成员集成 42.12 ms。77 组逐图评价、15 组统计及 30,960 次推理请求已复核，274 项测试通过。[推理成本](docs/experiments/round16/evidence/cost.csv) · [逐种子差值和区间](docs/experiments/round16/evidence/paired-intervals.csv)

## 既有实验

**第十五轮训练、五组正式评价、统计和成本审计已完成。** 加权／轻量辅助均未通过两组开发筛选；入选方案使用原 ResNet-18 辅助，调用时等权平均两个分类概率。4,458张STL同来源新样本的干净准确率从82.2746%提高到83.0462%，但保留90%结果的平均风险M从18.6444%变为18.6594%，没有稳定改善。分类纠错及单图成本通过，主要质量与质量保持未通过；相对原全量辅助，CINIC／STL单图平均节省36.36%／39.10%。见[前后指标与结论](docs/experiments/round15/comparison.md)、[开发比较](docs/experiments/round15/development.md)、[正式全结果](docs/experiments/round15/results.md)和[执行与恢复](docs/experiments/round15/execution.md)。

**第十四轮五组完整 pipeline 与 STL-10 九类确认已完成。** 按需辅助 A 相对 MSP 的平均风险 M 在 CINIC 降低 **0.6689 pp**、STL 降低 **0.6305 pp**；五组均改善，两域的 seed t95 与层次 bootstrap95 区间均低于零。相对始终调用辅助的预定质量保持目标未通过，三成员 Deep Ensemble 的绝对风险最低。M 为干净与配对受扰 risk@90 的平均值，越低越好。完整数值见[正式结果与证据](docs/experiments/round14/README.md)，原实验键保留在协议与来源数据中用于复现。

按需辅助 A 单图耗时约为 MSP 的 **1.40／1.33 倍**。相对始终调用辅助的原始节省 **98.10%／42.61%** 分别受到系统睡眠和原因未知慢请求影响；事后共同去除对应块后的节省点数为 **34.69%／38.33%**，没有新增区间，不替代正式判据。[成本异常及来源](docs/experiments/round14/cost-events/README.md)保留全部原值。

**Early-exit 已探索。** 第七轮真实主干提前分类有加速，但确认集风险超限；第八轮公平计时未通过完整成本门槛；第九轮提前拒答停于 Policy，第十轮跨层评分停于 Fit。当前方法只跳过辅助模型，与主干 early-exit 分别记录。[历史证据与下一步判断](docs/research/early-exit-round14-assessment.md)说明哪些结果已测、哪些方案仍是建议。

## 收尾状态

第十七轮已按固定门槛完成预实验终点，完整组合保留负结果。当前 C25-A 收益有限，仅同图正确性排序已有小规模改善，完整规模效果仍待验证。以取得效果较强的自主方法为目标，当前实验尚不足以确定最终主方法。SURE 保留为文献 baseline。课程报告与课件的最新实验同步、成员实质贡献、人工排练及课程平台提交仍待完成。[当前状态](docs/project-status.md#收尾评估) · [课程材料](docs/course/README.md)

## 从这里进入

| 要看什么 | 入口 |
| --- | --- |
| 第十七轮受扰 CE、正确性排序和八组增量消融 | [预实验结果、区间与固定门槛](docs/experiments/round17/README.md) |
| 第十六轮 SURE 单模型五种子分类风险、集成对照及计时 | [历史数据比较与逐图复核](docs/experiments/round16/README.md) |
| 第十五轮辅助差异化、按需纠错与新样本结果 | [指标比较](docs/experiments/round15/comparison.md)、[完整结果](docs/experiments/round15/results.md)、[阶段与归档核验](docs/experiments/round15/execution.md) |
| 第十四轮五组实验、baseline 与统计区间 | [第十四轮](docs/experiments/round14/README.md)、[风险—覆盖率曲线](docs/experiments/round14/curves/README.md) |
| 已试方法及每轮停止原因 | [实验索引](docs/experiments/README.md)、[当前状态](docs/project-status.md) |
| 简历效果与下一步方法 | [效果评估与实验建议](docs/research/resume-effectiveness-and-next-methods.md)、[研究索引](docs/research/README.md) |
| Early-exit 是否值得继续 | [本次评估](docs/research/early-exit-round14-assessment.md)、[原文与作者代码核查](docs/research/early-exit-and-low-cost-rm.md) |
| 数据划分、泄露审计与结论范围 | [历史数据审计](docs/experiments/shared/data-leakage-audit-20261121.md)、[本轮固定计划](docs/experiments/round14/plan.md) |
| 所有运行、正式来源与恢复路径 | [运行登记](docs/experiments/runs.json)、[完整清单](docs/experiments/inventory.md)、[第十四轮恢复](docs/experiments/round14/execution.md) |
| 环境、训练、审计与回放命令 | [环境准备](docs/guides/environment.md)、[运行指南](docs/guides/running.md)、[脚本索引](scripts/README.md) |
| 实验列表、产物核验与追加登记 | [统一仓库管理](docs/guides/maintenance.md#统一管理入口) |
| 当前课程材料与中英文演示 | [课程交付](docs/course/README.md)、[双语演示及验证范围](docs/presentations/current-method-20261120/README.md) |
| 仓库维护、归档、清理与发布 | [维护规则](docs/guides/maintenance.md)、[导航整理记录](docs/experiments/shared/history/maintenance-20261125-navigation.md)、[GitHub范围](docs/guides/github.md) |
| 历史公开报告与全部文档 | [第十至十三轮公开证据](docs/experiments/publication/README.md)、[文档索引](docs/README.md) |

第十四轮共15个模型、3,000 epoch，五组共用近重复组隔离划分，每组重新拟合可靠性模型与阈值；当前通过的审计和来源字节保留。早期各轮数据被反复使用，2026-11-21审计还发现旧跨集合近重复和正式 RM 对旧 Policy／Check 的训练重叠；它们按历史范围解释，不合并为本轮训练重复证据。

**中英文演示及课程 presentation 的 PPT／PDF 已重构为六部分教学结构**：11 页主讲＋5 页隐藏问答，按 Motivation、Method、Result / comparison、Analysis、Limitation、Conclusion 解释概念、五组结果与第十四轮真实错误案例。两版已用 PowerPoint 原生逐页渲染，16 页 PDF 另经 Poppler 复核，见[课件与下载](docs/presentations/current-method-20261120/README.md)及[错误分析](docs/presentations/current-method-20261120/error-analysis.md)。正式 Demo、其他课程 PDF 与历史 ZIP 沿用各自封存版本。团队为 Duo Lin（524370910195）和Ziheng Shao（524370910255）；实际贡献、人工排练和平台提交以[课程入口](docs/course/README.md)为准。

## 文件夹与运行

| 位置 | 内容 |
| --- | --- |
| `src/`、`scripts/`、`tests/` | 模型／特征／路由、阶段入口与核心验证；见[源码导航](src/README.md) |
| `docs/experiments/<ID>/` | 同轮计划、结果、复核、图表及小型证据 |
| `docs/research/`、`docs/references/` | 文献核查、未实施建议与原文 |
| `docs/course/`、`docs/presentations/` | 各自版本的交付成品与来源清单 |
| `data/` | 本地完整数据及固定划分，不纳入Git |
| `outputs/experiments/<ID>/` | `runs／audits／analysis／history`，大数组、权重与完整轨迹留本地 |
| `outputs/_archive/`、旧路径兼容链接 | 历史课程／工具／ZIP及原协议恢复入口 |
| `.venv/`、`outputs/presentations/tooling/` | 本地材料工具环境；实验使用Conda `ece4450j` |

在项目根目录使用现有Conda实验环境：

```powershell
conda activate ece4450j
python -m scripts.repository list
python -m scripts.repository check --experiment round16 --verify-artifacts
python -m unittest discover -s tests -v
python -m scripts.replay_submission
```

GitHub保存代码、中文文档、图表和小型证据；完整数据、模型、预测、抽样、逐请求计时及ZIP留本地。历史源码、失败与负结果按原摘要保留；本次清理范围和逐文件凭证见[整理记录](docs/experiments/shared/history/maintenance-20261122-followup/README.md)。
