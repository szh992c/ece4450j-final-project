# ECE4450J Final Project

图像分类错误检测与低可靠性拒答项目。项目研究使用分类器置信度、风险评分与辅助模型识别不可靠预测，并在固定覆盖率下评估分类风险。第十四轮建立了**风险引导的按需辅助错误检测（Risk-Guided Conditional Auxiliary Error Detection）**，第十六轮进一步比较了使用 SURE 训练的 ResNet-18 单模型。

## 最新结果

第十六轮的两个开发种子通过预设扩展门槛，随后补齐五个种子，每个训练 200 轮。下表的 M 为干净图像和配对受扰图像各自 risk@90 的平均值，risk@90 是按风险分数接受 90% 预测后的错误比例。数值为五种子平均，每种方法以自己的最终分类计算错误。

| 历史数据集 | 普通 ResNet-18 + MSP | C25-A | 三成员 Deep Ensemble | SURE 单模型 |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | 6.23% | 5.94% | 5.37% | **4.72%** |
| CINIC valid | 31.13% | 30.46% | 29.22% | **28.26%** |
| STL | 20.02% | 19.39% | 18.61% | **17.80%** |

三个数据集上，SURE 相对同种子 MSP 的平均 M 分别降低 1.50、2.87、2.22 个百分点，五个种子均有下降。种子与近重复组配对 bootstrap 的 95% 区间分别为 [−1.83, −1.17]、[−3.29, −2.44]、[−2.80, −1.64] 个百分点。干净 CINIC valid 的平均准确率从 68.48% 提高至 71.39%。CINIC 和 STL 已参与多轮实验，这些结果属于历史数据比较。CIFAR-10-C 的 12 个条件中，SURE 在 10 个条件降低平均 risk@90，高斯噪声强度 1 和 3 分别升高 0.23 和 1.35 个百分点。[实验与完整证据](docs/experiments/round16/README.md)

五次 SURE 训练的各轮耗时合计 16.72 小时。RTX 5070 Ti Laptop GPU 上，五种子平均单图延迟分别为 SURE 15.62 ms、MSP 14.80 ms、C25-A 21.21 ms、三成员集成 42.12 ms。77 组逐图评价、15 组统计及 30,960 次推理请求已复核，274 项测试通过。[推理成本](docs/experiments/round16/evidence/cost.csv) · [逐种子差值和区间](docs/experiments/round16/evidence/paired-intervals.csv)

## 既有实验

**第十五轮训练、五组正式评价、统计和成本审计已完成。** 加权／轻量辅助均未通过两组开发筛选；入选方案使用原 ResNet-18 辅助，调用时等权平均两个分类概率。4,458张STL同来源新样本的干净准确率从82.2746%提高到83.0462%，但保留90%结果的平均风险M从18.6444%变为18.6594%，没有稳定改善。分类纠错及单图成本通过，主要质量与质量保持未通过；相对原全量辅助，CINIC／STL单图平均节省36.36%／39.10%。见[前后指标与结论](docs/experiments/round15/comparison.md)、[开发比较](docs/experiments/round15/development.md)、[正式全结果](docs/experiments/round15/results.md)和[执行与恢复](docs/experiments/round15/execution.md)。

**第十四轮五组完整 pipeline 与 STL-10 九类确认已完成。** 按需辅助 A 相对 MSP 的平均风险 M 在 CINIC 降低 **0.6689 pp**、STL 降低 **0.6305 pp**；五组均改善，两域的 seed t95 与层次 bootstrap95 区间均低于零。相对始终调用辅助的预定质量保持目标未通过，三成员 Deep Ensemble 的绝对风险最低。M 为干净与配对受扰 risk@90 的平均值，越低越好。完整数值见[正式结果与证据](docs/experiments/round14/README.md)，原实验键保留在协议与来源数据中用于复现。

按需辅助 A 单图耗时约为 MSP 的 **1.40／1.33 倍**。相对始终调用辅助的原始节省 **98.10%／42.61%** 分别受到系统睡眠和原因未知慢请求影响；事后共同去除对应块后的节省点数为 **34.69%／38.33%**，没有新增区间，不替代正式判据。[成本异常及来源](docs/experiments/round14/cost-events/README.md)保留全部原值。

**Early-exit 已探索。** 第七轮真实主干提前分类有加速，但确认集风险超限；第八轮公平计时未通过完整成本门槛；第九轮提前拒答停于 Policy，第十轮跨层评分停于 Fit。当前方法只跳过辅助模型，与主干 early-exit 分别记录。[历史证据与下一步判断](docs/research/early-exit-round14-assessment.md)说明哪些结果已测、哪些方案仍是建议。

## 从这里进入

| 要看什么 | 入口 |
| --- | --- |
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
