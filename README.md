# ECE4450J Final Project

图像分类错误检测与低可靠性拒答项目。当前方法正式名称为**风险引导的按需辅助错误检测（Risk-Guided Conditional Auxiliary Error Detection）**：先完成 ResNet-18 主模型推理，用初始错误评分决定是否调用辅助模型，再给出可靠性与接受决定。主模型的类别预测保持不变。

**第十五轮训练、五组正式评价、统计和成本审计已完成，继续保留现行方案。** 加权／轻量辅助均未通过两组开发筛选；入选方案使用原 ResNet-18 辅助，调用时等权平均两个分类概率。4,458张STL同来源新样本的干净准确率从82.2746%提高到83.0462%，但保留90%结果的平均风险M从18.6444%变为18.6594%，没有稳定改善。分类纠错及单图成本通过，主要质量与质量保持未通过；相对原全量辅助，CINIC／STL单图平均节省36.36%／39.10%。见[前后指标与结论](docs/experiments/round15/comparison.md)、[开发比较](docs/experiments/round15/development.md)、[正式全结果](docs/experiments/round15/results.md)和[执行与恢复](docs/experiments/round15/execution.md)。

**第十四轮五组完整 pipeline 与 STL-10 九类确认已完成。** 按需辅助 A 相对 MSP 的平均风险 M 在 CINIC 降低 **0.6689 pp**、STL 降低 **0.6305 pp**；五组均改善，两域的 seed t95 与层次 bootstrap95 区间均低于零。相对始终调用辅助的预定质量保持目标未通过，三成员 Deep Ensemble 的绝对风险最低。M 为干净与配对受扰 risk@90 的平均值，越低越好。完整数值见[正式结果与证据](docs/experiments/round14/README.md)，原实验键保留在协议与来源数据中用于复现。

按需辅助 A 单图耗时约为 MSP 的 **1.40／1.33 倍**。相对始终调用辅助的原始节省 **98.10%／42.61%** 分别受到系统睡眠和原因未知慢请求影响；事后共同去除对应块后的节省点数为 **34.69%／38.33%**，没有新增区间，不替代正式判据。[成本异常及来源](docs/experiments/round14/cost-events/README.md)保留全部原值。

**Early-exit 已探索。** 第七轮真实主干提前分类有加速，但确认集风险超限；第八轮公平计时未通过完整成本门槛；第九轮提前拒答停于 Policy，第十轮跨层评分停于 Fit。当前方法只跳过辅助模型，与主干 early-exit 分别记录。[历史证据与下一步判断](docs/research/early-exit-round14-assessment.md)说明哪些结果已测、哪些方案仍是建议。

## 从这里进入

| 要看什么 | 入口 |
| --- | --- |
| 第十六轮 SURE 单模型五种子分类风险、集成对照及计时 | [历史数据比较与逐图复核](docs/experiments/round16/README.md) |
| 第十五轮辅助差异化、按需纠错与新样本结果 | [指标比较](docs/experiments/round15/comparison.md)、[完整结果](docs/experiments/round15/results.md)、[阶段与归档核验](docs/experiments/round15/execution.md) |
| 当前五组实验、全部 baseline 与统计区间 | [第十四轮](docs/experiments/round14/README.md)、[风险—覆盖率曲线](docs/experiments/round14/curves/README.md) |
| 已试方法及每轮停止原因 | [实验索引](docs/experiments/README.md)、[当前状态](docs/project-status.md) |
| 简历效果与下一步方法 | [效果评估与实验建议](docs/research/resume-effectiveness-and-next-methods.md)、[研究索引](docs/research/README.md) |
| Early-exit 是否值得继续 | [本次评估](docs/research/early-exit-round14-assessment.md)、[原文与作者代码核查](docs/research/early-exit-and-low-cost-rm.md) |
| 数据划分、泄露审计与结论范围 | [历史数据审计](docs/experiments/shared/data-leakage-audit-20261121.md)、[本轮固定计划](docs/experiments/round14/plan.md) |
| 所有运行、正式来源与恢复路径 | [运行登记](docs/experiments/runs.json)、[完整清单](docs/experiments/inventory.md)、[第十四轮恢复](docs/experiments/round14/execution.md) |
| 环境、训练、审计与回放命令 | [环境准备](docs/guides/environment.md)、[运行指南](docs/guides/running.md)、[脚本索引](scripts/README.md) |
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
python -m unittest discover -s tests -v
python -m scripts.replay_submission
```

GitHub保存代码、中文文档、图表和小型证据；完整数据、模型、预测、抽样、逐请求计时及ZIP留本地。历史源码、失败与负结果按原摘要保留；本次清理范围和逐文件凭证见[整理记录](docs/experiments/shared/history/maintenance-20261122-followup/README.md)。
