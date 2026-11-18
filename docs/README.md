# 文档索引

先看[当前进度](project-status.md)，需要找模型／缓存时看[实验索引](experiments/README.md)。[返回项目首页](../README.md)

课程B3当前交付：[三模型Ensemble质量／成本](experiments/b3-ensemble-results.md)、[一页英文Proposal与七分钟成品](course/README.md)、[EDA与受扰案例](course/eda-and-corruption-cases.md)。团队为Duo Lin（524370910195）和Ziheng Shao（524370910255），实际贡献、人工核验排练与平台提交待补。[GitHub上传说明](guides/github.md)区分仓库文件与本地复现产物。历史[课程要求核查](course/b3-requirements-and-progress.md)保留当时状态，最新进度以课程入口为准。

最新完成：[第八轮结果](experiments/round8-results.md)，包含公平成本、固定路由和过拟合证据；完整成本门槛未通过，按[执行计划](experiments/round8-cost-first-plan.md)停止扩展。

最新完成：[第九轮提前识错结果](experiments/round9-results.md)，D1五折筛查通过，但Policy早拒未达到预定质量门槛；按计划停止，未进入Check或性能优化。[第九轮计划](experiments/round9-early-error-plan.md)。

2026-11-17 新增[剪枝与拒答质量研究](research/pruning-and-selective-quality.md)：比较 SkipNet／BlockDrop、ZTW／BYOT、SelectiveNet 与 DepGraph，区分计算优化、出口训练和同预算拒答质量。仅完成原文／作者代码核查，尚未训练新候选。

| 目录／入口 | 用途 |
| --- | --- |
| [project-status.md](project-status.md) | 当前做到哪一步、模型别名、数据使用状态与待办 |
| [guides/environment.md](guides/environment.md) | Conda、CUDA／CPU、依赖与环境检查 |
| [guides/running.md](guides/running.md) | 从原 README 整理出的训练、回放、Demo 和复现命令 |
| [guides/github.md](guides/github.md) | GitHub文件范围、`.gitignore`／`.gitkeep`与提交步骤 |
| [guides/folders.md](guides/folders.md) | 当前文件夹用途、归档位置和恢复方法 |
| [experiments/](experiments/README.md) | 各阶段采用的运行目录、完整清单与机器可读登记表 |
| [experiments/cleanup-20261118-evening.md](experiments/cleanup-20261118-evening.md) | 最新归档／删除范围、完整性核验与恢复方式 |
| [research/](research/confidence-heads-and-related-work.md) | 文献核查与尚未实施的方法建议 |
| [references/](references/README.md) | 本地论文 PDF |
| [course/](course/README.md) | 课程材料来源、成品和提交事项 |
| [reviews/](reviews/validation-baselines-review.md) | 专项代码／统计复核记录 |

## 历史方案与实验报告

这些文件保留原路径，避免破坏实验配置中的输入摘要及既有链接。日期、指标和测试数量按当时阶段解释；最新状态以进度总览为准。

| 阶段 | 方案／数据／过程 | 结果 |
| --- | --- | --- |
| 原项目 | [Project Plan V4.1](project-plan.md) | [正式实验与 Demo](final-experiments.md) |
| 分类器 | [试跑](smoke-test.md)、[200 轮训练](classifier-training.md) | [Validation 基线](validation-baselines.md) |
| 可靠性模型 | [6,000 张训练特征](reliability-train-data.md) | [RM-Clean MVP](rm-clean-mvp.md)、[RM-Augmented](rm-augmented-development.md) |
| 前期诊断 | [Norm 与信息冗余](reliability-bottlenecks.md) | 同文中的分组／学习曲线与局限 |
| 第一轮 | [原型／kNN 方案](geometry-round1-plan.md) | [第一轮结果](geometry-round1-results.md) |
| 第二轮 | [距离／稳定性方案](reliability-round2-plan.md) | [第二轮结果](reliability-round2-results.md) |
| 第三轮 | [增强／阈值／新数据方案](reliability-round3-plan.md) | [第三轮结果](reliability-round3-results.md) |
| 第四轮 | [非线性／辅助模型方案](reliability-round4-plan.md) | [第四轮结果](reliability-round4-results.md) |
| 第五轮 | [完整表示头方案](experiments/round5-plan.md) | [第五轮结果](experiments/round5-results.md) |
| 第六轮 | [ConfidNet 原法核验与适配](experiments/round6-plan.md) | [第六轮结果](experiments/round6-results.md) |
| 补充诊断 | 现有缓存、两个固定特征方案的分组交叉验证 | [RM 改进空间分析](experiments/rm-improvement-analysis.md) |
| 第七轮（完成，未通过新增确认） | [批准计划](experiments/round7-low-cost-plan.md)、[方法适配](experiments/round7-method-adaptation.md) | [结果与停止决定](experiments/round7-results.md) |
| 第八轮（完成，成本门槛未通过） | [成本优先计划](experiments/round8-cost-first-plan.md) | [结果](experiments/round8-results.md)、[完整指标复核](experiments/round8-metric-confirmation.md) |
| 第九轮（完成，Policy未通过） | [提前识错与拒答剪枝计划](experiments/round9-early-error-plan.md) | [结果与停止](experiments/round9-results.md)、[评审限制](reviews/early-error-round9-review.md) |
| 工程成本补测 | 四个已有方法的完整推理计时，未重训 | [效果与成本分析](experiments/reliability-cost-analysis.md) |
| 早期方案与相关先例 | 八方法成本补测、六篇原文核查 | [RM 成本与文献重合](research/rm-cost-and-prior-art.md) |
| 提前退出研究 | SDN／ZTW／PTEENet／EERO／RC-EENN／CalexNet 等原文、作者代码与 ResNet 结构核查 | [单次推理 RM 与 early-stop](research/early-exit-and-low-cost-rm.md) |

文献研究：[基线选择](research/reliability-baselines.md)、[置信度头与同类工作](research/confidence-heads-and-related-work.md)。研究建议不等于已实现或已验证。
