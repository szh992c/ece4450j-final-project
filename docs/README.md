# 文档索引

先看[当前进度](project-status.md)，需要找模型／缓存时看[实验索引](experiments/README.md)。[返回项目首页](../README.md)

第十四轮已完成十五成员、五组完整 pipeline、STL 九类确认与完整成本，C25-A 相对 MSP 的五组平均 M 差为 CINIC -0.6689 pp、STL 九类 -0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。 [结果与证据](experiments/round14/README.md) · [执行与恢复](experiments/round14/execution.md) · [成本异常](experiments/round14/cost-events/README.md) · [归档](experiments/round14/archives-support.md)。

第十三轮历史结果：[按需辅助调用](experiments/round13/results.md)，25%开发档位固定，valid质量及复验通过，三池单图成本全部达标；250,560调用／六进程／三池10,000次bootstrap和不计时决定重放独立核验通过。该轮没有新增训练或LR拟合。[固定计划](experiments/round13/plan.md) · [复核与失败](experiments/round13/review.md)。

当前方法演示：[中英文两版PPTX、PDF与七分钟排练稿](presentations/current-method-20261120/README.md)，A「清晰教学」，8页主讲＋3页隐藏备份，已在PowerPoint渲染并核对表格／工作簿数据；新增课件另存，旧课程包保持原版本。

最新完成：[第十二轮冻结R1独立确认](experiments/round12/results.md)，69,373张CINIC ImageNet来源排重原图，主版／复验均达固定质量门槛；七方法完整指标、全部2,000次配对bootstrap和125,280次成本调用独立复算通过。无新训练或LR拟合，Demo和课程包未升级。[计划](experiments/round12/plan.md) · [复核](experiments/round12/review.md)

最新完成：[第十一轮独立模型识错](experiments/round11/results.md)，内部Fit／Policy／Check通过，官方CINIC灰度输入契约失败停止，独立质量未确认；[计划](experiments/round11/plan.md)、[复核](experiments/round11/review.md)。实验文档／输出已[按实体分组并核验兼容](experiments/shared/directory-migration.md)，历史摘要和失败证据保留。

最新完成：[第十轮跨层统一评分与过拟合控制](experiments/round10/results.md)，固定Fit五折未过质量门槛，未进入后续评估阶段；[批准计划](experiments/round10/plan.md)、[实现与证据复核](experiments/round10/review.md)。

课程B3当前交付：[三模型Ensemble质量／成本](experiments/b3-ensemble/results.md)、[一页英文Proposal与七分钟成品](course/README.md)、[EDA与受扰案例](course/eda-and-corruption-cases.md)。团队为Duo Lin（524370910195）和Ziheng Shao（524370910255），实际贡献、人工核验排练与平台提交待补。[GitHub上传说明](guides/github.md)区分仓库文件与本地复现产物。历史[课程要求核查](course/b3-requirements-and-progress.md)保留当时状态，最新进度以课程入口为准。

[当前结果的通俗解释](course/results-explained.md)用图片数量、保留错误率、校准和推理耗时说明两项实验与三模型对照，图表来自本次保存预测的独立复算。

最新完成：[第八轮结果](experiments/round08/results.md)，包含公平成本、固定路由和过拟合证据；完整成本门槛未通过，按[执行计划](experiments/round08/plan.md)停止扩展。

最新完成：[第九轮提前识错结果](experiments/round09/results.md)，D1五折筛查通过，但Policy早拒未达到预定质量门槛；按计划停止，未进入Check或性能优化。[第九轮计划](experiments/round09/plan.md)。

2026-11-17 新增[剪枝与拒答质量研究](research/pruning-and-selective-quality.md)：比较 SkipNet／BlockDrop、ZTW／BYOT、SelectiveNet 与 DepGraph，区分计算优化、出口训练和同预算拒答质量。仅完成原文／作者代码核查，尚未训练新候选。

| 目录／入口 | 用途 |
| --- | --- |
| [project-status.md](project-status.md) | 当前做到哪一步、模型别名、数据使用状态与待办 |
| [guides/environment.md](guides/environment.md) | Conda、CUDA／CPU、依赖与环境检查 |
| [guides/running.md](guides/running.md) | 从原 README 整理出的训练、回放、Demo 和复现命令 |
| [guides/github.md](guides/github.md) | GitHub文件范围、`.gitignore`／`.gitkeep`与提交步骤 |
| [guides/folders.md](guides/folders.md) | 当前文件夹用途、归档位置和恢复方法 |
| [guides/maintenance.md](guides/maintenance.md) | 长期维护约定、封存边界、收尾与发布前检查 |
| [experiments/](experiments/README.md) | 各阶段采用的运行目录、完整清单与机器可读登记表 |
| [experiments/cleanup-20261118-evening.md](experiments/shared/history/cleanup-20261118-evening.md) | 最新归档／删除范围、完整性核验与恢复方式 |
| [research/](research/confidence-heads-and-related-work.md) | 文献核查与尚未实施的方法建议 |
| [references/](references/README.md) | 本地论文 PDF |
| [course/](course/README.md) | 课程材料来源、成品和提交事项 |
| [reviews/](experiments/baseline/review.md) | 专项代码／统计复核记录 |

## 历史方案与实验报告

这些文件按实验分组，旧文件兼容链接及摘要绑定原文快照保留。日期、指标和测试数量按当时阶段解释；最新状态以进度总览为准。

| 阶段 | 方案／数据／过程 | 结果 |
| --- | --- | --- |
| 原项目 | [Project Plan V4.1](experiments/main/plan.md) | [正式实验与 Demo](experiments/main/results.md) |
| 分类器 | [试跑](experiments/baseline/smoke-test.md)、[200 轮训练](experiments/baseline/classifier-training.md) | [Validation 基线](experiments/baseline/results.md) |
| 可靠性模型 | [6,000 张训练特征](experiments/baseline/reliability-train-data.md) | [RM-Clean MVP](experiments/baseline/rm-clean-mvp.md)、[RM-Augmented](experiments/baseline/rm-augmented-development.md) |
| 前期诊断 | [Norm 与信息冗余](experiments/diagnostics/reliability-bottlenecks.md) | 同文中的分组／学习曲线与局限 |
| 第一轮 | [原型／kNN 方案](experiments/round01/plan.md) | [第一轮结果](experiments/round01/results.md) |
| 第二轮 | [距离／稳定性方案](experiments/round02/plan.md) | [第二轮结果](experiments/round02/results.md) |
| 第三轮 | [增强／阈值／新数据方案](experiments/round03/plan.md) | [第三轮结果](experiments/round03/results.md) |
| 第四轮 | [非线性／辅助模型方案](experiments/round04/plan.md) | [第四轮结果](experiments/round04/results.md) |
| 第五轮 | [完整表示头方案](experiments/round05/plan.md) | [第五轮结果](experiments/round05/results.md) |
| 第六轮 | [ConfidNet 原法核验与适配](experiments/round06/plan.md) | [第六轮结果](experiments/round06/results.md) |
| 补充诊断 | 现有缓存、两个固定特征方案的分组交叉验证 | [RM 改进空间分析](experiments/diagnostics/results.md) |
| 第七轮（完成，未通过新增确认） | [批准计划](experiments/round07/plan.md)、[方法适配](experiments/round07/round7-method-adaptation.md) | [结果与停止决定](experiments/round07/results.md) |
| 第八轮（完成，成本门槛未通过） | [成本优先计划](experiments/round08/plan.md) | [结果](experiments/round08/results.md)、[完整指标复核](experiments/round08/round8-metric-confirmation.md) |
| 第九轮（完成，Policy未通过） | [提前识错与拒答剪枝计划](experiments/round09/plan.md) | [结果与停止](experiments/round09/results.md)、[评审限制](experiments/round09/review.md) |
| 工程成本补测 | 四个已有方法的完整推理计时，未重训 | [效果与成本分析](experiments/cost/results.md) |
| 早期方案与相关先例 | 八方法成本补测、六篇原文核查 | [RM 成本与文献重合](research/rm-cost-and-prior-art.md) |
| 提前退出研究 | SDN／ZTW／PTEENet／EERO／RC-EENN／CalexNet 等原文、作者代码与 ResNet 结构核查 | [单次推理 RM 与 early-stop](research/early-exit-and-low-cost-rm.md) |

文献研究：[基线选择](research/reliability-baselines.md)、[置信度头与同类工作](research/confidence-heads-and-related-work.md)。研究建议不等于已实现或已验证。
