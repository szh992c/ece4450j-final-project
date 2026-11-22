# ECE4450J Final Project

基于冻结 ResNet-18 的图像分类错误检测与低可靠性拒答项目。

**第十四轮完整实验、独立复核与归档已完成。** C25-A 相对 MSP 的五组平均 M 差为 CINIC −0.6689 pp、STL 九类 −0.6305 pp；两域 seed t95 与层次 bootstrap95 区间均低于零，五组全部改善。相对完整 R1 的质量保持目标未通过。[本轮结果与证据](docs/experiments/round14/README.md)记录固定划分、五组训练、完整baseline和失败证据。

原始单图成本的 CINIC／STL 平均节省为98.10%／42.61%，分别包含系统睡眠22,303.5秒和原因未知46.37秒的请求。事后共同去除对应块后的节省点数为34.69%／38.33%，不替代正式区间与判据。[异常与来源](docs/experiments/round14/cost-events/README.md)单独解释成本；[维护指南](docs/guides/maintenance.md)说明仓库收尾、恢复和发布检查。

第十三轮历史结果：[按需调用实验](docs/experiments/round13/results.md)开发固定选择25%档位，valid/ImageNet排重后65,904张原图，主版M30.149712%、MSP30.748221%，差−0.598510pp；来源／质量和2,000次配对bootstrap独立重建通过。三池相对完整R1单图均值节省38.04%／34.63%／29.65%，250,560条成本记录与决定重放核对一致。该轮主预测为seed42，没有新增训练或LR拟合。

此前[冻结R1的CINIC test确认](docs/experiments/publication/round12.md)在69,373张原图上M29.486194%，相对正式RM差−0.273880pp，完整单图约为同轮RM的1.75倍。[可直接阅读的公开证据](docs/experiments/publication/README.md)保留第十至十三轮图表、报告和审计摘要；本轮train／valid与旧test分区分别解释。完整数据、模型、逐图缓存、计时和ZIP留在本地，正式Demo及旧课程包保持原版本。

2026-11-21[数据泄露与方法盘点审计](docs/experiments/shared/data-leakage-audit-20261121.md)发现旧CIFAR跨集合近重复（主训练—Test 86对候选，涉及76张Test图）、Fit内3对跨CV折近重复，以及正式RM训练过旧Policy／Check。第十四轮随后按近重复连通组隔离、统一训练范围，并完成五组pipeline重复；旧冻结结果继续按历史范围解释。

[第十一轮](docs/experiments/round11/results.md)的原灰度输入失败及全部历史记录保留；第十二轮复用冻结模型／Scaler／Policy阈值，新增训练与LR拟合均为0。高置信漏错仍多，冻结阈值迁移后覆盖不保持90%，完整限制见结果报告。

实验已[按实体分组](docs/experiments/shared/directory-migration.md)：177个实体、2,384个文件移动前后SHA-256一致，原132项登记与98项恢复映射保留。主实验／B3各130,000条缓存、九／十轮审计和Demo六图18次回放通过；课程成品与ZIP保持当前版本。

**B3课程交付已扩展。** [三模型Ensemble](docs/experiments/b3-ensemble/results.md)干净准确率95.67%，受扰宏平均73.4475%；质量改善伴随约三倍MSP单图时延。严格抽样重推与指标复算通过，一页英文Proposal、训练EDA／受扰案例和8页七分钟主讲成品见[当前课程材料](docs/course/README.md)。团队为Duo Lin（524370910195）和Ziheng Shao（524370910255）；实际贡献、人工核验排练及平台提交待补，历史测试扩展不构成新的独立确认。

第九轮已按“先证明提前识错有效”完成[有界实验](docs/experiments/round09/results.md)：D1 五折 M 改善 0.333333 pp，Policy 提前拒答最多改善 0.148148 pp，未达到 0.20 pp 门槛，按计划停止。没有进入 Check 或性能优化。

## 从这里进入

| 要看什么 | 入口 |
| --- | --- |
| 第十四轮：五组训练重复、STL 九类确认与完整成本 | [固定计划与阶段](docs/experiments/round14/README.md)、[风险与覆盖率](docs/experiments/round14/curves/README.md) |
| 已试方法、baseline选择、重复实验与数据泄露 | [本轮审计与改进建议](docs/experiments/shared/data-leakage-audit-20261121.md) |
| 第十三轮：按需辅助调用与同轮成本 | [结果](docs/experiments/round13/results.md)、[冻结计划](docs/experiments/round13/plan.md)、[复核](docs/experiments/round13/review.md) |
| GitHub可直接显示的最新报告、图表和审计摘要 | [公开结果入口](docs/experiments/publication/README.md) |
| 第十二轮：独立确认、完整指标与两次前向成本 | [展示结果](docs/experiments/publication/round12.md)、[固定计划](docs/experiments/round12/plan.md)、[复核](docs/experiments/round12/review.md) |
| 第十一轮：独立辅助识错与输入失败 | [展示结果](docs/experiments/publication/round11.md)、[固定计划](docs/experiments/round11/plan.md)、[复核](docs/experiments/round11/review.md) |
| 实验分组及兼容路径怎么用 | [分组索引](docs/experiments/README.md)、[迁移清单与核验](docs/experiments/shared/directory-migration.md) |
| B3课程要求、现有证据与下一步优先级 | [课程要求对齐清单](docs/course/b3-requirements-and-progress.md) |
| B3三成员质量／成本及严格审计 | [结果](docs/experiments/b3-ensemble/results.md)、[执行方案](docs/experiments/b3-ensemble/plan.md) |
| 当前进度、结论、待办与模型别名 | [实验进度总览](docs/project-status.md) |
| 第十轮：跨层统一评分与过拟合控制（Fit未通过） | [结果](docs/experiments/round10/results.md)、[批准计划](docs/experiments/round10/plan.md) |
| 第九轮：提前识别最终错误与拒答剪枝（Policy 未通过） | [结果](docs/experiments/round09/results.md)、[计划](docs/experiments/round09/plan.md) |
| 完整指标确认、实际接管代价和 early-stop 机制 | [第八轮补充复核](docs/experiments/round08/round8-metric-confirmation.md) |
| 第八轮：公平成本／固定路由／过拟合诊断（完成） | [结果](docs/experiments/round08/results.md)、[执行计划](docs/experiments/round08/plan.md) |
| 第七轮 SDN 提前退出（完成，确认未通过） | [结果](docs/experiments/round07/results.md)、[批准计划](docs/experiments/round07/plan.md) |
| early-stop 是否可行、与已有方法如何重合 | [提前退出原文核查与方案选择](docs/research/early-exit-and-low-cost-rm.md) |
| 质量不理想时，可参考哪些剪枝与选择方法 | [动态跳块、出口训练与选择性风险](docs/research/pruning-and-selective-quality.md) |
| RM 的实际收益是否值得推理成本 | [效果与成本分析](docs/experiments/cost/results.md) |
| 早期 RM 成本及与已有工作的重合 | [成本与文献核查](docs/research/rm-cost-and-prior-art.md) |
| 模型、缓存、有效结果在哪里 | [实验与产物索引](docs/experiments/README.md) |
| 全部运行、历史版本及失败归档 | [完整目录清单](docs/experiments/inventory.md)、[机器可读登记表](docs/experiments/runs.json) |
| 安装 Conda／CUDA／依赖 | [环境准备](docs/guides/environment.md) |
| 训练、回放、Demo 和复现命令 | [运行指南](docs/guides/running.md) |
| 课程报告、课件和提交包 | [课程材料](docs/course/README.md) |
| 当前结果具体意味着什么 | [通俗解释与图表](docs/course/results-explained.md) |
| GitHub文件范围、忽略规则与提交步骤 | [GitHub上传说明](docs/guides/github.md) |
| 长期维护、收尾与发布前核验 | [维护指南](docs/guides/maintenance.md)、[本次整理凭证](docs/experiments/round14/repository/README.md) |
| 文件夹用途、归档位置与恢复方式 | [文件夹说明](docs/guides/folders.md)、[晚间整理记录](docs/experiments/shared/history/cleanup-20261118-evening.md) |
| 全部文档与论文 | [文档索引](docs/README.md)、[本地论文](docs/references/README.md) |

## 文件夹分工

```text
.
├── README.md                  # 当前入口
├── docs/
│   ├── project-status.md      # 当前进度与待办
│   ├── guides/                # 环境和运行操作
│   ├── experiments/<实验ID>/  # README／plan／results／review与补充材料
│   ├── research/              # 文献核查与未实施建议
│   ├── references/            # 本地论文 PDF
│   ├── course/                # 课程材料来源稿
│   ├── reviews/               # 历史专项评审
│   └── *.md                   # 原方案／报告，保留路径供复现引用
├── src/                       # 模型、特征、指标与正式评估模块
├── scripts/                   # 各轮实验、审计和材料工具
├── tests/                     # 自动测试
├── data/                      # 本地数据及固定划分，不纳入 Git
├── outputs/experiments/<ID>/   # runs／audits／analysis／history，原名不变
├── outputs/                   # 旧路径兼容链接、课程成品及原ZIP
│   └── _archive/              # 保留的课程／工具归档与实验兼容链接
├── requirements.txt           # 固定直接依赖
└── CHANGELOG.md                # 逐次任务变更记录
```

代码导航：[src/README.md](src/README.md)、[scripts/README.md](scripts/README.md)。`.venv/` 是本地课程材料工具环境；实验使用 Conda `ece4450j` 环境。

2026-11-16 已整理本地产物：归档旧版本与试跑，清理已合并下载分片、重复解包副本和 Python 缓存，释放约 1.04 GiB。目录位置、保留原因和恢复方式见[整理记录](docs/experiments/shared/history/cleanup-20261116.md)。

2026-11-18再次整理课程产物：当前文件从[课程材料入口](docs/course/README.md)进入，过时构建和B3历史／失败版本已归档；独有回放产物保留，核对ZIP后清理重复副本及缓存约1.505 GiB。[此前Proposal检查、逐文件证据与恢复映射](docs/experiments/shared/history/cleanup-20261118.md)

晚间再归档旧课程构建／工具和中文提交包，删除核对一致的重复文件、CIFAR下载压缩包与字节码缓存，释放175.82 MiB；1,029个归档文件和2,673个保护文件摘要一致。[当前文件夹说明](docs/guides/folders.md)列出用途和恢复方式。

## 已完成的实验

| 阶段 | 结果入口 | 主要结论 |
| --- | --- | --- |
| 正式主实验 | [最终实验与 Demo](docs/experiments/main/results.md) | RM-Clean 干净 AUROC 0.924725；原四特征增强未确认主指标增益 |
| 第一轮 | [原型与 kNN](docs/experiments/round01/results.md) | 原型有排序收益，kNN 一致率饱和 |
| 第二轮 | [距离与稳定性](docs/experiments/round02/results.md) | 稳定性 C 在增强 Validation 的 90% 保留率处少接受 33 个错误（相对 A） |
| 第三轮 | [增强训练／阈值／CIFAR-10.1](docs/experiments/round03/results.md) | C 的增强训练没有稳定额外收益，固定阈值存在覆盖率迁移 |
| 第四轮 | [非线性／辅助模型／CIFAR-10.2](docs/experiments/round04/results.md) | Aux-LR 干净排序略增，主要拒答指标未稳定改善 |
| 第五轮 | [完整表示置信度头](docs/experiments/round05/results.md) | 三个头×三个种子未改善 risk@90；已见数据上的后续比较不作为新独立测试 |
| 第六轮 | [ConfidNet 核验与适配](docs/experiments/round06/results.md) | 500 轮头训练＋20 轮编码器微调完成，微调选回 epoch0；部分受扰排序改善，risk@90 未稳定改善 |
| 补充诊断 | [RM 改进空间](docs/experiments/diagnostics/results.md) | 量化排序余量、高置信错误和互补性；逐变换 RM 有开发期小幅收益线索，尚未替换当前方法 |
| 文献依据 | [置信度头文献核查](docs/research/confidence-heads-and-related-work.md) | 区分冻结头适配与完整 ConfidNet／联合训练方法 |

最新B3验证：独立复算686个指标字段与540次计时，显式检查45组bootstrap、重推1,152个成员预测最大logit差0，评估与审计摘要绑定。完整测试和交付检查见[课程入口](docs/course/README.md)。原各轮测试数量按历史阶段解释；第六轮PIL增强和论文risk@90差异继续保留。

安装依赖后，在项目根目录检查测试或回放现有正式结果：

```powershell
conda activate ece4450j
python -m unittest discover -s tests -v
python -m scripts.replay_submission
```

更多命令及设备要求见[运行指南](docs/guides/running.md)。原始范围与协议见 [B3 Project Plan V4.1](docs/experiments/main/plan.md)；最新状态以进度总览为准。

## 课程交付

当前[课程材料](docs/course/README.md)的PDF与课件小型副本位于`docs/course/deliverables/`，图表位于`docs/course/assets/`，适合随代码上传GitHub。本地完整成品、审计和旧ZIP位于`outputs/course-delivery-20261117/`；旧2026-11-15技术快照及ZIP仍在`outputs/course-materials/`。团队成员已经填写，实际贡献、人工核验排练、平台提交和Canvas最新安排待补。后续九轮探索不是本次新增独立确认。[GitHub上传说明](docs/guides/github.md)说明代码仓库与大体积复现产物的范围。

第七轮已完成：见 [SDN 提前退出实验结果](docs/experiments/round07/results.md)。新增确认未通过质量门槛，正式 Demo 保留原方法。
