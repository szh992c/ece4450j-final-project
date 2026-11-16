# ECE4450J Final Project

基于冻结 ResNet-18 的图像分类错误检测与低可靠性拒答项目。

**当前状态：正式主实验及九轮有界实验已完成。** 第九轮提前识错在 Policy 阶段未达到质量门槛；第八轮公平优化后，早退＋原 A-LR 在开发／历史输入平均快17.87%／10.13%，未达到两集都至少快15%的门槛。没有新的独立确认，正式 Demo 使用原 RM-Clean。

第九轮已按“先证明提前识错有效”完成[有界实验](docs/experiments/round9-results.md)：D1 五折 M 改善 0.333333 pp，Policy 提前拒答最多改善 0.148148 pp，未达到 0.20 pp 门槛，按计划停止。没有进入 Check 或性能优化。

## 从这里进入

| 要看什么 | 入口 |
| --- | --- |
| 当前进度、结论、待办与模型别名 | [实验进度总览](docs/project-status.md) |
| 第九轮：提前识别最终错误与拒答剪枝（Policy 未通过） | [结果](docs/experiments/round9-results.md)、[计划](docs/experiments/round9-early-error-plan.md) |
| 完整指标确认、实际接管代价和 early-stop 机制 | [第八轮补充复核](docs/experiments/round8-metric-confirmation.md) |
| 第八轮：公平成本／固定路由／过拟合诊断（完成） | [结果](docs/experiments/round8-results.md)、[执行计划](docs/experiments/round8-cost-first-plan.md) |
| 第七轮 SDN 提前退出（完成，确认未通过） | [结果](docs/experiments/round7-results.md)、[批准计划](docs/experiments/round7-low-cost-plan.md) |
| early-stop 是否可行、与已有方法如何重合 | [提前退出原文核查与方案选择](docs/research/early-exit-and-low-cost-rm.md) |
| RM 的实际收益是否值得推理成本 | [效果与成本分析](docs/experiments/reliability-cost-analysis.md) |
| 早期 RM 成本及与已有工作的重合 | [成本与文献核查](docs/research/rm-cost-and-prior-art.md) |
| 模型、缓存、有效结果在哪里 | [实验与产物索引](docs/experiments/README.md) |
| 全部运行、历史版本及失败归档 | [完整目录清单](docs/experiments/inventory.md)、[机器可读登记表](docs/experiments/runs.json) |
| 安装 Conda／CUDA／依赖 | [环境准备](docs/guides/environment.md) |
| 训练、回放、Demo 和复现命令 | [运行指南](docs/guides/running.md) |
| 课程报告、课件和提交包 | [课程材料](docs/course/README.md) |
| 全部文档与论文 | [文档索引](docs/README.md)、[本地论文](docs/references/README.md) |

## 文件夹分工

```text
.
├── README.md                  # 当前入口
├── docs/
│   ├── project-status.md      # 当前进度与待办
│   ├── guides/                # 环境和运行操作
│   ├── experiments/           # 采用版本、完整清单和运行登记表
│   ├── research/              # 文献核查与未实施建议
│   ├── references/            # 本地论文 PDF
│   ├── course/                # 课程材料来源稿
│   ├── reviews/               # 历史专项评审
│   └── *.md                   # 原方案／报告，保留路径供复现引用
├── src/                       # 模型、特征、指标与正式评估模块
├── scripts/                   # 各轮实验、审计和材料工具
├── tests/                     # 自动测试
├── data/                      # 本地数据及固定划分，不纳入 Git
├── outputs/                   # 本地模型和结果，不纳入 Git
│   └── _archive/              # 被替代版本、试跑、失败轨迹与清理记录
├── requirements.txt           # 固定直接依赖
└── CHANGELOG.md                # 逐次任务变更记录
```

代码导航：[src/README.md](src/README.md)、[scripts/README.md](scripts/README.md)。`.venv/` 是本地课程材料工具环境；实验使用 Conda `ece4450j` 环境。

2026-11-16 已整理本地产物：归档旧版本与试跑，清理已合并下载分片、重复解包副本和 Python 缓存，释放约 1.04 GiB。目录位置、保留原因和恢复方式见[整理记录](docs/experiments/cleanup-20261116.md)。

## 已完成的实验

| 阶段 | 结果入口 | 主要结论 |
| --- | --- | --- |
| 正式主实验 | [最终实验与 Demo](docs/final-experiments.md) | RM-Clean 干净 AUROC 0.924725；原四特征增强未确认主指标增益 |
| 第一轮 | [原型与 kNN](docs/geometry-round1-results.md) | 原型有排序收益，kNN 一致率饱和 |
| 第二轮 | [距离与稳定性](docs/reliability-round2-results.md) | 稳定性 C 在增强 Validation 的 90% 保留率处少接受 33 个错误（相对 A） |
| 第三轮 | [增强训练／阈值／CIFAR-10.1](docs/reliability-round3-results.md) | C 的增强训练没有稳定额外收益，固定阈值存在覆盖率迁移 |
| 第四轮 | [非线性／辅助模型／CIFAR-10.2](docs/reliability-round4-results.md) | Aux-LR 干净排序略增，主要拒答指标未稳定改善 |
| 第五轮 | [完整表示置信度头](docs/experiments/round5-results.md) | 三个头×三个种子未改善 risk@90；已见数据上的后续比较不作为新独立测试 |
| 第六轮 | [ConfidNet 核验与适配](docs/experiments/round6-results.md) | 500 轮头训练＋20 轮编码器微调完成，微调选回 epoch0；部分受扰排序改善，risk@90 未稳定改善 |
| 补充诊断 | [RM 改进空间](docs/experiments/rm-improvement-analysis.md) | 量化排序余量、高置信错误和互补性；逐变换 RM 有开发期小幅收益线索，尚未替换当前方法 |
| 文献依据 | [置信度头文献核查](docs/research/confidence-heads-and-related-work.md) | 区分冻结头适配与完整 ConfidNet／联合训练方法 |

最近代码验证：99项测试与依赖检查通过；第八轮复算208,800次正式计时、两集各10,000次延迟bootstrap及四条件各7组2,000次风险bootstrap，质量／校准与来源核验通过。第六轮PIL增强和原论文risk@90的差异仍按原报告保留。主ResNet-18保持冻结。

安装依赖后，在项目根目录检查测试或回放现有正式结果：

```powershell
conda activate ece4450j
python -m unittest discover -s tests -v
python -m scripts.replay_submission
```

更多命令及设备要求见[运行指南](docs/guides/running.md)。原始范围与协议见 [B3 Project Plan V4.1](docs/project-plan.md)；最新状态以进度总览为准。

## 课程交付

[课程材料包](outputs/course-materials/course-materials.zip)与[完整复现包](outputs/course-materials/reproduction-package.zip)已生成，保留原正式实验快照。后续探索结果尚未整合进课程报告／课件，也没有自动重打包。团队信息、课程格式／展示时长和 AI 使用要求待补；尚无平台提交记录。

第七轮已完成：见 [SDN 提前退出实验结果](docs/experiments/round7-results.md)。新增确认未通过质量门槛，正式 Demo 保留原方法。
