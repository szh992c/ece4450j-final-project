# 课程材料与提交说明

更新日期：2026-11-24。团队共两人：Duo Lin（524370910195）、Ziheng Shao（524370910255）。presentation 使用正式名称“风险引导的按需辅助错误检测”，按六部分解释概念、第十四轮五组比较及真实错误案例，**11 页主讲＋5 页隐藏问答、16 页 PDF**，讲稿预算 420 秒。其他 6 份课程 PDF 保留 2026-11-18 B3 版本，Proposal 为通俗英文 A4 一页。实质贡献、人工排练和平台提交仍待团队记录，最新 Canvas 安排未核验。课程规定 7 分钟展示＋3 分钟问答，允许 AI 辅助并要求披露与团队核验，没有报告页数／幻灯片数量上限。

## 当前材料

2026-11-24 已同步[当前方法中英文演示](../presentations/current-method-20261120/README.md)：Motivation、Method、Result / comparison、Analysis、Limitation、Conclusion，从同预算风险讲到五组收益、本轮新拦下／新放回／仍漏掉的错误和边界。下表 presentation 的两份文件是新版中文 PPTX／PDF 的精确副本；英文版从双语入口下载。旧课件、讲稿及入口已归档并核对摘要，历史 ZIP 按打包当时版本保留。

| 材料 | 可编辑来源 | 当前成品及版本 |
| --- | --- | --- |
| Proposal | [英文来源稿](proposal.md) | [一页PDF](deliverables/proposal.pdf) |
| Baseline Checkpoint | [来源稿](baseline-checkpoint.md) | [PDF](deliverables/baseline-checkpoint.pdf) |
| Final Report | [来源稿](final-report.md) | [PDF](deliverables/final-report.pdf) |
| AI-use Statement | [来源稿](ai-use-statement.md) | [PDF](deliverables/ai-use-statement.pdf) |
| 个人贡献记录 | [待填模板](individual-contributions.md) | [PDF](deliverables/individual-contributions.pdf) |
| EDA与受扰案例 | [来源稿](eda-and-corruption-cases.md) | [PDF](deliverables/eda-and-corruption-cases.pdf) |
| 七分钟课件：第十四轮教学重构，2026-11-24 | [中文逐页讲稿](presentation.md) | [可编辑 PPTX](deliverables/presentation-final.pptx)、[16 页 PDF](deliverables/presentation.pdf) |

演讲用时是计划，尚无真实排练记录。新版每版有 6 个原生表格、3 个原生图表及 3 份嵌入工作簿，12–16 页隐藏供问答。两份 PPTX 已通过 Microsoft PowerPoint 后台原生渲染，PDF 包含全部 16 页并经 Poppler 全页检查；讲者备注、数据和来源核验见[课件验证](../presentations/current-method-20261120/verification.md)。

上述少量成品、[图表](assets/README.md)和[结果表](data/README.md)随代码收录GitHub。完整模型、预测、审计和ZIP保留本地`outputs/`；仓库内的图表与数据副本逐字节核对来源，见[资产清单](data/asset-manifest.json)与[GitHub说明](../guides/github.md)。Git克隆后可阅读当前材料，回放已保存结果还需取得复现包。

先看[当前结果的通俗解释](results-explained.md)：用保留9,000张时的错误数解释方法差异，配有[结果总览](assets/results-overview.png)和[干扰强度图](assets/results-severity.png)。本次从65组保存预测独立复算585个字段及540条计时，展示数据见[results-explained.json](data/results-explained.json)。

## 其他材料的 B3 历史结论与验证范围

以下 B3 数据对应其他课程报告／PDF 和旧 ZIP。当前 presentation 的五组按需辅助／STL 数值与判据见[第十四轮正式结果](../experiments/round14/results.md)，不合并不同版本的风险或成本。

三成员seed42／43／44，固定原seed42数据划分，各200轮；新增两成员按Validation选到179／182轮。先平均softmax概率，再重算类别和错误标签。干净Accuracy由94.97%提高到95.67%；12受扰条件准确率宏平均由72.3792%提高到73.4475%，risk@90由MSP的23.8611%降至22.8222%。受扰ECE13.0374%仍高于两个监督RM；单图平均延迟约7.96 ms，原MSP约2.75 ms。成本来自同轮540次同步调用，没有时延置信区间。

原RM对MSP有有限排序收益，相对Margin未确认干净AUROC差异；四特征增强的主指标宏平均差值−0.000361，95%区间跨0，保留负结果。Ensemble可改变分类，不能把收益全归于固定类别的评分器。原图只有10,000张，13条件记录共130,000条；历史测试此前已用，此次扩展不构成新的独立确认。[完整结果与区间](../experiments/b3-ensemble/results.md)

最终B3独立审计复算686个字段、全部保存比较区间与540行计时；显式复算45组bootstrap，重推1,152个成员预测，最大logit差0。审计绑定评估manifest和summary摘要，报告／课件入口拒绝混用其他版本。全部bootstrap保存，审计只显式重算部分抽样而非全2,000次独立重抽。两版预处理失败轨迹保留。[模型审计副本](data/ensemble-audit.json)

历史 B3 PDF／PPTX、来源和视觉检查见[交付检查副本](data/delivery-audit.json)，其中 162 项测试与依赖、25 页 PDF 和 10 页旧课件验证只代表当时版本。最新 presentation 验证单列于[本次课件证据](../presentations/current-method-20261120/deliverables/verification-narrative.json)。当前各文件的来源、大小和 SHA-256 见[成品清单](deliverables/manifest.json)；其他 PDF 的原字节保留。

此前中文／未署名快照的ZIP保留于本地`outputs/_archive/course-packages/20261118-1632/`，独立解包记录保留于`outputs/_archive/course-builds/20261118-evening/review/`，各回放13条件、130,000条记录、CSV逐字节一致。它们不包含本次英文改写。当前英文材料使用上方固定成品目录，尚未重新打包ZIP；旧审计和被替代成品归档于`outputs/_archive/course-builds/20261118-evening/build/retained-before-english-team-20261118/`，恢复映射见[文件夹说明](../guides/folders.md)。本次没有重训模型、新增图片推理或bootstrap抽样；自动核验不代替团队实质贡献、理解或平台提交。

## 本地提交包与复现

课程成品使用 `docs/course/deliverables/`：6 份历史 PDF、最新中文 presentation 的 16 页 PDF 与 PPTX。最新 presentation 尚未重打 ZIP，历史包不会自动包含这次修改。完整实验缓存的旧复现包保留，科学模型与结果没有因课件改写而变化。

旧包位于`outputs/_archive/course-packages/20261118-1632/`，其中`reproduction-package.zip`含打包时的代码、固定依赖、三个模型的权重与训练历史／恢复状态、原RM／scaler／阈值、两套13条件预测和保存bootstrap。原始CIFAR数据和虚拟环境不打包；课程要求PDF随包供来源核对。每包内`package-manifest.json`记录大小和SHA-256，包外`package-summary.json`记录ZIP摘要。ZIP仅保留本地，不上传代码仓库；历史包中的文档和署名按打包当时状态解释。

从**完整复现包解压根目录**安装`requirements.txt`（Python3.11，按项目README安装对应PyTorch），然后运行：

```powershell
python -m scripts.replay_submission --output-dir outputs/original-cache-replay
python -m scripts.replay_b3_ensemble --output outputs/ensemble-cache-replay
```

两项缓存回放不需要图片数据或GPU，不训练、不重选阈值，要求重算CSV逐字节一致。B3回放使用每方法自己的分类及错误标签，校验审计与评估来源；不重跑bootstrap。现有输出目录拒绝覆盖，重跑使用新名称。完整B3图片评估／重推审计命令绑定原工作区协议与checkpoint路径，尚无B3路径迁移入口；解压到新目录后不能直接运行这组命令。新成员训练可另下载数据后独立执行。当前缓存回放验证针对Windows，跨操作系统路径未完整测试。

原Demo保持RM-Clean。解压后运行路径迁移入口再加载图片；原课程包18例CPU类别／接受决定一致，但概率最大差0.000442、严格1e-5检查未通过，该边界仍有效。Ensemble不是已升级的默认Demo。

## 材料工具与历史归档

实验用 Conda `ece4450j`；B3 PDF 工具用本地 `.venv/` 和 ReportLab／pypdf，历史 B3 课件用 Presentations／Artifact Tool。B3 入口：[报告与图](../../scripts/report_b3_ensemble.py)、[PDF](../../scripts/build_course_pdfs.py)、[旧课件](../../scripts/build_b3_presentation.mjs)、[打包](../../scripts/build_b3_submission.py)。最新 presentation 使用手工 SVG 构图、可编辑原生图表与 PowerPoint 导出，复核入口是 [verify_presentation_narrative.py](../../scripts/verify_presentation_narrative.py)，具体环境见[课件验证](../presentations/current-method-20261120/verification.md)。B3 生成器不代表当前第十四轮课件。

旧2026-11-15成品与两个ZIP保留于本地`outputs/course-materials/`，旧来源稿保留于`docs/course/_archive/20261117-before-delivery/`。它们与当前来源不同步，不作为新版本交付。旧来源摘要失配不通过改写历史manifest处理。[此前归档与恢复](../experiments/shared/history/cleanup-20261117.md)

两位成员的[姓名与学号](course-metadata.json)已填写。提交前补齐[实质贡献记录](individual-contributions.md)、人工核验、计时排练、Canvas最新要求和实际提交证据，并重生成被修改的材料。Proposal列的是建议分工，实际工作须依据产物和核验记录填写。当前技术文件和ZIP存在不表示课程平台上传完成。
