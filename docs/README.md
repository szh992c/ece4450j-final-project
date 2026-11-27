# 文档索引

[项目首页](../README.md)概述风险引导的按需辅助错误检测；[第十四轮入口](experiments/round14/README.md)保存五组训练与两域确认的正式数值。按需辅助A相对MSP的平均M差为CINIC −0.6689 pp、STL −0.6305 pp，训练重复与层次抽样均支持改善；相对完整辅助的质量保持目标未通过。原始成本异常与事后点估计在[成本说明](experiments/round14/cost-events/README.md)中分别解释。

| 内容 | 入口 |
| --- | --- |
| 第十五轮完成：分类纠错及单图成本通过，质量未通过，保留现行方案 | [前后指标](experiments/round15/comparison.md)、[完整结果](experiments/round15/results.md)、[审计](experiments/round15/review.md)、[执行与恢复](experiments/round15/execution.md) |
| 当前结论、证据范围与待办 | [进度总览](project-status.md) |
| 全部历史实验、运行来源与恢复 | [实验索引](experiments/README.md)、[登记表](experiments/runs.json)、[产物清单](experiments/inventory.md) |
| 当前五组方法／baseline／风险曲线 | [第十四轮](experiments/round14/README.md)、[曲线](experiments/round14/curves/README.md) |
| 简历效果与效果优先的下一步 | [效果评估与实验建议](research/resume-effectiveness-and-next-methods.md)、[研究索引](research/README.md) |
| 第十至十三轮公开展示及小型证据 | [历史公开报告](experiments/publication/README.md) |
| Early-exit尝试、结果与后续取舍 | [第十四轮后的评估](research/early-exit-round14-assessment.md)、[原文与作者代码核查](research/early-exit-and-low-cost-rm.md) |
| 置信度头、剪枝与选择性风险 | [置信度头研究](research/confidence-heads-and-related-work.md)、[剪枝研究](research/pruning-and-selective-quality.md)、[成本与先例](research/rm-cost-and-prior-art.md) |
| 历史数据泄露与方法盘点 | [2026-11-21审计](experiments/shared/data-leakage-audit-20261121.md) |
| Conda、CUDA、运行与复现 | [环境准备](guides/environment.md)、[运行指南](guides/running.md) |
| 长期维护、路径用途与发布 | [维护规则](guides/maintenance.md)、[文件夹说明](guides/folders.md)、[GitHub范围](guides/github.md) |
| 目录整理及历史缓存清理 | [2026-11-25导航整理](experiments/shared/history/maintenance-20261125-navigation.md)、[2026-11-22整理](experiments/shared/history/maintenance-20261122-followup/README.md) |
| 当前课程成品、EDA与案例 | [课程交付](course/README.md)、[EDA与受扰案例](course/eda-and-corruption-cases.md) |
| 第十四轮中英文 PPT／PDF 与课程 presentation | [演示下载与验证](presentations/current-method-20261120/README.md)、[课程入口](course/presentation.md) |
| 论文原文与专项历史评审 | [本地论文](references/README.md)、[第八轮评审](reviews/early-exit-round8-review.md)、[第九轮评审](reviews/early-error-round9-review.md)、[第十轮评审](reviews/cross-layer-round10-review.md) |

双语演示和课程 presentation 采用六部分教学结构，均为 11 主讲＋5 隐藏问答；两版 PPTX 已由 PowerPoint 原生渲染，16 页 PDF 由同一最终 PPTX 导出并经 Poppler 全页核对。[错误分析](presentations/current-method-20261120/error-analysis.md)使用第十四轮完整预测及真实案例。其他课程 PDF 与历史 ZIP 仍按 B3 版本解释。实际贡献、人工排练与平台提交待办见课程入口。

各轮`plan.md／results.md／review.md`保留当时协议和结论。第七、八轮是真实主干提前分类，第九轮是提前拒答，第十轮是完整前向跨层评分；已经完成或按质量门槛停止的历史实验不标作当前“最新完成”。新研究建议与已执行实验分别记录，改变方法或再次使用已评分确认集须另立协议并说明数据使用范围。
