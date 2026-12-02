# B3 集成识错与 SURE 诊断：课程演示

2026-12-02 更新。当前中文课件为 [current-method-zh-20261202.pptx](deliverables/current-method-zh-20261202.pptx)，同名 [PDF](deliverables/current-method-zh-20261202.pdf) 已精确同步到 [课程成品](../../course/deliverables/presentation-final.pptx) 和 [16 页课程 PDF](../../course/deliverables/presentation.pdf)。当前版把 B3 三成员集成为课程主实验，把固定答案、成员数扩展和 Round 21–24 作为机制诊断与负结果边界；第 9／16 页包含 Round 24 GPU batch 1 成本区间。

历史名称 **风险引导的按需辅助错误检测 / Risk-Guided Conditional Auxiliary Error Detection** 只属于 2026-11-23 上一版，已不再代表当前方法定位。上一版中英文文件保留在 deliverables 目录中供历史复核。

| 材料 | 文件 | 说明 |
| --- | --- | --- |
| 当前可编辑课件 | [current-method-zh-20261202.pptx](deliverables/current-method-zh-20261202.pptx) | 11 页主讲＋5 页隐藏问答 |
| 当前 PDF | [current-method-zh-20261202.pdf](deliverables/current-method-zh-20261202.pdf) | 16 页，隐藏页保留 |
| 课程逐页讲稿 | [presentation.md](../../course/presentation.md) | 当前 B3／SURE 主线 |
| 上一版中文 | [current-method-zh.pptx](deliverables/current-method-zh.pptx) / [PDF](deliverables/current-method-zh.pdf) | 2026-11-23 round14 方法，仅历史 |
| 上一版英文 | [current-method-en.pptx](deliverables/current-method-en.pptx) / [PDF](deliverables/current-method-en.pdf) | 2026-11-23 round14 方法，仅历史 |

当前版内容按 11 页主讲组织：题目与评价框架、三成员协议、B3 主结果、固定答案对照、成员数扩展、分歧机制、Round 23 训练改法、Round 24 固定评分与 GPU 成本、Round 21／22 early-exit 边界和结论。第 12–16 页隐藏，覆盖实验设置、完整指标、成本区间和失败诊断。

| 页码范围 | 听众应理解 |
| --- | --- |
| 1–3 | 高置信错误和 90% 接受预算下的风险比较 |
| 4–6 | B3 协议、accuracy／AUROC／ECE／risk@90 与历史条件边界 |
| 7–9 | 固定答案评分、成员边际贡献和成员分歧机制 |
| 10–11 | SURE、early-exit 与 looped CNN 的成本／质量代价和结论 |
| 12–16 | 隐藏问答：协议细节、Round 21–24 数据、统计区间和成本来源 |

当前中文 PDF 由 PowerPoint 只读导出，包含全部 16 页；课程副本逐字节同步，Poppler 页数检查和第 9／16 页渲染复核在前次课件更新中完成。当前版没有 timed team rehearsal；计划 7 分钟主讲＋3 分钟问答仍不是已发生排练。历史上一版的原生渲染证据、图表坐标和 round14 数值保留在 `deliverables/manifest.json`、[verification narrative](deliverables/verification-narrative.json) 和 [verification](verification.md)，只解释 2026-11-23 成件。

当前科学报告以 [B3 主实验](../../experiments/b3-ensemble/results.md)、[固定答案](../../experiments/b3-ensemble/fixed-answer.md)、[成员数扩展](../../experiments/b3-ensemble/member-scaling.md)、[Round 24 成本](../../experiments/round24/cost-results.md) 和 [项目状态](../../project-status.md) 为准。旧 round14 辅助方法不是当前课程主方法，不要把其五组收益表套用到当前课件。
