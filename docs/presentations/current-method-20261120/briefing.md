# 本次演示的来源与听众

2026-11-24 完成同步。正式名称为“风险引导的按需辅助错误检测 / Risk-Guided Conditional Auxiliary Error Detection”。用户要求用 Motivation、Method、Result / comparison、Analysis、Limitation、Conclusion 组织，面向只具备 ML／DL 基础的听众；图表和真实病例都使用第十四轮证据。

主张是：保留主分类答案，通过独立辅助模型的信息改善错误接受排序，并按风险选择部分输入调用辅助。证据支持相对 MSP 的五组平均收益；相对完整辅助的质量保持目标未通过，成本存在原始异常。三成员集成会改变分类答案，在比较时明确其不同错误标签。

| 内容 | 核验来源 | 汇报用途 |
| --- | --- | --- |
| 五组主比较和质量保持 | [analysis-summary.json](../../experiments/round14/evidence/analysis-summary.json)、[seed-differences.csv](../../experiments/round14/evidence/seed-differences.csv) | 主讲均值、逐组差、seed t95 与层次区间 |
| 全部对照与诊断指标 | [all-quality.csv](../../experiments/round14/evidence/all-quality.csv)、[classification-calibration.csv](../../experiments/round14/evidence/classification-calibration.csv) | 主结果、隐藏表格与两种概率的校准 |
| 本轮接受变化与病例 | [error-analysis.json](deliverables/error-analysis.json)、[error-accounting.csv](deliverables/error-accounting.csv) | 新拦下、新放回、仍漏掉的错误与真实调用 |
| 原始成本与异常 | [benchmark-summary.json](../../experiments/round14/evidence/benchmark-summary.json)、[events.json](../../experiments/round14/cost-events/events.json) | 原值、区间、事后点数及测量边界 |
| early-exit 历史 | [研究评估](../../research/early-exit-round14-assessment.md) | 只在问答说明实测历史与尚未执行的建议 |
| 制作与数据映射 | [narrative-data.json](deliverables/narrative-data.json)、[manifest.json](deliverables/manifest.json) | 正式名称与实验来源绑定、成品摘要 |

所有照片保持正式实验的 32×32 RGB 输入，记录原图 ID，不生成、裁切或修饰研究图片。病例用固定组／视图和 ID 哈希规则选取，不代替完整统计。旧公开版和制作中被替代版本的恢复依据为[归档清单](deliverables/prior-version-archive.json)。

本次是演示材料重构与保存预测的独立复算，没有重训、模型推理、计时或新 bootstrap。完整实验协议与科学解释见[第十四轮入口](../../experiments/round14/README.md)。
