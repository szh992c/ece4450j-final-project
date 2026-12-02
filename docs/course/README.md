# 课程材料与提交说明

更新日期：2026-12-02。团队：Duo Lin（524370910195）、Ziheng Shao（524370910255）。课程主实验是 B3 三成员 Deep Ensemble；机制分析用固定分类答案后的集成评分和成员数扩展。SURE、early-exit、looped CNN 等是诊断线或负结果，不作为课程主结果。CIFAR-10-C 相关结论都限定为历史固定条件上的配对诊断。

## 当前方法定位

| 层级 | 结果 | 证据 |
| --- | --- | --- |
| B3 主实验 | 12 个受扰条件宏平均 accuracy 从 72.3792% 到 73.4475%，risk@90 从 23.8611% 到 22.8222%；单图平均延迟约 2.751 ms 到 7.958 ms。 | [B3 results](../experiments/b3-ensemble/results.md) |
| 固定答案对照 | 保持 seed 42 答案，用三成员评分把 risk@90 降到 23.1435%，AUROC 升到 0.847739；seed 42 高置信错误新拦 583、新放 7。 | [fixed-answer](../experiments/b3-ensemble/fixed-answer.md) |
| 成员数扩展 | 第二成员平均降低 risk@90 0.6605 pp，第三成员再降 0.2001 pp；收益集中在成员分歧样本。 | [member-scaling](../experiments/b3-ensemble/member-scaling.md) |
| 诊断与负结果 | SURE 固定评分器有识错收益但 GPU 延迟约 1.837×；当前 early-exit 和 looped CNN 的预设门槛未通过。 | [project status](../project-status.md) |

## 当前成品

| 材料 | 可编辑来源 | 当前成品 |
| --- | --- | --- |
| Proposal | [proposal.md](proposal.md) | [一页 PDF](deliverables/proposal.pdf) |
| Baseline Checkpoint | [baseline-checkpoint.md](baseline-checkpoint.md) | [PDF](deliverables/baseline-checkpoint.pdf) |
| Final Report | [final-report.md](final-report.md) | [5 页 PDF](deliverables/final-report.pdf)，B3 主线 |
| AI-use Statement | [ai-use-statement.md](ai-use-statement.md) | [2 页 PDF](deliverables/ai-use-statement.pdf) |
| 个人贡献记录 | [individual-contributions.md](individual-contributions.md) | [2 页 PDF](deliverables/individual-contributions.pdf)，实际分工待填 |
| EDA 与受扰案例 | [eda-and-corruption-cases.md](eda-and-corruption-cases.md) | [4 页 PDF](deliverables/eda-and-corruption-cases.pdf) |
| 课件 | [presentation.md](presentation.md) | [16 页 PDF](deliverables/presentation.pdf)、[PPTX](deliverables/presentation-final.pptx) |
| 复现清单 | [reproduction-checklist.md](reproduction-checklist.md) | 当前 Git／本地边界与命令 |
| 排练日志 | [rehearsal-log.md](rehearsal-log.md) | 当前为空，只记录真实排练 |

当前 Final Report、AI-use Statement 和个人贡献表已重建并用 Poppler 页数检查、逐页渲染审阅；PPT 未在本轮修改，保留前次 PowerPoint 原生渲染和 16 页 Poppler 检查结果。[成品来源与摘要](deliverables/manifest.json)随修改更新。

## 数据、代码与提交边界

Git 公开代码、测试、协议、报告、课程材料和少量图表；完整权重、逐图预测、bootstrap、原始计时和复现 ZIP 保留本地。旧复现包只代表 2026-11-18 版本，不包含固定答案、成员扩展或 Round 24 成本。当前命令和边界见 [reproduction-checklist.md](reproduction-checklist.md)。B3 成员扩展可从保存概率复现；完整 B3 图片评估仍依赖原工作区权重协议。

## 尚需团队确认

个人贡献表保留证据菜单，实际独立产物、人工核验和可解释内容必须由成员填写。当前没有真实排练记录，排练日志不得预填。课程平台提交和 Canvas 最新要求本轮按用户要求不核验；实际提交后应另行保存凭证。
