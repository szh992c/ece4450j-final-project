# 项目状态

更新于 2026-12-06。

## 方法定位

| 实验线 | 已核验结果 | 证据 |
| --- | --- | --- |
| Round 27 主改进（`sure_apr + SIRC-Norm`，5 种子） | 在 100% 干净训练与 1× 推理前向约束下，五种子 12 条件受扰宏平均 accuracy 达 **79.344%**（原 SURE `75.813%`、3 成员集成 `74.165%`），`risk@90` 降至 **16.460%**（相对原 SURE **−3.709 pp** `[−3.838, −3.592]`、相对 3 成员集成 **−5.563 pp** `[−5.734, −5.393]`），Error AUROC **0.87881**；GPU `batch 1` **`2.912 ms`** vs 集成 `7.058 ms`，`batch 128` 吞吐达集成 `3.14×`，独立全量复算审计（`195` 行指标与 `196,575` 条计时）最大差 **`0.0`**。另附 2 种子 `sure_apr_fast` 训练提速 `37.80%` 效率消融。 | [Phase 2](experiments/round27/phase2-results.md) · [Phase 1](experiments/round27/phase1-results.md) · [Phase 0](experiments/round27/phase0-sirc-results.md) · [协议](experiments/round27/plan.md) |
| B3 课程基线（3 成员集成） | 三成员集成在 12 个历史 CIFAR-10-C 条件上的平均准确率由 72.38% 升到 73.45%，risk@90 由 23.86% 降到 22.82%。 | [主实验与复核](experiments/b3-ensemble/README.md) |
| Looped CNN 探索 | Round 25 中同一模块循环两次的独立头受扰 accuracy 只比 A 高 0.0396 pp，区间跨零；干净 accuracy 和真实时延劣化，扩大训练门槛未通过。 | [Round 25](experiments/round25/results.md) |
| B3 固定答案 | 轮流固定三个主模型的答案后，加入第二成员评分使宏平均 risk@90 降低 0.6605 pp，第三成员再降低 0.2001 pp。 | [成员数扩展](experiments/b3-ensemble/member-scaling.md) |
| SURE 文献基线 | 已完成五种子历史比较，训练配方与作者贡献见实验说明。 | [第十六轮](experiments/round16/README.md) · [来源与先例](research/sure-extensions-and-prior-art.md) |
| SURE 训练改法 | Round 23 补充扰动上，受扰 CE 和双向排序分别降低 risk@90 7.118 和 1.023 pp，但干净准确率下降超过保留门槛。单向排序的风险差区间跨零。 | [Round 23](experiments/round23/results.md) |
| SURE α 排序 | Round 26 中 α=0.25 同图路线相对匹配梯度强度对照的受扰开发 risk@90 升高 0.292 pp；原始 CRL 路线降 0.050 pp，区间跨零。两条路线均未通过继续门槛。 | [Round 26](experiments/round26/results.md) |
| SURE 固定答案 | Round 24 用受扰 CE 给 SURE 所选类评分，受扰 risk@90 从 29.5463% 降至 27.9630%。分类答案未改；GPU batch 1 实测增加 2.664 ms，约 1.837×。 | [Round 24](experiments/round24/README.md) |
| Early-exit | Round 21 提高蒸馏出口的目标早退率后，两个 seed 的实际单图平均延迟仍分别增加 9.53% 和 13.48%。 | [Round 21](experiments/round21/README.md) |
| 按需辅助评分 | C25-A 在 CINIC 和 STL 九类上相对 MSP 的平均风险指标分别降低 0.6689 和 0.6305 pp，未过相对全量辅助的质量保持门槛。 | [第十四轮](experiments/round14/README.md) |

## 收尾评估

课程最终报告以 B3 三成员集成和固定答案对照为起点，汇报 Round 27 的五种子结果，并说明历史受扰结果如何影响扩训决策。最终报告、AI 使用声明、成员贡献表、课堂演示和复现说明均采用英文。成员需确认实际贡献、AI 工具清单和排练记录，Canvas 的提交状态与最新安排待核验。 [英文课程交付入口](course/README.md)

14 至 25 轮的诊断采用不同的数据范围和模型预算。既有 CIFAR-10-C、CINIC、STL 等结果按各轮协议解释。数据用途、近重复审计和早期开发状态可以追溯到原记录。 [数据泄露审计](experiments/shared/data-leakage-audit-20261121.md) · [整理前状态全文](https://github.com/szh992c/ece4450j-final-project/blob/49fe5d37109c0d2d836fa20147aa5cd54e9eb7ee/docs/project-status.md)
