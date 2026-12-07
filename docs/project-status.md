# 项目状态

更新于 2026-12-07。

## 方法定位

| 实验线 | 已核验结果 | 证据 |
| --- | --- | --- |
| Round 27 主改进（`sure_apr + SIRC-Norm`，5 种子） | 在 100% 干净训练与 1× 推理前向约束下，**历史开发与诊断基准（12 条件）**宏平均 accuracy **79.344%**（原 SURE `75.813%`、3 成员集成 `74.165%`），`risk@90` **16.460%**（相对原 SURE **−3.709 pp**、相对 3 成员集成 **−5.563 pp**），AUROC **0.87881**；**严格一次性未曝光盲测（`shot_noise` / `defocus_blur` / `frost` / `elastic_transform`，12 条件，零重训零调参）**宏平均 accuracy **80.511%**（原 SURE `78.388%`、3 成员集成 `76.275%`），`risk@90` **15.097%**（相对原 SURE **−2.231 pp** `[−2.345, −2.108]`、相对 3 成员集成 **−4.723 pp** `[−4.876, −4.565]`），AUROC **0.88937**；GPU `batch 1` **`2.912 ms`** vs 集成 `7.058 ms`，`batch 128` 吞吐达集成 `3.14×`，两次独立全量复算审计（历史 195 行 + 盲测 360 行 + 196,575 条计时）最大差均为 **`0.0`**。 | [盲测验证](experiments/round27/blind-evaluation-results.md) · [Phase 2](experiments/round27/phase2-results.md) · [Phase 1](experiments/round27/phase1-results.md) · [Phase 0](experiments/round27/phase0-sirc-results.md) · [协议](experiments/round27/plan.md) |
| Round 28 扩展消融（`TempScale + PCA 正交残差` & `SURE+` 对标，5 种子零重训） | 在冻结 `sure_apr` 上完成 Clean-Val $T^* \approx 0.89$、归一化 PCA 残差（$k=22\text{–}24$）与 `SIRC(-H)` 对标：`AURC` 进一步降至 `0.08047`（历史）/ `0.06807`（盲测诊断），`gaussian_noise-3` AUROC 升至 `0.801`；但 $T^*<1$ 推高受扰 `ECE15`，`risk@90` 仍由 `SIRC-Norm` 保持最优（`16.460% / 15.097%`），750 行独立审计 `max_diff = 0.0`。 | [Round 28 结果](experiments/round28/results.md) · [索引](experiments/round28/README.md) |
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

2026-12-07 收尾复核已确认当前成品摘要、五种子指标汇总和原始计时记录一致，课程技术材料可以进入收尾。贡献记录现提供每人一页的实际工作、个人证据、人工核验与 AI 协助填写项，AI 声明增加工具确认表和成员核验记录，排练模板同步为英文。原 `outputs/course-materials` 两个 ZIP 未包含 Round 27，需要在最终打包时使用当前材料与对应运行依赖。独立目录全模型复现尚待验证，现增加标准库轻量核验入口 `python -B -m scripts.verify_course_submission`。

2026-12-07 盲测合规闭环已完成：在不重训任何模型、不调整 Clean Val 门控的前提下，使用全部 25 份冻结 5 种子权重对 4 类全新未曝光 CIFAR-10-C 腐败（12 条件）完成单次盲测评估与零信任独立复算审计（360 行指标最大差 `0.0`），原有 12 条件明确重定位为历史开发与诊断基准（Historical Diagnostic Benchmark），全新 12 条件作为严格一次性独立验证（Confirmatory Single-Shot Evaluation）。提交前仍需成员填写贡献与 AI 清单、实际排练及核对 Canvas。

14 至 25 轮的诊断采用不同的数据范围和模型预算。既有 CIFAR-10-C、CINIC、STL 等结果按各轮协议解释。数据用途、近重复审计和早期开发状态可以追溯到原记录。 [数据泄露审计](experiments/shared/data-leakage-audit-20261121.md) · [整理前状态全文](https://github.com/szh992c/ece4450j-final-project/blob/49fe5d37109c0d2d836fa20147aa5cd54e9eb7ee/docs/project-status.md)
