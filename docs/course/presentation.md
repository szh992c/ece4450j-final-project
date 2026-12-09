# IntroML Final Project Presentation (English)

Updated: 2026-12-09 | 11 main slides + 7 hidden Q&A slides | Team: Lin Duo (`524370910195`), Shao Ziheng (`524370910255`)

[PowerPoint](deliverables/presentation-final.pptx) · [Slide PDF](deliverables/presentation.pdf)

## 口播与排练安排

英文引用段落为最终口播正文，也是 PowerPoint 主讲备注的唯一正文来源。中文提示、来源和问答不计入口播字数。已按 humanizer 流程删去夸张评价、重复报数和模板化过渡，保留已核验结论及必要边界。

正文按空白分词为 718 词（Part I 330，Part II 388），按 130 词/分钟估算纯口播约 5 分 31 秒。数字、缩写的实际读法会影响用时，估算不是实测。课程要求 7 分钟展示、3 分钟问答；下表包含停顿、指图和交接，计划在 6:40 收束，留 20 秒余量。完整排练后请在 [rehearsal log](rehearsal-log.md) 记录真实用时。

| Slide | 主题 | 主讲人 | 目标时段 | 秒数 |
| --- | --- | --- | --- | ---: |
| 1 | Research question | Lin Duo | 0:00–0:25 | 25 |
| 2 | Task, metrics and protocol | Lin Duo | 0:25–1:10 | 45 |
| 3 | Baselines and SURE architecture | Lin Duo | 1:10–1:45 | 35 |
| 4 | Bottleneck and hypothesis | Lin Duo | 1:45–2:25 | 40 |
| 5 | Method visualization and handoff | Lin Duo | 2:25–3:10 | 45 |
| 6 | Main results | Shao Ziheng | 3:10–3:55 | 45 |
| 7 | Component ablation | Shao Ziheng | 3:55–4:40 | 45 |
| 8 | Image cases | Shao Ziheng | 4:40–5:15 | 35 |
| 9 | Efficiency | Shao Ziheng | 5:15–5:45 | 30 |
| 10 | Limitations | Shao Ziheng | 5:45–6:15 | 30 |
| 11 | Conclusion | Shao Ziheng | 6:15–6:40 | 25 |

## Final spoken script

### Slide 1 | Research question

提示：先说清研究问题，不读封面的所有数字。

> Hello everyone. Our project asks whether a classifier can recognize unreliable predictions when images are corrupted, using just one forward pass. We compare a ResNet-18 with a three-member ensemble, then improve a single-model SURE baseline. Our method combines Clean-APR during training with SIRC-Norm at inference.

### Slide 2 | Task, metrics and protocol

提示：解释 risk@90；明确历史条件参与开发，未曝光条件用于确认验证。

> Accuracy alone misses confident mistakes. Under Gaussian Noise 3, almost half of the plain model's predictions above 95 percent confidence are wrong. We evaluate risk at 90 percent coverage: the error rate among the 90 percent lowest-risk predictions. Error AUROC measures ranking, and ECE measures calibration. Models train on clean CIFAR-10; checkpoints and scoring parameters use clean validation. Historical corruptions guided development. We then froze the models and tested 12 previously unseen conditions without further tuning.

### Slide 3 | Baselines and SURE architecture

提示：读 risk@90 一列，再指 SURE 架构图的红、绿框；固定答案分解留到 A3。

> All three baselines use ResNet-18 and the same evaluation conditions. On the historical benchmark, selective risk falls from 23.59 percent for the plain model to 22.02 for the ensemble and 20.17 for SURE. In the architecture diagram, the red box marks the auxiliary training images we modify. The green box shows where we recover the feature magnitude discarded by the cosine classifier, using the same backbone pass.

### Slide 4 | Bottleneck and hypothesis

提示：先讲观测差异，再明确区分设计假设与已测结果。

> SURE performs well on motion blur, but struggles with Gaussian noise. At severity three, its accuracy is 36.63 percent, below both simpler baselines. We hypothesize that changing the augmentation can improve noise robustness: RegMixup blends pixels and labels, while our alternative changes Fourier amplitudes and retains the source label. Separately, the cosine head normalizes feature magnitude away. We test whether that unused magnitude can help rank unreliable predictions.

### Slide 5 | Method visualization and handoff

提示：先指真实 RegMixup / Clean-APR 对比，再沿改进流程图的训练、推理两路讲；不声称最终裁剪图片严格保持相位。

> Clean-APR replaces half of SURE's auxiliary RegMixup batch. It mixes Fourier amplitudes from two clean images, uses the source image's phase for reconstruction, and keeps its hard label. The batch size and forward-pass count stay unchanged. At inference, SIRC-Norm combines softmax confidence with the pre-head feature norm from the same pass. Its parameters come from clean validation, and it leaves class predictions unchanged. Shao Ziheng will explain the results and what each component contributes.

### Slide 6 | Main results

提示：历史集与未曝光条件各读一组结果；区间细节留在 A6。

> Thank you. These results average five matched seeds and weight each corruption condition equally. On the historical benchmark, our method reaches 79.34 percent accuracy and 16.46 percent selective risk, 5.56 percentage points below the ensemble. On the 12 unseen conditions, accuracy is 80.51 percent and risk is 15.10 percent, 4.72 points below the ensemble. Paired bootstrap intervals support both risk reductions. The unseen-condition result provides evidence that the improvement extends beyond the corruptions used during development.

### Slide 7 | Component ablation

提示：M1 提供主要收益，M2 的可靠增量证据是 AUROC；risk@90 区间跨零。

> The four-row ablation separates the contributions. Clean-APR drives most of the gain: Gaussian Noise 3 accuracy rises from 36.63 to 50.13 percent, and historical selective risk falls to 16.48 percent before adding SIRC-Norm. SIRC-Norm then improves error AUROC by 0.00210 on historical conditions and 0.00170 on unseen conditions, with intervals above zero. Its incremental risk-at-90 intervals cross zero. We therefore describe its contribution as a modest improvement in error ranking. It also lowers mean AURC in all 24 evaluated corruption conditions.

### Slide 8 | Image cases

提示：只指两张 Gaussian Noise 图片；组合方法的拒答不能单独归因为 M2。

> These are real test images from seed 142. For the first truck, the plain model confidently predicts frog, and SURE also gets it wrong. Clean-APR predicts truck correctly at 98 percent confidence. For the second truck, our combined method is still wrong, but ranks it in the highest-risk four percent, so it is rejected at 90 percent coverage. This shows a remaining error that the combined score flags; the ablation establishes SIRC-Norm's separate contribution.

### Slide 9 | Efficiency

提示：读延迟柱和计时边界；不声称与 SURE 通过统计等价检验。

> We measured inference on an RTX 5070 Ti Laptop GPU, including input transfer, preprocessing, prediction, and returning the score to the CPU. Mean single-image latency is 2.912 milliseconds, compared with 7.058 for the ensemble, a 2.42-fold speedup. SIRC-Norm adds 0.087 milliseconds over Clean-APR alone. Five-seed training takes 16.57 hours, close to SURE's 16.72 hours.

### Slide 10 | Limitations

提示：保留两点局限；固定部署阈值需要另行验证。

> There are two main limitations. Clean accuracy is 0.166 percentage points below SURE, and strong corruption remains difficult: Gaussian Noise 5 accuracy is only 35.25 percent. We tested one backbone and eight corruption families. Also, 90 percent coverage is imposed within each test condition. A deployed system would need to validate a fixed rejection threshold separately.

### Slide 11 | Conclusion

提示：直接回答开场问题；留此页进入问答，不读附录索引。

> In this evaluation, one backbone pass can outperform a three-member ensemble under corruption. Clean-APR provides most of the improvement, and SIRC-Norm adds a small gain in error ranking. The gains extend to previously unseen conditions, with lower inference latency. Thank you. We're happy to take your questions.

## Q&A preparation

每位成员都应能解释完整流程，并以本人真实技术产物说明贡献。以下不属于 7 分钟正文。第 12–18 页在正常放映时隐藏，PDF 保留全部 18 页。

| 问题 / 跳转 | 建议英文回答 |
| --- | --- |
| Historical 数据是否用于开发？A6 | The historical conditions informed method development and the decision to expand training. Checkpoints and SIRC parameters used clean validation. The confirmatory evaluation used frozen models on 12 previously unseen conditions. Round 28 replays are post-hoc diagnostics, not a new blind test. |
| risk@90 是固定部署阈值吗？A5 | We rank each condition's 10,000 predictions and retain the 9,000 lowest-risk ones. This is a common-coverage benchmark comparison. It does not establish a fixed threshold for deployment. |
| M2 有多少独立贡献？A1 | On Clean-APR checkpoints, SIRC-Norm adds 0.00210 historical and 0.00170 blind error AUROC; both intervals exclude zero. Incremental risk@90 reductions are only 0.015 and 0.022 percentage points, and both intervals cross zero. Class predictions and calibration stay unchanged. |
| 为什么选 norm？A1 / A7 | The norm is available from the same forward pass. Centroid scoring worsened macro AUROC in the historical comparison. The later PCA ablation improved AURC but worsened macro risk@90. These results support our choice for this evaluation. |
| 全部条件都胜出吗？A2 / A6 | Against the ensemble, our method improves mean accuracy, risk@90 and error AUROC in all 12 historical and all 12 confirmatory conditions. Against SURE, risk@90 improves in 11 of 12 historical and 9 of 12 blind conditions. Frost severity five is one exception. These counts describe condition means, not individual significance tests. |
| Fixed-answer 实验是什么意思？A3 | We keep a member's class prediction fixed and replace only its confidence score with ensemble scoring for that class. Risk falls by 0.7225 percentage points. In the rotated-member analysis, scoring newly rejects 14.12 percent of high-confidence disagreement errors and 0.37 percent of high-confidence unanimous errors. This isolates ranking from changes in the predicted class. |
| 图片能证明 M2 新增拦截吗？A1 | The example compares different predictors and illustrates the combined system. It does not isolate an additional rejection caused by M2 on the same checkpoint. The matched scoring ablation provides the independent evidence. |
| 600,000 events 是独立图片吗？A5 | Each condition has 10,000 views of CIFAR-10 test originals. Twelve conditions and five seeds give 600,000 prediction events per method, with repeated originals. The bootstrap resamples original near-duplicate groups with class stratification and pairs methods and conditions. Its intervals describe image-level uncertainty for the evaluated checkpoints. |
| 训练比较是否公平？A5 | SURE and Clean-APR use the same split, backbone, 200-epoch budget and auxiliary batch size. Clean-APR replaces half the auxiliary views without adding forward calls. Five-seed wall-clock totals are close, although laptop power conditions vary. The ensemble requires three backbone evaluations at inference. |
| 为什么不保留 M3 / Round 28？A4 / A7 | M3 shortened two-seed training by 37.8 percent but failed the quality gates. Round 28's temperature and PCA combination improved some ranking measures but worsened macro risk@90 and shifted calibration. We report these as ablations. |
| 0.0 difference 说明什么？A5 | Saved audits recomputed metrics and scoring parameters and reaggregated timing records without a numeric discrepancy. This verifies consistency with those artifacts; it does not establish generalization or a causal mechanism. |

个人贡献回答应依据 [individual contribution record](individual-contributions.md) 中本人实际完成的工作，准备约 20 秒：做了什么、对应代码或分析产物、本人怎样验证。两人各准备至少一轮关于对方工作和整个流程的问答。

## Evidence and regeneration

- 主结果与区间：[Historical summary](../experiments/round27/evidence/phase2-summary.json) · [Confirmatory summary](../experiments/round27/evidence/phase2-blind-summary.json)。条件均值胜负与配对统计区间是不同证据。
- 效率：[Timing summary](../experiments/round27/evidence/phase2-timing-summary.json)。与 SURE 的延迟差区间跨零，不能据此声称统计等价。
- 案例：`outputs/course-materials/case-study-20261206.json`；展示为真实 CIFAR-10 / CIFAR-10-C 图片，增强示意使用实际变换。
- 第 3 页保留 SURE 架构图，第 5 页保留真实增强对比和改进流程图，用于讲清修改位置及训练、推理路径。
- 构建：[Builder](../../scripts/build_round27_english_presentation.mjs) 从本讲稿生成主讲备注并读取封存指标。环境和命令见 [reproduction checklist](reproduction-checklist.md#4-build-the-english-submission-pdfs-and-slides)。
