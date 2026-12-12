# IntroML Final Project Presentation (English)

Updated: 2026-12-13 | 11 main slides + 11 hidden Q&A slides | Team: Lin Duo (`524370910195`), Shao Ziheng (`524370910255`)

[PowerPoint](deliverables/presentation-final.pptx) · [Slide PDF](deliverables/presentation.pdf)

## 口播与排练安排

英文引用段落为最终口播正文，也是 PowerPoint 主讲备注的唯一正文来源。中文提示、来源和问答不计入口播字数。已按 humanizer 流程删去夸张评价、重复报数和模板化过渡，保留已核验结论及必要边界。

正文按空白分词为 726 词（Part I 336，Part II 390），按 130 词/分钟估算纯口播约 5 分 35 秒。第 4 页为 61 词，纯口播约 28 秒，连同指图按 40 秒安排。数字、缩写的实际读法会影响用时，估算不是实测。课程要求 7 分钟展示、3 分钟问答；下表包含停顿、指图和交接，计划在 6:40 收束，留 20 秒余量。完整排练后请在 [rehearsal log](rehearsal-log.md) 记录真实用时。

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

提示：先完整读出 RQ：单模型能否在一次前向内，像三模型集成一样识别受扰图片的不可靠预测；再明确 CIFAR-10 用于训练、干净 CIFAR-10 Val 用于选模和标定，CIFAR-10-C 仅用于 TEST。指同一卡车的同标签受扰视图引出数据；两组各 12 条件，详细图示见 A9。

> Our question is whether one model can identify unreliable predictions under corruption as well as a three-member ensemble, using one forward pass. We train on clean CIFAR-10 and use clean CIFAR-10 validation to select checkpoints and calibrate scoring. CIFAR-10-C is used only for testing: it corrupts the same ten thousand test images while keeping labels unchanged. We evaluate four historical and four later confirmatory corruption types at severities one, three and five. We measure classification accuracy, errors among the accepted ninety percent, error ranking and calibration.

### Slide 3 | Baselines and SURE architecture

提示：先读 risk@90，再指损失公式：CE 学分类、RegMixup 学混合软标签、CRL 按训练历史正确性约束置信度。红框是辅助训练视图，绿框是推理时读取特征范数的位置；详细公式与 SAM／SWA 留到 A5。

> All three baselines use ResNet-18. Historical selective risk falls from 23.59 percent for the plain model to 22.02 for the ensemble and 20.17 for SURE. SURE combines clean cross-entropy with RegMixup and correctness ranking, each weighted by 0.5. RegMixup supervises mixed images with soft labels. Ranking encourages higher confidence for historically more reliable training samples. The red box marks auxiliary images. The green box recovers feature magnitude before the cosine classifier.

### Slide 4 | Bottleneck and hypothesis

提示：依次指干净卡车、与飞机 50/50 混合的 RegMixup 示意、Gaussian Noise 3；用标签区别讲清训练增强与测试扰动的差别，再读 36.63%。这是改进动机，不能把示意图当作已证明的因果机制。按约 40 秒讲完，M2 接在第 5 页。

> RegMixup blends this truck with an airplane and mixes their labels. Gaussian noise adds random pixel perturbations, while the label remains truck. These transformations differ. Across five seeds, SURE reaches only 36.63 percent accuracy on Gaussian Noise 3, below the ensemble, despite better performance on motion blur. This motivates our hypothesis: replacing pixel mixing with amplitude mixing may improve noise robustness.

### Slide 5 | Method visualization and handoff

提示：先指真实增强对比，再沿训练／推理流程图讲。右上公式说明辅助损失按半个 batch 的 RegMixup 与 APR 平均，外层权重仍为 0.5，普通 CE 与 CRL 保留。APR 用源图硬标签；SIRC 不参与训练 loss。重建后有像素裁剪，不声称最终图严格保持相位。

> Clean-APR replaces half the auxiliary batch. It mixes Fourier amplitudes, reconstructs with the source phase, and keeps the source hard label. The auxiliary loss averages RegMixup and APR, while clean cross-entropy and correctness ranking stay unchanged. Batch size and forward calls stay the same. SIRC-Norm is inference-only scoring: it combines softmax confidence with the pre-head feature norm. Its gate uses clean validation, and class predictions stay unchanged. Shao Ziheng will explain the results.

### Slide 6 | Main results

提示：历史集与未曝光条件各读一组结果；区间细节留在 A6。

> Thank you. These results average five matched seeds and weight each corruption condition equally. On the historical benchmark, our method reaches 79.34 percent accuracy and 16.46 percent selective risk, 5.56 percentage points below the ensemble. On the 12 unseen conditions, accuracy is 80.51 percent and risk is 15.10 percent, 4.72 points below the ensemble. Paired bootstrap intervals support both risk reductions. The unseen-condition result provides evidence that the improvement extends beyond the corruptions used during development.

### Slide 7 | Component ablation

提示：M1 提供主要收益，M2 的可靠增量证据是 AUROC；risk@90 区间跨零。

> The four-row ablation separates the contributions. Clean-APR drives most of the gain: Gaussian Noise 3 accuracy rises from 36.63 to 50.13 percent, and historical selective risk falls to 16.48 percent before adding SIRC-Norm. SIRC-Norm then improves error AUROC by 0.00210 on historical conditions and 0.00170 on unseen conditions, with intervals above zero. Its incremental risk-at-90 intervals cross zero. We therefore describe its contribution as a modest improvement in error ranking. It also lowers mean AURC in all 24 evaluated corruption conditions.

### Slide 8 | Image cases

提示：先指两张卡车的干净／Gaussian Noise 3 对照，再读真实类别 truck 与错误预测 frog／bird；区分被改正的分类与仍错误但被拒答的分类。图为描述性案例，不能代表全部图片；组合拒答不能单独归因为 M2。

> These are real test images from seed 142. For the first truck, the plain model confidently predicts frog, and SURE also gets it wrong. Clean-APR predicts truck correctly at 98 percent confidence. For the second truck, our combined method is still wrong, but ranks it in the highest-risk four percent, so it is rejected at 90 percent coverage. This shows a remaining error that the combined score flags; the ablation establishes SIRC-Norm's separate contribution.

### Slide 9 | Efficiency

提示：读延迟柱和计时边界；不声称与 SURE 通过统计等价检验。

> We measured inference on an RTX 5070 Ti Laptop GPU, including input transfer, preprocessing, prediction, and returning the score to the CPU. Mean single-image latency is 2.912 milliseconds, compared with 7.058 for the ensemble, a 2.42-fold speedup. SIRC-Norm adds 0.087 milliseconds over Clean-APR alone. Five-seed training takes 16.57 hours, close to SURE's 16.72 hours.

### Slide 10 | Limitations

提示：保留干净精度、强噪声与固定部署阈值的局限；指出 A8 的两种子标签噪声扩展及区间跨零；跨数据集仍未验证。Animal-10N／Food-101N 是论文中的带噪声标签训练任务，不能直接用 CIFAR-10 权重复现。

> Clean accuracy is 0.166 percentage points below SURE, and Gaussian Noise 5 accuracy is only 35.25 percent. Evidence covers one backbone and eight corruption families. A separate two-seed CIFAR-10N experiment is in Appendix A8; its improvement interval crosses zero. Cross-dataset generalization remains untested. Our risk-at-90 comparison also sets coverage within each condition, so deployment needs separate fixed-threshold validation.

### Slide 11 | Conclusion

提示：直接回答开场问题；留此页进入问答，不读附录索引。

> In this evaluation, one backbone pass can outperform a three-member ensemble under corruption. Clean-APR provides most of the improvement, and SIRC-Norm adds a small gain in error ranking. The gains extend to previously unseen conditions, with lower inference latency. Thank you. We're happy to take your questions.

## Q&A preparation

每位成员都应能解释完整流程，并以本人真实技术产物说明贡献。以下不属于 7 分钟正文。第 12–22 页在正常放映时隐藏，PDF 保留全部 22 页；A8 为 Round 29 标签噪声扩展，A9 为 CIFAR-10-C 数据、条件和错误说明，A10（第 21 页）为 Round 27 APR 比例／辅助权重的短程敏感性实验，A11（第 22 页）为原正式五种子模型的 ECE／关键指标重放复核。

| 问题 / 跳转 | 建议英文回答 |
| --- | --- |
| CIFAR-10-C 与选用集合是什么？Slide 2 / A9 | CIFAR-10-C applies image corruptions to the same 10,000 test originals and keeps class labels unchanged. We use four historical development types and four later confirmatory types, each at severities 1, 3 and 5. Each group has 12 conditions, with repeated originals, not 120,000 independent images. A classification error means the predicted class differs from the original label; corruption is not a label error. CIFAR-10N instead changes training labels. |
| SURE 的 loss 怎么设计？Slide 3 / A5 | The loss is clean cross-entropy plus 0.5 times RegMixup cross-entropy and 0.5 times correctness ranking loss. RegMixup uses soft targets with a mixing coefficient sampled from Beta(10,10). CRL aligns maximum-softmax confidence with normalized historical training correctness. The cosine classifier defines the logits, SAM optimizes the loss in a weight neighborhood, and SWA averages weights. |
| Clean-APR 是额外增加一项完整 loss 吗？Slide 5 / A5 | It replaces half the existing auxiliary batch. The auxiliary loss is the sample-weighted mean of soft-label RegMixup cross-entropy and source-hard-label APR cross-entropy. On an even batch, each contributes half of that auxiliary mean, which retains the outer 0.5 weight. Clean cross-entropy and the 0.5 CRL term remain. SIRC-Norm changes inference risk scores only. |
| 为什么选 50% APR？A10 | We fixed 50% APR and an auxiliary weight of 0.5 for the original main study. Appendix A10 is a later sensitivity check of six matched configurations at one seed for 40 epochs. B has the lowest Gaussian validation risk at 90% coverage, 48.334%, compared with 79.920% for A. Using all APR or doubling the weight does not consistently improve Gaussian robustness. This supports the recipe in this short run, but does not establish an optimum across seeds or after 200 epochs. |
| B 就是正式实验吗？A10 / A5 | B matches the main training recipe: CE plus 0.25 RegMixup, 0.25 APR and 0.5 CRL, with the same cosine scale and SAM. This B is a new 40-epoch run at seed 142, with MSP and no SWA. The original main study used five seeds, 200 epochs, SWA and SIRC-Norm. The recipe corresponds, but the checkpoint and full experimental setting differ. |
| 是根据这张表选择正式配方的吗？A10 | No. The 50% ratio and 0.5 auxiliary weight were fixed before the original main study. This matrix was run later as a development sensitivity check. It did not select the original recipe, and it provides no new untouched confirmatory test. |
| 消融用测试集调参了吗？A10 | These six runs used 38,992 training and 3,901 validation images. Checkpoints were selected by the earliest highest clean-validation correct count. Gaussian evaluation used one shared fixed validation view with sigma 0.10 in [0,1] pixels, evaluated once per selected checkpoint. No official test images or SIRC scoring were used. This Gaussian view is separate from the official CIFAR-10-C severity benchmarks. |
| B 的干净精度代价可靠吗？A10 | B's selected-checkpoint clean accuracy is 0.256 percentage points below A, but its last-ten-epoch mean is 1.251 points higher. E has the highest selected clean accuracy, 90.079%. The clean comparison depends on epoch selection, so we do not claim a stable clean-accuracy cost or that B is best on every metric. |
| 为什么只有一个 seed、40 轮？A10 | This is a limited development sensitivity check. All six configurations share initialization, sample order and crop/flip augmentation, and retain the first 40 epochs of the original 200-epoch cosine schedule. It is enough to describe this matched short-run comparison, but not to establish significance across seeds or the best full-budget setting. That would require a separate multi-seed, full-budget experiment. |
| 为什么不补 Animal-10N／Food-101N？Slide 10 / A5 | SURE uses these datasets to study learning with noisy training labels. Their classes differ from CIFAR-10, so our frozen CIFAR-10 classifier cannot reproduce those experiments. Appendix A8 reports a separately retrained two-seed CIFAR-10N comparison. Its paired interval crosses zero. Animal-10N and Food-101N remain untested; cross-dataset claims require dataset-specific training and matched baselines. |
| 标签噪声扩展是否显著？A8 | SURE-APR reaches 84.160% mean accuracy versus 82.140% for SURE. Paired gains are +2.18 and +1.86 percentage points. The two-seed paired t interval is [-0.013, +4.053] points and crosses zero, so the result is exploratory. Train and validation labels are noisy; the official test labels are clean. The auxiliary and CRL weights are 1.0 and 0.2, unlike the main study. |
| Historical 数据是否用于开发？A6 | The historical conditions informed method development and the decision to expand training. Checkpoints and SIRC parameters used clean validation. The confirmatory evaluation used frozen models on 12 previously unseen conditions. Round 28 replays are post-hoc diagnostics, not a new blind test. |
| RegMixup 图是否证明 Gaussian 弱点的原因？Slide 4 / A1 | The illustration compares transformations. RegMixup blends pixels and label targets from two images, while Gaussian noise perturbs one image without changing its label. This motivates our augmentation hypothesis. It does not isolate a causal mechanism. Original SURE also trains on clean images; the component ablation measures the effect of replacing half its auxiliary batch. |
| risk@90 是固定部署阈值吗？A5 | We rank each condition's 10,000 predictions and retain the 9,000 lowest-risk ones. This is a common-coverage benchmark comparison. It does not establish a fixed threshold for deployment. |
| M2 有多少独立贡献？A1 | On Clean-APR checkpoints, SIRC-Norm adds 0.00210 historical and 0.00170 blind error AUROC; both intervals exclude zero. Incremental risk@90 reductions are only 0.015 and 0.022 percentage points, and both intervals cross zero. Class predictions and calibration stay unchanged. |
| ECE 测的是什么？A11 | ECE measures the gap between classification confidence and observed accuracy. We use the classifier's maximum-softmax probability and 15 equal-width bins on all predictions, including the final bin for confidence one. Each condition has 10,000 images. We compute ECE separately for each condition and seed, then average equally. It is not calibration measured only after rejection, and it is not a pooled-image ECE. |
| 主实验 ECE 有改善吗？A11 | Clean-APR has ECE of 0.827% on clean images, 6.725% on historical conditions and 5.713% on the original confirmatory-condition replay. SURE has 0.936%, 8.128% and 6.333%, respectively. These are five-seed condition means. The lower group means do not imply improvement in every corruption condition or establish significance across seeds. |
| SIRC 能降低 ECE 吗？A11 | SIRC changes risk ranking, not the classifier's probability vector. Therefore its accuracy, ECE, NLL and Brier score are identical on the same checkpoint. The observed calibration improvement belongs to the Clean-APR classifier. SIRC's independent contribution is assessed by error AUROC, AURC and selective risk. |
| 这次是新的盲测吗？A11 | No. We replayed the original frozen main-study checkpoints on already exposed clean, historical and original confirmatory conditions. We did not retrain, reselect checkpoints or refit gates. This checks reproducibility and saves per-image logits and calibration bins, while preserving the original confirmatory evidence. It adds no new untouched test. |
| 为什么选 norm？A1 / A7 | The norm is available from the same forward pass. Centroid scoring worsened macro AUROC in the historical comparison. The later PCA ablation improved AURC but worsened macro risk@90. These results support our choice for this evaluation. |
| 全部条件都胜出吗？A2 / A6 | Against the ensemble, our method improves mean accuracy, risk@90 and error AUROC in all 12 historical and all 12 confirmatory conditions. Against SURE, risk@90 improves in 11 of 12 historical and 9 of 12 blind conditions. Frost severity five is one exception. These counts describe condition means, not individual significance tests. |
| Fixed-answer 实验是什么意思？A3 | We keep a member's class prediction fixed and replace only its confidence score with ensemble scoring for that class. Risk falls by 0.7225 percentage points. In the rotated-member analysis, scoring newly rejects 14.12 percent of high-confidence disagreement errors and 0.37 percent of high-confidence unanimous errors. This isolates ranking from changes in the predicted class. |
| 图片能证明 M2 新增拦截吗？A1 | The example compares different predictors and illustrates the combined system. It does not isolate an additional rejection caused by M2 on the same checkpoint. The matched scoring ablation provides the independent evidence. |
| 600,000 events 是独立图片吗？A5 | Each condition has 10,000 views of CIFAR-10 test originals. Twelve conditions and five seeds give 600,000 prediction events per method, with repeated originals. The bootstrap resamples original near-duplicate groups with class stratification and pairs methods and conditions. Its intervals describe image-level uncertainty for the evaluated checkpoints. |
| 训练比较是否公平？A5 | SURE and Clean-APR use the same split, backbone, 200-epoch budget and auxiliary batch size. Clean-APR replaces half the auxiliary views without adding forward calls. Five-seed wall-clock totals are close, although laptop power conditions vary. The ensemble requires three backbone evaluations at inference. |
| 为什么不保留 M3 / Round 28？A4 / A7 | M3 shortened two-seed training by 37.8 percent but failed the quality gates. Round 28's temperature and PCA combination improved some ranking measures but worsened macro risk@90 and shifted calibration. We report these as ablations. |
| 0.0 difference 说明什么？A5 / A11 | The original saved audits reported no discrepancy for their checked artifacts. The later A11 replay records small floating-point differences and three high-confidence count differences caused by two threshold-adjacent ensemble predictions. Accuracy and risks at 80%, 90% and 95% coverage match the original values. These checks establish reproducibility for the frozen models, not generalization or a causal mechanism. |

个人贡献回答应依据 [individual contribution record](individual-contributions.md) 中本人实际完成的工作，准备约 20 秒：做了什么、对应代码或分析产物、本人怎样验证。两人各准备至少一轮关于对方工作和整个流程的问答。

### A10 中文答辩提示

老师问“为什么 50%”时，先说这是原正式研究预先固定的配方，之后才做六组补充实验。指 B 行说明：在此次同初始化、同数据顺序、同裁剪翻转的 40 轮比较中，B 的 Gaussian 验证 risk@90 最低；保留部分 RegMixup 与部分 APR 的结果支持这一配方，但表格本身不能证明机制或全局最优。不要说“先搜索出 B，再做原正式实验”。

老师问“B 是不是正式设置”时，回答“训练配方对应，完整实验不同”：B 为 `CE + 0.25 RegMixup + 0.25 APR + 0.5 CRL`；原主实验为五种子、200 轮、SWA，最终结合 SIRC-Norm，本次为新重训的单种子、40 轮、MSP、无 SWA。不要将本页 48.334% 的单视图验证风险与第 6 页官方多条件测试宏平均直接比较。

老师问“有没有显著性／能否证明 50% 最优”时，明确回答没有跨种子统计证据；这里只能报告该短程设置的观测结果。若追问干净精度，说明最佳轮与末十轮均值方向不同，E 的最佳轮干净精度最高，因此没有稳定干净代价或全面最优结论。A10 是隐藏第 21 页，只在问答时跳转，不增加 726 词主讲正文。

### A11 中文答辩提示

老师问 ECE 时，解释“模型说自己有多大把握，与这一置信度区间里的真实正确率是否一致”。ECE15 使用分类 MSP，覆盖全部预测，15 个等宽箱的误差按样本数加权；不能把 SIRC 风险当作分类概率，也不能说是仅对保留的 90% 测 ECE。先每条件、每种子算，再等权平均；五种子 SD 是波动描述，不等于显著性。

老师问重测与旧报告有何关系时，说明这次重载原冻结主实验模型，保存逐图 logits、范数和分箱记录，使用原门控；没有重新训练或选择模型。旧前向与新的特征提取／批次路径会有微小浮点差异，完整差值保留在独立结果中，不能概括为“所有原始字节都相同”。原验证集条件已经曝光，本次是重放复核，不能称为新盲测。A10 的单种子 40 轮结果和 A11 的正式五种子模型结果属于不同实验。

## Evidence and regeneration

- 损失与论文范围：[SURE 原论文](../references/2403.00543v1.pdf) §3.1、公式 (1)–(5)、附录 A 及 §4.1／§4.4；[原版实现](../../src/sure_training.py)、[Clean-APR 实现](../../src/round27_training.py)。本次核对五种子实际 `config.json`：`mixup_weight=0.5`、`crl_weight=0.5`、`apr_fraction=0.5`、`mixup_beta=10.0`。只补充说明，未训练或新增模型评测。
- 第 3 页用可编辑公式补全实际权重；第 5 页解释辅助损失替换及 SIRC 推理评分；A5 补充 CRL、SAM／SWA 与四次训练前向的边界。第 10 页指向 A8 的 CIFAR-10N 两种子结果，并保留跨数据集未验证边界。Animal-10N 与 CIFAR-10 虽同为十类，类别语义不同，Food-101N 为 101 类。
- 主结果与区间：[Historical summary](../experiments/round27/evidence/phase2-summary.json) · [Confirmatory summary](../experiments/round27/evidence/phase2-blind-summary.json)。条件均值胜负与配对统计区间是不同证据。
- 效率：[Timing summary](../experiments/round27/evidence/phase2-timing-summary.json)。与 SURE 的延迟差区间跨零，不能据此声称统计等价。
- 案例：`outputs/course-materials/case-study-20261206.json`；展示为真实 CIFAR-10 / CIFAR-10-C 图片，增强示意使用实际变换。
- 第 3 页保留 SURE 架构图，第 5 页保留真实增强对比和改进流程图，用于讲清修改位置及训练、推理路径。
- 第 4 页展示 truck #50089、与 airplane #50003 的 50/50 RegMixup 示意及对应 Gaussian Noise 3 图。干净／噪声 PNG 与数据逐像素一致；RegMixup 用实际像素混合公式生成、仅为变换示意，未用于训练。实际训练的 lambda 来自 Beta(10,10)，并保留干净图分支；图示差别不单独证明噪声弱点的原因。用 `python -B -m scripts.extract_presentation_noise_example` 重建图片。
- 构建：[Builder](../../scripts/build_round27_english_presentation.mjs) 从本讲稿生成主讲备注并读取封存指标。环境和命令见 [reproduction checklist](reproduction-checklist.md#4-build-the-english-submission-pdfs-and-slides)。

- A8：[Round 29 结果](../experiments/round29/cifar10n-results.md)与[独立复核](../experiments/round29/evidence/cifar10n-independent-audit.json)。六模型均已冻结后测试，均值与样本标准差按两种子计算，配对 t 区间跨零；Animal 尚未完成。使用 [附录构建器](../../scripts/append_cifar10n_course_results.py) 对原生 PPT 导入工作区追加，命令见复现清单。

- CIFAR-10-C 数据说明：第 2 页为主讲概览，第 8 页为两组真实标签／预测案例，A9 为全部 8 类及强度对照。图片从官方落盘数组按原索引提取，未重新生成扰动；[像素与案例证据](data/cifar10c-overview-evidence.json)记录来源哈希。使用 [原生编辑构建器](../../scripts/add_cifar10c_presentation_overview.py) 复现，未训练或新增模型评测。

- A10：[APR 六组实验结果](../experiments/round27/apr-ablation-results.md)、[冻结指标](../experiments/round27/evidence/apr-ablation-metrics.csv)、[协议](../experiments/round27/evidence/apr-ablation-protocol.json)及[独立权重／logits 复核](../experiments/round27/evidence/apr-ablation-final-artifact-audit.json)。风险分母为 `ceil(0.9 × 3,901) = 3,511`，表格以百分比展示，差值以 pp 展示。用[附录构建器](../../scripts/append_apr_ablation_presentation.py)读取冻结证据追加原生表格；[交付复核](data/apr-ablation-appendix-verification.json)记录原 20 页 XML／备注及渲染一致性。本次课件编辑未重训或运行模型评测。

- A11：[主实验关键指标重测](../experiments/round27/main-remeasurement-results.md) · [750 行指标](../experiments/round27/evidence/main-remeasurement-metrics.csv) · [11,250 行 ECE 分箱](../experiments/round27/evidence/main-remeasurement-ece-bins.csv) · [独立审计](../experiments/round27/evidence/main-remeasurement-audit.json)。[评测入口](../../scripts/remeasure_round27.py)重放原冻结权重；[课件构建器](../../scripts/append_main_metrics_presentation.py)仅读取通过审计的结果。[交付复核](data/main-metrics-appendix-verification.json)记录 A11 及前 21 页一致性。此次新增原模型评测重放，未训练或重新计时。
