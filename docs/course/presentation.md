# IntroML Final Project Presentation (English)

Updated: 2026-12-13 | 11 main slides + 11 hidden Q&A slides | Team: Lin Duo (`524370910195`), Shao Ziheng (`524370910255`)

[PowerPoint](deliverables/presentation-final.pptx) · [Slide PDF](deliverables/presentation.pdf)

## 口播与排练安排

英文引用段落为最终口播正文，也是 PowerPoint 主讲备注的唯一正文来源。中文提示、来源和问答不计入口播字数。已按 humanizer 流程删去夸张评价、重复报数和模板化过渡，保留已核验结论及必要边界。

正文按空白分词共 624 词（Part I 304，Part II 320），按每分钟 130 词估算约 4 分 48 秒。课程安排为 7 分钟展示、3 分钟问答。下表包含指图、停顿与交接，目标 6:40 收束，尚未实测。请在 [rehearsal log](rehearsal-log.md) 记录实际用时。

| Slide | 主题 | 主讲人 | 目标时段 | 秒数 |
| --- | --- | --- | --- | ---: |
| 1 | Research question | Lin Duo | 0:00–0:25 | 25 |
| 2 | Task, metrics and protocol | Lin Duo | 0:25–1:10 | 45 |
| 3 | SURE baseline | Lin Duo | 1:10–1:45 | 35 |
| 4 | Bottleneck and hypothesis | Lin Duo | 1:45–2:25 | 40 |
| 5 | Method visualization and handoff | Lin Duo | 2:25–3:10 | 45 |
| 6 | Main results | Shao Ziheng | 3:10–3:55 | 45 |
| 7 | APR ratio ablation | Shao Ziheng | 3:55–4:40 | 45 |
| 8 | Image cases | Shao Ziheng | 4:40–5:15 | 35 |
| 9 | Efficiency | Shao Ziheng | 5:15–5:45 | 30 |
| 10 | Limitations | Shao Ziheng | 5:45–6:15 | 30 |
| 11 | Conclusion | Shao Ziheng | 6:15–6:40 | 25 |

## Final spoken script

### Slide 1 | Research question

提示：先提出相同覆盖率下的研究问题。

> Suppose a classifier can decline an image when it is unsure. Can we reduce its mistakes without making it decline more images? We adapt SURE using amplitude-phase recombination, or APR.

### Slide 2 | Task, metrics and protocol

提示：指同一辆卡车，解释每个条件保留 9,000 张及风险分母。

> These five pictures show the same truck. Its label stays the same even when noise makes it hard to recognize. We train on clean CIFAR-10 and select checkpoints on clean validation images. For each test condition we keep the nine thousand most confident predictions out of ten thousand. The fraction of errors among those nine thousand is risk at ninety. We used twelve conditions for development, then evaluated twelve new conditions after freezing the models.

### Slide 3 | SURE baseline

提示：由上至下讲两条训练分支。干净样本用于分类和正确性排序，辅助样本用混合标签计算交叉熵。指出蓝色 0.5 项，给第 5 页做铺垫。

> SURE still makes about one error in five accepted predictions. Here is how it trains. The clean images teach the model to classify and to give higher confidence to examples it gets right more often. A second batch mixes images and labels through RegMixup. Both batches go through the same network. Look at the blue term below. RegMixup has a weight of one half. That is the part we change.

### Slide 4 | Bottleneck and hypothesis

提示：对比噪声和混合标签，说明动机，避免推断因果。

> Look at the gap between blur and noise. SURE gets fewer than four in ten images right under level-three Gaussian noise. Its RegMixup training blends pixels and labels from two different classes. Adding noise to a truck changes how it looks, but the label is still truck. That observation motivated a different augmentation.

### Slide 5 | Method visualization and handoff

提示：先沿上图说明两幅图各自做傅里叶变换。混合幅度，保留卡车的相位，逆变换后裁剪像素。30/70 是示例插值比例，64/128 是训练批次中的样本占比。A3 展开频谱与公式。

> Follow the truck and airplane from left to right. A Fourier transform separates each image into amplitude and phase. We mix the amplitudes, here thirty percent truck and seventy percent airplane. We keep the truck’s phase and use the inverse transform to reconstruct an image. Its training label stays truck. The mix varies by image. Below, APR replaces half the RegMixup examples, so the two losses each get a quarter. Shao Ziheng will show the results.

### Slide 6 | Main results

提示：先读两组风险差，再回到三级高斯噪声。

> Across five matched seeds, APR cuts risk from 20.17 to 16.48 percent on historical shifts. On the twelve unseen conditions, it falls from 17.33 to 15.12 percent. Both paired intervals are below zero. We also checked the weakness that motivated this change. On level-three Gaussian noise, accuracy rose from 36.63 to 50.13 percent. Both models used the same confidence score.

### Slide 7 | APR ratio ablation

提示：A、B、C 仅改变 APR 比例。强调先确定正式配方，后做短程验证。

> Why keep half of RegMixup? In a follow-up validation study, we held the auxiliary loss weight fixed. The half-and-half mix had lower Gaussian risk than either extreme. This was one seed over forty epochs, so the best ratio for full training remains open. We also tested an optional scoring change called SIRC-Norm. It slightly improved error ranking, but its benefit at ninety percent coverage was uncertain and clean risk rose slightly.

### Slide 8 | Image cases

提示：左图纠正，右图拒绝。两例均为 APR + MSP。

> Both trucks have level-three Gaussian noise. On the left, SURE predicts frog and accepts the mistake. APR predicts truck correctly. On the right, both models are wrong. SURE accepts its prediction, but APR ranks the image below the cutoff of nine thousand and rejects it. These examples illustrate two ways to reduce accepted errors.

### Slide 9 | Efficiency

提示：读相同计时边界下的观测值。

> The Fourier operations happen during training. At inference both models make one pass through ResNet-18. We measured about 2.94 milliseconds per image for SURE and 2.83 for APR on the same laptop GPU. Training time was also similar across the five seeds.

### Slide 10 | Limitations

提示：聚焦干净准确率、严重高斯噪声和部署阈值。若被追问反例，可用 A6 的五级霜冻结果。

> APR has limits. Clean accuracy falls by about 0.17 percentage points. With the strongest Gaussian noise, APR gets only about a third of images right. We also set coverage separately for each condition. A fixed confidence threshold would need its own evaluation before deployment.

### Slide 11 | Conclusion

提示：用确认组结果回答开场问题。

> Can we reduce errors without rejecting more images? Yes, on the shifts we tested. Compared with SURE, APR reduced the error rate among accepted predictions by 2.21 percentage points on unseen conditions. Accuracy and calibration improved too, with the same one-pass scoring rule. Thank you. We welcome your questions.

## Q&A preparation

每位成员都应能解释完整流程，并以本人真实技术产物说明贡献。以下不属于 7 分钟正文。第 12–22 页在正常放映时隐藏，PDF 保留全部 22 页；A8 为 Round 29 标签噪声扩展，A9 为 CIFAR-10-C 数据、条件和错误说明，A10（第 21 页）为 Round 27 APR 比例／辅助权重的短程敏感性实验，A11（第 22 页）为原正式五种子模型的 ECE／关键指标重放复核。

| 问题 / 跳转 | 建议英文回答 |
| --- | --- |
| CIFAR-10-C 与选用集合是什么？Slide 2 / A9 | CIFAR-10-C applies image corruptions to the same 10,000 test originals and keeps class labels unchanged. We use four historical development types and four later confirmatory types, each at severities 1, 3 and 5. Each group has 12 conditions, with repeated originals, not 120,000 independent images. A classification error means the predicted class differs from the original label; corruption is not a label error. CIFAR-10N instead changes training labels. |
| SURE 的 loss 怎么设计？Slide 3 / A5 | The loss is clean cross-entropy plus 0.5 times RegMixup cross-entropy and 0.5 times correctness ranking loss. RegMixup uses soft targets with a mixing coefficient sampled from Beta(10,10). CRL aligns maximum-softmax confidence with normalized historical training correctness. The cosine classifier defines the logits, SAM optimizes the loss in a weight neighborhood, and SWA averages weights. |
| APR 的两个 0.25 从哪里来？Slide 5 / A5 | The auxiliary loss has weight 0.5. A full batch has 64 RegMixup and 64 APR examples, so each mean cross-entropy gets 0.5 × 64/128 = 0.25. RegMixup uses soft labels and APR uses the source class. The code weights the two groups by their actual sample counts. |
| 为什么选 50% APR？A10 | We fixed 50% APR and an auxiliary weight of 0.5 for the original main study. Appendix A10 is a later sensitivity check of six matched configurations at one seed for 40 epochs. B has the lowest Gaussian validation risk at 90% coverage, 48.334%, compared with 79.920% for A. Using all APR or doubling the weight does not consistently improve Gaussian robustness. This supports the recipe in this short run, but does not establish an optimum across seeds or after 200 epochs. |
| B 就是正式实验吗？A10 / A5 | B matches the main training recipe: CE plus 0.25 RegMixup, 0.25 APR and 0.5 CRL, with the same cosine scale and SAM. This B is a new 40-epoch run at seed 142, with MSP and no SWA. The main comparison uses five seeds, 200 epochs, SWA and MSP. The recipe corresponds, but the checkpoint and full experimental setting differ. |
| 是根据这张表选择正式配方的吗？A10 | No. The 50% ratio and 0.5 auxiliary weight were fixed before the original main study. This matrix was run later as a development sensitivity check. It did not select the original recipe, and it provides no new untouched confirmatory test. |
| 消融用测试集调参了吗？A10 | These six runs used 38,992 training and 3,901 validation images. Checkpoints were selected by the earliest highest clean-validation correct count. Gaussian evaluation used one shared fixed validation view with sigma 0.10 in [0,1] pixels, evaluated once per selected checkpoint. No official test images or SIRC scoring were used. This Gaussian view is separate from the official CIFAR-10-C severity benchmarks. |
| B 的干净精度代价可靠吗？A10 | B's selected-checkpoint clean accuracy is 0.256 percentage points below A, but its last-ten-epoch mean is 1.251 points higher. E has the highest selected clean accuracy, 90.079%. The clean comparison depends on epoch selection, so we do not claim a stable clean-accuracy cost or that B is best on every metric. |
| 为什么只有一个 seed、40 轮？A10 | This is a limited development sensitivity check. All six configurations share initialization, sample order and crop/flip augmentation, and retain the first 40 epochs of the original 200-epoch cosine schedule. It is enough to describe this matched short-run comparison, but not to establish significance across seeds or the best full-budget setting. That would require a separate multi-seed, full-budget experiment. |
| 为什么不补 Animal-10N／Food-101N？A8 | SURE uses these datasets to study learning with noisy training labels. Their classes differ from CIFAR-10, so our frozen CIFAR-10 classifier cannot reproduce those experiments. Appendix A8 reports a separately retrained two-seed CIFAR-10N comparison. Its paired interval crosses zero. Animal-10N and Food-101N remain untested; cross-dataset claims require dataset-specific training and matched baselines. |
| 标签噪声扩展是否显著？A8 | APR reaches 84.160% mean accuracy versus 82.140% for SURE. Paired gains are +2.18 and +1.86 percentage points. The two-seed paired t interval is [-0.013, +4.053] points and crosses zero, so the result is exploratory. Train and validation labels are noisy; the official test labels are clean. The auxiliary and CRL weights are 1.0 and 0.2, unlike the main study. |
| Historical 数据是否用于开发？A6 | The historical conditions informed method development and the decision to expand training. Checkpoints and SIRC parameters used clean validation. The confirmatory evaluation used frozen models on 12 previously unseen conditions. Round 28 replays are post-hoc diagnostics, not a new blind test. |
| RegMixup 图是否证明 Gaussian 弱点的原因？Slide 4 / A1 | The illustration compares transformations. RegMixup blends pixels and label targets from two images, while Gaussian noise perturbs one image without changing its label. This motivates our augmentation hypothesis. It does not isolate a causal mechanism. Original SURE also trains on clean images; the component ablation measures the effect of replacing half its auxiliary batch. |
| risk@90 是固定部署阈值吗？A5 | We rank each condition's 10,000 predictions and retain the 9,000 lowest-risk ones. This is a common-coverage benchmark comparison. It does not establish a fixed threshold for deployment. |
| SIRC-Norm 有多少独立贡献？A1 | On APR checkpoints, SIRC-Norm adds 0.00210 historical and 0.00170 blind error AUROC; both intervals exclude zero. Incremental risk@90 reductions are only 0.015 and 0.022 percentage points, and both intervals cross zero. Class predictions and calibration stay unchanged. |
| ECE 测的是什么？A11 | ECE measures the gap between classification confidence and observed accuracy. We use the classifier's maximum-softmax probability and 15 equal-width bins on all predictions, including the final bin for confidence one. Each condition has 10,000 images. We compute ECE separately for each condition and seed, then average equally. It is not calibration measured only after rejection, and it is not a pooled-image ECE. |
| 主实验 ECE 有改善吗？A11 | APR has ECE of 0.827% on clean images, 6.725% on historical conditions and 5.713% on the original confirmatory-condition replay. SURE has 0.936%, 8.128% and 6.333%, respectively. These are five-seed condition means. The lower group means do not imply improvement in every corruption condition or establish significance across seeds. |
| SIRC 能降低 ECE 吗？A11 | SIRC changes risk ranking, not the classifier's probability vector. Therefore its accuracy, ECE, NLL and Brier score are identical on the same checkpoint. The observed calibration improvement belongs to the APR classifier. SIRC's independent contribution is assessed by error AUROC, AURC and selective risk. |
| 这次是新的盲测吗？A11 | No. We replayed the original frozen main-study checkpoints on already exposed clean, historical and original confirmatory conditions. We did not retrain, reselect checkpoints or refit gates. This checks reproducibility and saves per-image logits and calibration bins, while preserving the original confirmatory evidence. It adds no new untouched test. |
| 为什么选 norm？A1 / A7 | The norm is available from the same forward pass. Centroid scoring worsened macro AUROC in the historical comparison. The later PCA ablation improved AURC but worsened macro risk@90. These results support our choice for this evaluation. |
| 全部条件都胜出吗？A2 / A6 | No. APR lowered average risk at 90% coverage on ten of twelve unseen conditions. Risk rose slightly on defocus blur 1 and frost 5. |
| APR 是原创方法吗？A3 | Chen et al. introduced APR. Linear amplitude mixing also appears in Xu et al. We test a half-batch adaptation in SURE. In the results, APR means our SURE model trained with this adaptation. |
| 右图的拒绝是否需要 SIRC-Norm？Slide 8 | No. With MSP alone, image 50028 ranks 5,740th under SURE and 9,770th under APR among 10,000 images. The cutoff is 9,000. |
| 600,000 events 是独立图片吗？A6 | Each condition has 10,000 views of CIFAR-10 test originals. Twelve conditions and five seeds give 600,000 prediction events per method, with repeated originals. The bootstrap resamples original near-duplicate groups with class stratification and pairs methods and conditions. Its intervals describe image-level uncertainty for the evaluated checkpoints. |
| 训练比较是否公平？A5 | Both models use the same split, backbone, 200 epochs, auxiliary batch size and loss weights. We compare them with the same MSP scoring rule. |
| 为什么不保留 Fast APR / Round 28？A4 / A7 | Fast APR shortened two-seed training by 37.8 percent but failed the quality gates. Round 28's temperature and PCA combination improved some ranking measures but worsened macro risk@90 and shifted calibration. We report these as ablations. |
| 如何验证案例？Slide 8 | Use seed 142 logits for Gaussian noise 3. Sort each model’s maximum softmax probabilities in descending order and check the rank against 9,000. |

个人贡献回答应依据 [individual contribution record](individual-contributions.md) 中本人实际完成的工作，准备约 20 秒：做了什么、对应代码或分析产物、本人怎样验证。两人各准备至少一轮关于对方工作和整个流程的问答。

### A10 中文答辩提示

老师问“为什么 50%”时，先说这是原正式研究预先固定的配方，之后才做六组补充实验。指 B 行说明：在此次同初始化、同数据顺序、同裁剪翻转的 40 轮比较中，B 的 Gaussian 验证 risk@90 最低；保留部分 RegMixup 与部分 APR 的结果支持这一配方，但表格本身不能证明机制或全局最优。不要说“先搜索出 B，再做原正式实验”。

老师问“B 是不是正式设置”时，回答“训练配方对应，完整实验不同”：B 为 `CE + 0.25 RegMixup + 0.25 APR + 0.5 CRL`；原主实验为五种子、200 轮、SWA，主对照使用 MSP，另测 SIRC-Norm，本次为新重训的单种子、40 轮、MSP、无 SWA。不要将本页 48.334% 的单视图验证风险与第 6 页官方多条件测试宏平均直接比较。

老师问“有没有显著性／能否证明 50% 最优”时，明确回答没有跨种子统计证据；这里只能报告该短程设置的观测结果。若追问干净精度，说明最佳轮与末十轮均值方向不同，E 的最佳轮干净精度最高，因此没有稳定干净代价或全面最优结论。A10 是隐藏第 21 页，只在问答时跳转，不计入主讲正文。

### A11 中文答辩提示

老师问 ECE 时，解释“模型说自己有多大把握，与这一置信度区间里的真实正确率是否一致”。ECE15 使用分类 MSP，覆盖全部预测，15 个等宽箱的误差按样本数加权；不能把 SIRC 风险当作分类概率，也不能说是仅对保留的 90% 测 ECE。先每条件、每种子算，再等权平均；五种子 SD 是波动描述，不等于显著性。

老师问重测与旧报告有何关系时，说明这次重载原冻结主实验模型，保存逐图 logits、范数和分箱记录，使用原门控；没有重新训练或选择模型。旧前向与新的特征提取／批次路径会有微小浮点差异，完整差值保留在独立结果中，不能概括为“所有原始字节都相同”。原验证集条件已经曝光，本次是重放复核，不能称为新盲测。A10 的单种子 40 轮结果和 A11 的正式五种子模型结果属于不同实验。

## Evidence and regeneration

- 损失与论文范围：[SURE 原论文](../references/2403.00543v1.pdf) §3.1、公式 (1)–(5)、附录 A 及 §4.1／§4.4；[原版实现](../../src/sure_training.py)、[APR 实现](../../src/round27_training.py)。本次核对五种子实际 `config.json`：`mixup_weight=0.5`、`crl_weight=0.5`、`apr_fraction=0.5`、`mixup_beta=10.0`。只补充说明，未训练或新增模型评测。
- 第 3、5 页的分支和损失分别对应 [SURE 的 sure_loss](../../src/sure_training.py) 与 [APR 的 sure_apr_loss 和 _hybrid_aux_loss](../../src/round27_training.py)。示例按完整辅助批次 128 张展开，CE 是干净样本交叉熵，CRL 根据历史正确率约束干净样本的置信度排序。
- 论文与方法归属：[Li 等的 SURE（CVPR 2024）](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_SURE_SUrvey_REcipes_for_building_reliable_and_robust_deep_networks_CVPR_2024_paper.pdf)、[Chen 等的 APR（ICCV 2021）](https://openaccess.thecvf.com/content/ICCV2021/papers/Chen_Amplitude-Phase_Recombination_Rethinking_Robustness_of_Convolutional_Neural_Networks_in_Frequency_ICCV_2021_paper.pdf)、[Xu 等的 FACT（CVPR 2021）](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.pdf)。A3 区分论文思路与本项目验证。
- 主结果与区间：[Historical summary](../experiments/round27/evidence/phase2-summary.json) · [Confirmatory summary](../experiments/round27/evidence/phase2-blind-summary.json)。条件均值胜负与配对统计区间是不同证据。
- 效率：[Timing summary](../experiments/round27/evidence/phase2-timing-summary.json)。与 SURE 的延迟差区间跨零，不能据此声称统计等价。
- 案例：读取本地 `outputs/experiments/round27/runs/main-remeasurement-20261213-full/predictions/seed-142/{sure,apr}-gaussian_noise-3.npz`，在 10,000 张图内按 MSP 降序排列，前 9,000 张接受。#50089 两个排名为 3,971 和 1,616，#50028 为 5,740 和 9,770。
- 第 5 页和 A3 使用 CIFAR-10 示意图 #50089 和 #50003。按[训练公式](../../src/round27_mechanisms.py)逐 RGB 通道做正交归一化二维傅里叶变换，线性组合 30% 卡车与 70% 飞机的幅度，乘以卡车单位相位后逆变换并裁剪到 [0, 1]。幅度图仅为便于观察才做中心化和对数映射，相位图显示红色通道角度。图像只用于说明，未参与训练。
- 第 4 页展示 truck #50089、与 airplane #50003 的 50/50 RegMixup 示意及对应 Gaussian Noise 3 图。干净／噪声 PNG 与数据逐像素一致；RegMixup 用实际像素混合公式生成、仅为变换示意，未用于训练。实际训练的 lambda 来自 Beta(10,10)，并保留干净图分支；图示差别不单独证明噪声弱点的原因。用 `python -B -m scripts.extract_presentation_noise_example` 重建图片。
- 当前版本以 [PowerPoint](deliverables/presentation-final.pptx) 为源文件，使用 [PowerPoint 导出脚本](../../scripts/render_presentation_native.py) 和 `--slides 22` 保留隐藏页。旧构建脚本和附录校验记录对应先前版本。

- A8：[Round 29 结果](../experiments/round29/cifar10n-results.md)与[独立复核](../experiments/round29/evidence/cifar10n-independent-audit.json)。六模型均已冻结后测试，均值与样本标准差按两种子计算，配对 t 区间跨零；Animal 尚未完成。使用 [附录构建器](../../scripts/append_cifar10n_course_results.py) 对原生 PPT 导入工作区追加，命令见复现清单。

- CIFAR-10-C 数据说明：第 2 页为主讲概览，第 8 页为两组真实标签／预测案例，A9 为全部 8 类及强度对照。图片从官方落盘数组按原索引提取，未重新生成扰动；[像素与案例证据](data/cifar10c-overview-evidence.json)记录来源哈希。使用 [原生编辑构建器](../../scripts/add_cifar10c_presentation_overview.py) 复现，未训练或新增模型评测。

- A10：[APR 六组实验结果](../experiments/round27/apr-ablation-results.md)、[冻结指标](../experiments/round27/evidence/apr-ablation-metrics.csv)、[协议](../experiments/round27/evidence/apr-ablation-protocol.json)及[独立权重／logits 复核](../experiments/round27/evidence/apr-ablation-final-artifact-audit.json)。风险分母为 `ceil(0.9 × 3,901) = 3,511`，表格以百分比展示，差值以 pp 展示。用[附录构建器](../../scripts/append_apr_ablation_presentation.py)读取冻结证据追加原生表格；[交付复核](data/apr-ablation-appendix-verification.json)记录原 20 页 XML／备注及渲染一致性。本次课件编辑未重训或运行模型评测。

- A11：[主实验关键指标重测](../experiments/round27/main-remeasurement-results.md) · [750 行指标](../experiments/round27/evidence/main-remeasurement-metrics.csv) · [11,250 行 ECE 分箱](../experiments/round27/evidence/main-remeasurement-ece-bins.csv) · [独立审计](../experiments/round27/evidence/main-remeasurement-audit.json)。[评测入口](../../scripts/remeasure_round27.py)重放原冻结权重；[课件构建器](../../scripts/append_main_metrics_presentation.py)仅读取通过审计的结果。[交付复核](data/main-metrics-appendix-verification.json)记录 A11 及前 21 页一致性。此次新增原模型评测重放，未训练或重新计时。
