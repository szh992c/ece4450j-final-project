# Selective Image Classification under Corruption

ECE4450J Introduction to Machine Learning, Track B3  /  Group 2  /  December 15, 2026

Duo Lin (524370910195) and Ziheng Shao (524370910255)

## Abstract

If a classifier must answer on 90% of images, how often will those answers be wrong under corruption? We adapted SURE, a training recipe for reliable classification, by generating half its auxiliary examples with amplitude-phase recombination (APR) and kept maximum softmax probability as the confidence score. Across five paired seeds and 12 new CIFAR-10-C conditions, the error rate among accepted predictions fell from 17.33% for SURE to 15.12% for SURE + APR. This amounts to about 199 fewer errors per 9,000 accepted answers. The reduction appeared in 10 of the 12 conditions. Clean accuracy fell by 0.17 percentage points. Inference still required one ResNet-18 forward pass. The largest gains came under shot noise, but even the improved model made more errors than correct predictions among accepted images at the highest shot-noise level.

## 1. Problem and data

A classifier can mislabel a noisy truck as a frog and still rank that answer highly enough to accept it. We study two decisions made from a single 32 × 32 RGB image at inference time. The classifier predicts one of ten classes and assigns a confidence score. A review system can defer the least confident predictions. When review capacity is limited, the errors left among accepted answers matter most.

**Training data.** We used the public CIFAR-10 release [1] and CIFAR-10-C [2], [3] for this course study. The latter is distributed under CC BY 4.0. We grouped exact and perceptual near-duplicates before splitting the 50,000 training images. Groups touching old external sources or crossing class labels were excluded. Keeping linked images together reduces the chance that validation rewards memorization of a nearly identical training example.

Table 1. Allocation of the original CIFAR-10 training pool.

| Partition | Images | Role in the main comparison |
| --- | --- | --- |
| Clean training | 38,992 | Fit weights and generate auxiliary images |
| Clean validation | 3,901 | Choose the earliest checkpoint at peak validation accuracy |
| Reserved | 5,847 | Leave the 2,926 fit and 2,921 holdout images unused |
| Excluded | 1,260 | Remove groups touching old external sources or crossing classes |

**Exploratory analysis.** After grouping, class counts ranged from 3,734 to 3,978 in training and from 374 to 398 in validation. The two ID lists had no overlap. The test set contained 1,000 examples per class. This balance lets us compare severity levels without a shift in class frequencies.

We applied random crops and horizontal flips during training and scaled inputs to [-1, 1]. Evaluation used fixed views. The original test labels let us measure errors under controlled visual changes. They cannot tell us how often a particular corruption occurs in deployment.

<!-- pagebreak -->

## 2. Development and New test sets

CIFAR-10-C changes the appearance of the same 10,000 labeled CIFAR-10 test images. We used two disjoint sets of corruption types, each evaluated at severity levels 1, 3 and 5. The clean test images provide a separate reference. An image can appear in every condition with the same label, so the 24 conditions measure responses to different transformations of a common image population.

Table 2. Test conditions and their roles. Each row covers four types and 12 conditions.

| Set | Corruption types | Use |
| --- | --- | --- |
| Development | Gaussian noise, motion blur, fog, JPEG compression | Diagnose SURE failures and decide whether to extend the two-seed study |
| New | Shot noise, defocus blur, frost, elastic transform | Evaluate frozen models once on previously unseen corruption types |

**What was held out?** Development results informed the choice of augmentation and the decision to expand training. They are exploratory. We fixed checkpoints and scoring rules before first evaluating New, with no retraining on those results. Later verification reused the saved models. The holdout concerns corruption types. The underlying image identities are shared, and the Development results cannot support a claim that the entire project was independent of CIFAR-10-C.

Table 3. One truck under four New corruptions at level 3. The class label stays fixed.

| Shot noise | Defocus blur | Frost | Elastic transform |
| --- | --- | --- | --- |
| ![Shot](assets/cifar10c-overview-shot_noise-3-id50089.png) | ![Blur](assets/cifar10c-overview-defocus_blur-3-id50089.png) | ![Frost](assets/cifar10c-overview-frost-3-id50089.png) | ![Elastic](assets/cifar10c-overview-elastic_transform-3-id50089.png) |

## Metrics and aggregation

Maximum softmax probability (MSP) [4] ranks predictions from most to least confident. Risk@90 counts mistakes among the top 9,000 of 10,000 predictions and divides by 9,000. This fixes review capacity across methods. We also report the area under the risk-coverage curve (AURC, lower is better), error AUROC with mistakes as positives and 1 - MSP as the score, and top-1 accuracy. ECE15 averages the absolute gap between accuracy and confidence across 15 confidence bins, weighted by bin frequency. Accuracy and calibration use all predictions.

We computed each metric separately by seed and condition, then averaged with equal weights. Each set contributes 5 × 12 × 10,000 prediction events per method. Repeated views and seeds do not create 600,000 independent images.

<!-- pagebreak -->

## 3. Baselines and the training change

**Standard ResNet-18 and ensemble.** Our course baseline uses a CIFAR-adapted ResNet-18 [5] and MSP. The three-member deep ensemble [6] averages class probabilities before taking the largest value. It tests whether extra forward passes improve reliability. Our proposal focused on this comparison. The ensemble improved on the standard classifier but tripled the number of passes. That cost motivated a second question. Could training alone improve reliability at the original inference budget?

**Diagnosing SURE.** SURE [7] adds a cosine classifier, a correctness-ranking loss (CRL) and RegMixup auxiliary training. Our reproduction also uses sharpness-aware minimization and stochastic weight averaging. The ranking loss encourages confidence to reflect past correctness. RegMixup blends both the pixels and the labels of two examples.

Table 4. Exploratory results on Development. Risk@90 is the five-seed mean percentage of accepted answers that were wrong.

| Condition | Standard ResNet-18 | Ensemble | SURE |
| --- | --- | --- | --- |
| Motion blur, level 5 | 31.19% | 28.93% | 20.47% |
| Gaussian noise, level 3 | 59.78% | 58.90% | 61.13% |

SURE performed well under severe motion blur but lost its advantage under Gaussian noise. On the latter condition, top-1 accuracy also fell from 38.42% for standard ResNet-18 to 36.63% for SURE. We therefore tested an augmentation that changes image appearance while preserving the source label.

## How SURE + APR works

We adapted amplitude-phase recombination [8]. For each selected source image, we draw a partner from a shuffled clean batch. We convert pixels to [0, 1] and apply a two-dimensional Fourier transform to each RGB channel. A single weight α drawn uniformly from [0, 1] is shared across the three channels of one image.

**Mixed amplitude** = (1 - α) × source amplitude + α × partner amplitude.

We recover the phase factor as source spectrum / (source amplitude + 1e-8) and multiply it by the mixed amplitude. We invert the transform, clip pixels to [0, 1], restore the training normalization and keep the source label. Preserving phase tends to retain spatial structure. An aggressive amplitude change can still make an image hard to recognize.

**Why APR can help.** Amplitude-phase recombination [8] starts from the observation that convolutional networks can rely heavily on the Fourier amplitude spectrum, which is easily altered by corruption, whereas the phase spectrum carries spatial structure and template-like information. APR keeps the source phase and label fixed and replaces or mixes only the amplitude with another clean image. If the model learns to use phase-bearing structure instead of amplitude-specific cues, its predictions should be less sensitive to amplitude perturbations. We tested this implication post-hoc using frozen checkpoints on the 3,901 clean validation images, without additional training or test access. Across the five paired seeds, SURE and SURE + APR had almost equal clean accuracy (96.04% vs 96.00%). Replacing the amplitude with a partner image's amplitude reduced accuracy to 40.88% for SURE and 63.16% for SURE + APR; the clean-to-view gap was 55.16 vs 32.84 percentage points, and it was smaller for SURE + APR in 5/5 seeds. Equal amplitude mixing reduced accuracy to 87.87% vs 91.80% (gaps of 8.16 vs 4.20 points; 5/5 seeds). Swapping phase instead reduced accuracy to 21.73% for SURE and 14.29% for SURE + APR, widening the gap by 7.40 points in 5/5 seeds. These results support the intended mechanism: APR reduces reliance on amplitude and makes the representation more sensitive to phase. They are diagnostic evidence on clean validation, not a causal proof or a new held-out test.

Table 5. Loss weights. Each term is a mean over its own examples.

| Training term | SURE | SURE + APR |
| --- | --- | --- |
| Clean cross-entropy | 1.00 × 128-image mean | 1.00 × 128-image mean |
| Clean CRL | 0.50 × 128-image mean | 0.50 × 128-image mean |
| RegMixup | 0.50 × 128-image mean | 0.25 × 64-image mean |
| APR | None | 0.25 × 64-image mean |

## 4. Experiment 1. Does APR reduce risk on new corruptions?

**Controlled comparison.** We changed the composition of the 128 auxiliary examples. The 128 clean examples, total auxiliary weight of 0.5, backbone, optimization schedule and MSP scoring stayed fixed between SURE and SURE + APR. The five paired seeds were 142, 242, 342, 442 and 542. We matched initial weights for paired runs and trained for 200 epochs. APR runs only during training. The standard model and ensemble provide practical baselines with different training recipes.

Table 6. Clean CIFAR-10 test results. All metrics are five-seed means.

| Method | Accuracy | Error AUROC | ECE15 | AURC | Risk@90 |
| --- | --- | --- | --- | --- | --- |
| Standard ResNet-18 | 94.728% | 0.92743 | 3.036% | 0.00658 | 1.718% |
| Ensemble (3 passes) | 95.548% | 0.94310 | 1.051% | 0.00395 | 1.207% |
| SURE | 95.800% | 0.94942 | 0.936% | 0.00330 | 1.013% |
| SURE + APR | 95.634% | 0.95079 | 0.827% | 0.00340 | 1.040% |

Table 7. Development results. Each of the 12 conditions receives equal weight.

| Method | Accuracy | Error AUROC | ECE15 | AURC | Risk@90 |
| --- | --- | --- | --- | --- | --- |
| Standard ResNet-18 | 72.625% | 0.82174 | 18.767% | 0.14403 | 23.589% |
| Ensemble (3 passes) | 74.165% | 0.83328 | 12.518% | 0.13140 | 22.023% |
| SURE | 75.813% | 0.86205 | 8.128% | 0.11577 | 20.169% |
| SURE + APR | 79.344% | 0.87671 | 6.725% | 0.08291 | 16.475% |

Table 8. New results from the first evaluation after freezing the models.

| Method | Accuracy | Error AUROC | ECE15 | AURC | Risk@90 |
| --- | --- | --- | --- | --- | --- |
| Standard ResNet-18 | 74.736% | 0.83607 | 16.581% | 0.12258 | 21.307% |
| Ensemble (3 passes) | 76.275% | 0.84757 | 10.398% | 0.11069 | 19.820% |
| SURE | 78.388% | 0.87898 | 6.333% | 0.08856 | 17.328% |
| SURE + APR | 80.511% | 0.88766 | 5.713% | 0.06913 | 15.119% |

**Effect size.** Relative to SURE, APR lowered Risk@90 by 3.6941 percentage points on Development and 2.2091 points on New. The corresponding 95% intervals for the reduction were [3.5688, 3.8155] and [2.0877, 2.3211] points. On New, 0.022091 × 9,000 gives approximately 199 fewer errors per condition and seed on average. The reduction relative to standard ResNet-18 was 6.19 points.

We used 2,000 paired bootstrap draws of image groups (seed 20261205). The intervals describe image sampling uncertainty conditional on the evaluated models and corruption types. They do not quantify variation across future training runs or other corruption families.

## 5. Which conditions account for the gain?

Table 9. New accuracy (%) by severity. Each cell shows SURE / SURE + APR.

| Corruption | Level 1 | Level 3 | Level 5 |
| --- | --- | --- | --- |
| Shot noise | 87.06 / 89.98 | 53.33 / 61.65 | 32.63 / 40.37 |
| Defocus blur | 95.70 / 95.52 | 91.87 / 92.37 | 66.40 / 71.67 |
| Frost | 92.68 / 93.02 | 83.42 / 83.70 | 75.25 / 74.48 |
| Elastic transform | 92.40 / 92.45 | 89.55 / 90.26 | 80.37 / 80.67 |

Table 10. New Risk@90 (%) by severity in the same order. Lower is better.

| Corruption | Level 1 | Level 3 | Level 5 |
| --- | --- | --- | --- |
| Shot noise | 7.79 / 5.16 | 42.85 / 33.98 | 65.11 / 56.83 |
| Defocus blur | 1.02 / 1.08 | 3.66 / 3.21 | 29.42 / 23.85 |
| Frost | 3.09 / 2.75 | 11.46 / 11.06 | 19.67 / 20.46 |
| Elastic transform | 3.26 / 3.25 | 5.68 / 5.16 | 14.92 / 14.64 |

APR reduced Risk@90 in 10 of 12 New conditions against SURE and all 12 against standard ResNet-18. At shot noise level 3, the reduction reached 8.87 percentage points. At level 5, accepting the most confident 90% still left 56.83% of accepted predictions wrong. A fixed review budget can therefore be inadequate when noise is extreme.

The two exceptions were mild defocus blur and severe frost. At frost level 5, accuracy fell from 75.25% to 74.48% and accepted error rose from 19.67% to 20.46%. The average improvement gives little assurance to a user facing that particular shift.

Table 11. Development accuracy (%) by severity, SURE / SURE + APR.

| Corruption | Level 1 | Level 3 | Level 5 |
| --- | --- | --- | --- |
| Gaussian noise | 79.25 / 85.48 | 36.63 / 50.13 | 25.69 / 35.25 |
| Motion blur | 93.00 / 93.40 | 81.61 / 84.52 | 74.85 / 78.98 |
| Fog | 95.65 / 95.53 | 94.00 / 94.06 | 79.54 / 82.08 |
| JPEG compression | 89.29 / 90.13 | 83.16 / 84.35 | 77.07 / 78.24 |

The strongest Development accuracy change occurred under level 3 Gaussian noise, where accuracy rose by 13.50 percentage points. Motion blur improved at each severity, while mild fog showed a small decline. These results explain why we evaluated the frozen models on a second group of corruptions.

<!-- pagebreak -->

## 6. Coverage and individual errors

![Risk versus coverage on New](assets/apr-new-risk-coverage.png)

Figure 1. Mean risk on New at each coverage, computed from saved logits for five seeds and 12 conditions. Each point uses the same coverage within each condition. Dots mark 90% coverage. Lower curves indicate fewer errors among accepted answers.

At 90% coverage, SURE + APR made fewer errors than the ensemble while using one forward pass. Its lower AURC also shows that the average gain persists when we consider the full range of review budgets. AURC alone does not guarantee a gain at every cutoff.

Table 12. Two trucks under Development Gaussian noise level 3, seed 142. Rank 1 is most confident. Ranks through 9,000 are accepted.

| Test image ID | Original | Noisy | SURE | SURE + APR |
| --- | --- | --- | --- | --- |
| 50089 | ![Truck](assets/r27-noise-example-clean-id50089.png) | ![Noise](assets/r27-noise-example-gaussian-noise-3-id50089.png) | Frog, rank 3,971 | Truck, rank 1,616 |
| 50028 | ![Truck](assets/cifar10c-overview-clean-id50028.png) | ![Noise](assets/cifar10c-overview-gaussian_noise-3-id50028.png) | Frog, rank 5,740 | Bird, rank 9,770 |

For truck 50089, APR changed the predicted class and the accepted answer became correct. For truck 50028, both models were wrong. APR assigned the bird prediction only 31.3% confidence and moved it below the acceptance cutoff. The first case illustrates correction and the second illustrates abstention. These selected examples explain the two mechanisms but cannot establish how often each occurs.

<!-- pagebreak -->

## 7. Experiment 2. How much APR should the auxiliary batch contain?

We ran a separate validation ablation after the main experiment. We asked whether replacing all RegMixup examples would help and whether the result depended on the total auxiliary loss weight. We varied one factor at a time within a two-by-three grid. At each fixed weight, the APR share took values of 0%, 50% and 100%. At each fixed share, we compared weights of 0.5 and 1.0.

**Protocol.** Each run used seed 142, the same split, 40 epochs and MSP. We selected the earliest epoch with maximum clean validation accuracy. We then applied the same Gaussian noise realization to the 3,901 validation images (standard deviation 0.1 on the [0, 1] scale, seed 20261212). The pilot used no CIFAR-10-C test images. At 90% coverage, rounding up gave 3,511 accepted predictions. The pilot used a shorter schedule without stochastic weight averaging and did not determine the earlier 200-epoch recipe.

Table 13. Validation ablation. Errors and Risk@90 refer to Gaussian validation. Accuracy on clean validation uses all 3,901 images.

| APR share | Aux. weight | Epoch | Clean accuracy | Errors / 3,511 | Risk@90 |
| --- | --- | --- | --- | --- | --- |
| 0% | 0.5 | 40 | 89.57% | 2,806 | 79.92% |
| 50% | 0.5 | 40 | 89.31% | 1,697 | 48.33% |
| 100% | 0.5 | 36 | 89.87% | 2,156 | 61.41% |
| 0% | 1.0 | 36 | 89.85% | 2,757 | 78.52% |
| 50% | 1.0 | 36 | 90.08% | 2,274 | 64.77% |
| 100% | 1.0 | 26 | 89.00% | 2,092 | 59.58% |

**Holding the weight at 0.5.** Replacing half the auxiliary batch reduced Gaussian validation errors from 2,806 to 1,697 among the same number of accepted predictions. Replacing every example increased the count to 2,156. The partial replacement retained both label mixing and phase-preserving examples.

**Holding the APR share at 50%.** Doubling the weight raised Gaussian Risk@90 from 48.33% to 64.77%, even though clean accuracy rose from 89.31% to 90.08%. Clean accuracy alone would favor a different setting.

**Interaction and limits.** At weight 1.0, full replacement performed better than half replacement under Gaussian noise. The preferred fraction therefore depended on the loss weight in this pilot. The lowest observed risk was 48.33% at 50% APR and weight 0.5. A single seed, one noise realization and early checkpoints cannot establish an optimum for the 200-epoch study.

<!-- pagebreak -->

## 8. Experiment 3. Does the alpha sampling distribution matter?

After the presentation review, we tested whether the Uniform alpha draw itself contributed to the APR result. We held the APR share at 50%, auxiliary weight at 0.5 and seed 142, using the same 40-epoch schedule without SWA. We compared Uniform(0, 1), which reuses run B, with Truncated Normal N(0.5, 0.25²) restricted to [0, 1] and Beta(0.5, 0.5). All three have mean 0.5 but different variances and boundary mass. Each element consumed one Uniform random draw that was transformed deterministically, so training order, crops, flips and partners stayed paired. Checkpoint selection used clean validation; one fixed Gaussian validation view (standard deviation 0.1, seed 20261212) was evaluated once after selection.

Table 14. APR alpha-distribution validation pilot. Clean accuracy uses all 3,901 validation images; Gaussian errors and Risk@90 use 3,511 accepted predictions.

| Distribution | Variance | Epoch | Clean accuracy | Gaussian errors / 3,511 | Gaussian Risk@90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform(0, 1) | 0.0833 | 40 | 89.310% | 1,697 | 48.33% |
| Truncated normal | 0.0484 | 34 | 90.900% | 2,352 | 66.99% |
| Beta(0.5, 0.5) | 0.1250 | 32 | 89.336% | 1,966 | 56.00% |

**Result and interpretation.** Both alternatives raised clean accuracy relative to Uniform: 90.900% for Truncated Normal and 89.336% for Beta versus 89.310% for Uniform. They did not improve the fixed Gaussian validation view. Truncated Normal reduced Gaussian accuracy by 17.073 percentage points and increased Risk@90 by 18.656 points, from 48.334% to 66.989%. Beta reduced Gaussian accuracy by 7.075 points and increased Risk@90 by 7.662 points, to 56.00%. Among these three settings, Uniform had the lowest observed Gaussian Risk@90. Because variance and boundary mass changed together, the comparison does not isolate either factor. A possible explanation is that Truncated Normal concentrates alpha near 0.5 and keeps producing intermediate amplitude mixtures, whereas Uniform and Beta place more mass toward the boundaries; this remains a hypothesis, not a demonstrated mechanism.

**Limits.** This pilot uses one seed, the first 40 epochs, one Gaussian realization and one clean-validation selection rule. It cannot establish cross-seed significance, a 200-epoch optimum or transfer to CIFAR-10-C. For Beta, the clean-accuracy contrast changes sign from +0.026 percentage points at the selected epoch to -0.274 points for the last-ten-epoch mean, so its clean ordering is selection-sensitive. The main 200-epoch comparison remains the five-seed test of SURE versus SURE + APR; this experiment addresses only the alpha distribution within the frozen short recipe.

<!-- pagebreak -->

## 9. Inference cost and interpretation

Table 15. Inference on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Latencies use batch size 1. Throughput uses batch size 128.

| Method | Passes | Mean (ms) | p95 (ms) | Images/s | Peak (MiB) |
| --- | --- | --- | --- | --- | --- |
| Standard ResNet-18 | 1 | 2.737 | 4.057 | 7,142.7 | 431.6 |
| Ensemble | 3 | 7.058 | 10.220 | 2,256.0 | 518.6 |
| SURE | 1 | 2.935 | 4.646 | 6,989.0 | 431.6 |
| SURE + APR | 1 | 2.825 | 4.159 | 7,050.8 | 431.6 |

Each request started with CPU image tensors and ended when the CPU received the class and confidence score. Timing included data transfer, GPU normalization and float32 inference. For each method and seed we ran three repeats, each with 2,600 single-image requests and 21 batches of 128. Hardware and software affect the measured times. APR operates during training, so the two SURE variants execute the same inference steps. The small measured difference between them does not establish an architectural speedup.

## Does a different score explain the improvement?

The main comparison uses MSP throughout. In a separate check, we applied SIRC-Norm [9] to the same SURE + APR predictions. This score increases estimated risk for unusually small feature norms, using the clean validation mean and standard deviation. It leaves the predicted class unchanged.

On New, error AUROC rose from 0.88766 to 0.88937, while Risk@90 changed from 15.119% to 15.097%. The paired difference was -0.0220 percentage points with a 95% interval of [-0.0522, +0.0024]. This interval includes zero. The larger improvement over SURE already appears with MSP, so we attribute that comparison to the training change.

## Limitations and conclusion

SURE + APR reduced errors among accepted answers on 10 of 12 New conditions while preserving single-pass inference. Clean accuracy declined from 95.800% to 95.634%. We tested one backbone, eight synthetic corruption types and a shared set of test originals. Development informed the method, and New measures transfer to four more corruption types within the same benchmark.

The alpha-distribution pilot also did not find a better distribution than Uniform under its fixed short protocol; its result is descriptive and did not change the main estimator or recipe.

Our evaluation ranks an entire condition before setting the cutoff. A deployed classifier may receive an unknown mixture of corruptions one image at a time. Before relying on abstention, a user would need to choose a cutoff on independent validation data, measure both coverage and risk on the intended mixture, and plan how deferred images will be handled.

<!-- pagebreak -->

## 10. Reproducibility and contributions

**Environment and data.** The repository README, REPRODUCE.md, requirements.txt and docs/course/reproduction-checklist.md give the Python 3.11 environment, PyTorch setup, dataset locations and execution order. The original runs require the saved split identifiers and matched initial weights. Check saved results with `python -B -m scripts.verify_course_submission --report-only`. The reproduction guide links to CIFAR-10, CIFAR-10-C and the Round 29 CIFAR-10N download command. References [3] and [10] identify the additional data. The separate label-noise study in Appendix A uses a different training protocol and is excluded from all main comparisons.

**Reproduction order.** Prepare the clean split and baseline checkpoints, then run the paired SURE and APR recipes. Select checkpoints using clean validation. Evaluate Development and the frozen New comparison separately. A rerun of previously exposed conditions is a replication. Run the six-cell validation ablation, the alpha-distribution pilot and the frozen-checkpoint mechanism diagnostic separately using the commands in scripts/rounds/round27/README.md and REPRODUCE.md.

Table 16. Evidence under docs/experiments/round27/evidence/. The code uses the names r16_msp, r16_ensemble, r16_sure and sure_apr_msp for the four primary methods.

| Report item | Saved evidence |
| --- | --- |
| Clean and Development | phase2-metrics.csv and phase2-summary.json |
| New and paired intervals | phase2-blind-metrics.csv and phase2-blind-summary.json |
| Validation ablation | apr-ablation-protocol.json and apr-ablation-metrics.csv |
| APR mechanism diagnostic | apr-mechanism-diagnostic.json and apr-mechanism-diagnostic.csv |
| Alpha-distribution pilot | apr-alpha-distribution-audit.json, apr-alpha-distribution-metrics.csv and apr-alpha-distribution-contrasts.csv |
| GPU timing | phase2-timing-summary.json |

For Figure 1, run `python scripts/plot_apr_new_coverage.py` after generating the saved logits with scripts/remeasure_round27.py. The plotting script checks each of the 240 method, seed and New condition combinations against its original Risk@90 before averaging the curves. The large prediction files are local run outputs.

## Individual contributions

Table 17. Primary responsibilities and corresponding work in this report.

| Team member | Responsibilities | Evidence |
| --- | --- | --- |
| Duo Lin | Literature review, data splitting, baseline reproduction and method design | Split in Table 1, baseline diagnosis and APR objective in Tables 4 and 5 |
| Ziheng Shao | Experimental design and ablation study | Paired comparison in Section 4, six-setting validation study in Section 7 and alpha-distribution pilot in Section 8 |

**AI use.** OpenAI Codex and Antigravity assisted with code, debugging, figures and drafting. Codex also assisted with this revision, including comparison against the presentation, recalculation from saved outputs, reference formatting, the frozen-checkpoint mechanism diagnostic and the implementation and analysis of the alpha-distribution pilot. The accompanying AI-use statement describes the team's earlier checks and this revision; member confirmation of the latest revision remains pending. The contribution record identifies supporting artifacts for each member.

## References

[1] A. Krizhevsky, "Learning multiple layers of features from tiny images," University of Toronto, Toronto, Canada, Tech. Rep., 2009. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf

[2] D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in Proc. Int. Conf. Learning Representations (ICLR), 2019. https://arxiv.org/abs/1903.12261

[3] D. Hendrycks, "CIFAR-10-C and CIFAR-10-P," Zenodo, 2019, dataset, doi: 10.5281/zenodo.2535967. https://doi.org/10.5281/zenodo.2535967

[4] D. Hendrycks and K. Gimpel, "A baseline for detecting misclassified and out-of-distribution examples in neural networks," in Proc. Int. Conf. Learning Representations (ICLR), 2017. https://arxiv.org/abs/1610.02136

[5] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778. https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html

[6] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," in Advances in Neural Information Processing Systems, vol. 30, Curran Associates, 2017. https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html

[7] Y. Li, Y. Chen, X. Yu, D. Chen, and X. Shen, "SURE: SUrvey REcipes for building reliable and robust deep networks," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2024, pp. 17500-17510. https://openaccess.thecvf.com/content/CVPR2024/html/Li_SURE_SUrvey_REcipes_for_building_reliable_and_robust_deep_networks_CVPR_2024_paper.html

[8] G. Chen, P. Peng, L. Ma, J. Li, L. Du, and Y. Tian, "Amplitude-phase recombination: Rethinking robustness of convolutional neural networks in frequency domain," in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2021, pp. 458-467. https://openaccess.thecvf.com/content/ICCV2021/html/Chen_Amplitude-Phase_Recombination_Rethinking_Robustness_of_Convolutional_Neural_Networks_in_Frequency_ICCV_2021_paper.html

[9] G. Xia and C.-S. Bouganis, "Augmenting softmax information for selective classification with out-of-distribution data," in Proc. Asian Conf. Computer Vision (ACCV), 2022, pp. 1995-2012. https://openaccess.thecvf.com/content/ACCV2022/html/Xia_Augmenting_Softmax_Information_for_Selective_Classification_with_Out-of-Distribution_Data_ACCV_2022_paper.html

[10] UCSC REAL, "Human annotated noisy labels for CIFAR-10 and CIFAR-100," GitHub repository, accessed Dec. 15, 2026. https://github.com/UCSC-REAL/cifar-10-100n

<!-- pagebreak -->

## Appendix A. CIFAR-10N Worst label-noise extension (Round 29)

This separately retrained extension asks whether SURE + APR improves classification when training labels contain real human errors. CIFAR-10N changes training labels; CIFAR-10-C changes test images. These results extend the main clean-training study under a different, fixed recipe.

**Data and selection.** Official CIFAR-10N `worse_label` labels [10] were bound by original image index; `clean_label` matched the original CIFAR-10 labels item by item. The existing group-isolated split retained 38,992 Train and 3,901 Validation images. Training, CRL correctness history and checkpoint selection used noisy labels. Clean training labels were used only for alignment and noise-rate audits. The full training pool contains 20,104 incorrect labels out of 50,000 (40.208%); retained Train and Validation contain 15,719 and 1,529, respectively. Each run selected the earliest checkpoint with the highest noisy-validation accuracy. All six models were frozen before testing on the official 10,000 clean CIFAR-10 test images.

**Matched training.** CE, SURE and SURE + APR used randomly initialized CIFAR ResNet-18, seeds 142/242, batch 128 and 200 epochs, with paired backbone initialization and sample order. SGD used learning rate 0.1, momentum 0.9 and weight decay 5e-4. SURE variants retained Cosine(8), Beta(10,10) RegMixup, CRL, SAM (rho=0.05) and SWA from epoch 121 (learning rate 0.05). The noisy-label objective was `CE + 1.0 Auxiliary + 0.2 CRL`, distinct from the main study's 0.5/0.5 weights. SURE + APR replaced half the auxiliary batch: `Auxiliary = 0.5 RegMixup + 0.5 APR` for an even batch. APR inherited the phase-source noisy label; augmentation and sample shuffling used independent random streams. CIFAR crop/flip and [-1,1] normalization were retained; APR operated in denormalized [0,1] pixels. Both SURE variants retained four training forwards per step. Test inference used normalization and one forward, with no APR or test-time augmentation. SIRC-Norm does not change class predictions and was not a separate accuracy comparison.

Table A1. Official clean-test Top-1 accuracy after noisy-label training; sample SD uses ddof=1 across two seeds.

| Method | Seed 142 (%) | Seed 242 (%) | Mean (%) | Sample SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| CE | 76.21 | 77.02 | 76.615 | 0.573 |
| SURE | 82.22 | 82.06 | 82.140 | 0.113 |
| SURE + APR | 84.40 | 83.92 | 84.160 | 0.339 |

**Paired comparison and limits.** SURE + APR minus SURE was +2.18 and +1.86 percentage points for seeds 142 and 242, respectively: mean +2.02 pp, sample SD 0.226 pp. The paired t 95% interval is [-0.013, +4.053] pp (n=2, df=1). Both observed differences are positive, but the interval crosses zero; evidence is insufficient for a statistically established improvement. This is an exploratory, single-dataset method comparison. Without a matched clean-label training control, it does not quantify the loss caused by label noise, establish cross-dataset generalization, or infer Gaussian corruption robustness. Test results were not used to reselect checkpoints or change this batch's recipe or seeds.

<!-- pagebreak -->

## Appendix A (continued). Verification and training records

Table A2. Selected checkpoints and recorded training costs. Test denominators are 10,000 per model.

| Method | Seed | Correct | Best epoch | Epoch time (h) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CE | 142 | 7621 | 78 | 0.628 | 0.759 |
| CE | 242 | 7702 | 85 | 0.675 | 0.758 |
| SURE | 142 | 8222 | 136 | 4.829 | 1.407 |
| SURE | 242 | 8206 | 185 | 3.319 | 1.531 |
| SURE + APR | 142 | 8440 | 161 | 2.783 | 1.526 |
| SURE + APR | 242 | 8392 | 146 | 2.764 | 1.526 |

Epoch time sums training, validation, SWA batch-normalization updates and other recorded work within epochs; checkpoint writing outside epochs may be excluded. Runs span the original and optimized execution paths, so these records do not support a method-speed comparison. Memory is PyTorch peak allocated memory, not whole-device usage.

![Round 29 training loss and noisy-validation accuracy](../experiments/round29/evidence/cifar10n-training-curves.png)

Figure A1. All six 200-epoch training trajectories; Validation uses the original noisy labels. Checkpoints were selected using Validation, not these test results.

**Verification and evidence.** All six selected checkpoints replayed their recorded validation accuracy and loss exactly. Official test pixels and labels matched item by item. Independent CSV recomputation verified 60,000 prediction records, each class's 1,000-image denominator, confusion matrices, accuracy and paired statistics; 27 evaluation-artifact hashes were checked. These checks establish consistency with the saved artifacts, not a generalization guarantee.

The submitted package contains [results and checkpoint/configuration/prediction hashes](../experiments/round29/evidence/cifar10n-test-results.json), [independent audit](../experiments/round29/evidence/cifar10n-independent-audit.json), [per-class accuracy](../experiments/round29/evidence/cifar10n-per-class.csv), [confusion matrices](../experiments/round29/evidence/cifar10n-confusion-matrices.json) and the [single-dataset protocol amendment](../experiments/round29/dataset-evaluation-amendment.md). Per-image predictions remain in the local run directory `outputs/experiments/round29/run-v5-speed/evaluation/cifar10n-six-models/` and are omitted from the source package; run and audit commands are in `scripts/rounds/round29/README.md`.
