# Selective Image Classification under Corruption

ECE4450J Introduction to Machine Learning, Track B3. December 7, 2026.

Duo Lin (524370910195) and Ziheng Shao (524370910255)

## Abstract

Can an image classifier recognize unreliable predictions under corruption without running an ensemble? A fixed-answer study found that three-member ensemble scores helped most when members disagreed. We then adapted a single-model SURE baseline using clean-image amplitude mixing (Clean-APR) and a feature-norm risk score (SIRC-Norm). Over five matched seeds on a 12-condition historical CIFAR-10-C diagnostic benchmark, the combined method reached 79.344% mean accuracy, 0.87881 error AUROC and 16.460% risk@90 (5.5628 percentage points below the three-member ensemble, 95% CI [-5.7343, -5.3931]). To verify generalization without test-set tuning, we ran a single-shot confirmatory evaluation with frozen weights and clean-validation gates on 12 previously unseen CIFAR-10-C conditions: accuracy reached 80.511%, error AUROC 0.88937 and risk@90 15.097%, improving by 2.2311 points over original SURE ([-2.3451, -2.1083]) and 4.7230 points over the ensemble ([-4.8759, -4.5653]). Mean end-to-end batch-1 GPU latency was 2.912 ms versus 7.058 ms. Clean-APR drove most of the risk reduction, while SIRC-Norm improved error ranking with one backbone pass.

## 1. Problem, data and exploratory analysis

The input is a 32-by-32 RGB image. At inference, a CIFAR-adapted ResNet-18 [10] predicts one of ten classes and assigns a risk score that can support abstention. Error detection treats an incorrect top-1 prediction as the positive class. Our primary selective-risk metric is risk at 90% coverage (risk@90, the error fraction among the 90% lowest-risk predictions), paired with error-detection AUROC and AURC to evaluate ranking across all coverages, top-1 accuracy and 15-bin ECE for base classification and calibration, and end-to-end GPU batch-1 latency to enforce the 1x vs 3x inference cost contract. Coverage is imposed within each test condition for comparison. A deployed system would need to validate its operating threshold separately.

CIFAR-10 [1] supplies the training labels and 10,000 clean test images. CIFAR-10-C [2] applies corruptions to those test originals while keeping their labels. We study Gaussian noise, motion blur, fog and JPEG compression at severities 1, 3 and 5. Each condition has 10,000 views. The five-seed comparison therefore includes 50,000 clean and 600,000 corrupted prediction events per method, with repeated views of the same originals. Inputs are scaled to [-1, 1]. Training uses random cropping and horizontal flipping. Evaluation uses the fixed image views. We compute metrics per condition and seed before equally weighting the 12 corruption conditions.

The original B3 study stratified the 50,000 CIFAR-10 training originals into classifier training (40,000), reliability training (6,000) and validation (4,000). The latter two sets contain 600 and 400 originals per class, respectively. The frozen classifier nevertheless made only 296/6,000 and 180/4,000 errors, so the error label is imbalanced even with balanced classes. On the reliability-training split, Spearman correlations were about -0.9998 between maximum softmax probability (MSP) and entropy and 0.9578 between MSP and the top-two margin. These correlations motivated testing complementary signals and reporting error AUROC alongside accuracy and calibration.

The later five-seed comparison used the Round 16 split with 38,992 clean training images and 3,901 clean validation images. Perceptual near-duplicate grouping constrained the split, and excluded groups stayed outside both partitions. Train and validation identifiers and starting weights were bound by SHA-256. Training inputs were derived from clean originals, checkpoint selection used accuracy on clean validation, and SIRC-Norm parameters used clean validation features. Because the 12 conditions above (Gaussian noise, motion blur, fog and JPEG compression) informed the noise diagnosis and the staged decision to expand Clean-APR after the two-seed comparison, we treat them as a Historical Diagnostic Benchmark. We then added a Confirmatory Single-Shot Evaluation on four previously undownloaded and unexamined CIFAR-10-C corruptions (shot noise, defocus blur, frost and elastic transform at severities 1, 3 and 5; 12 blind conditions) using the already frozen checkpoints and clean-validation gates with zero retraining or tuning.

<!-- pagebreak -->

## 2. Experiment 1. Does ensemble scoring detect errors on fixed answers?

Three independently trained ResNet-18 members (seeds 42, 43 and 44) used the original B3 data split and 200 epochs per member. Standard single-model confidence is the highest predicted class probability [3]. A deep ensemble averages the three predictive distributions [4]. To isolate scoring, we fixed the answers and error labels to those of seed 42 and averaged the three members' probabilities for each of its chosen classes. The full ensemble could also change the predicted class.

Table 1. Original B3 comparison, averaged over 12 corruption conditions.

| Method | Accuracy | Error AUROC | ECE | Risk@90 |
| --- | --- | --- | --- | --- |
| Single-model MSP | 72.3792% | 0.82395 | 18.6442% | 23.8611% |
| Fixed answer, ensemble score | 72.3792% | 0.84774 | 11.9290% | 23.1435% |
| Full three-member ensemble | 73.4475% | 0.83328 | 13.0374% | 22.8222% |

At equal coverage, fixed-answer scoring reduced risk by 0.7225 percentage points (95% class-stratified paired bootstrap interval [-0.8241, -0.6203], 2,000 draws). Among seed 42's 10,702 wrong predictions with MSP at least 0.95, it newly rejected 583 and newly accepted seven. The full ensemble corrected 4,091 errors and introduced 2,809 new ones. Rotating the principal model across all three seeds, ensemble scoring rejected 1,644 of 11,646 high-confidence error events with member disagreement (14.12%) and 84 of 22,792 where all three agreed on the wrong class (0.37%). This explains why an additional confidence signal is worth testing even with an ensemble.

![Risk-coverage curves for the original B3 models](assets/ensemble-risk-coverage.png)

Figure 1. Original B3 risk-coverage curves for clean CIFAR-10 and Gaussian noise severity 3. A lower curve indicates fewer accepted errors at the same coverage. The reliability-model baselines RM-Clean and RM-Augmented are shown for context.

<!-- pagebreak -->

## 3. Experiment 2. Can a clean-trained, single-pass model reduce selective risk?

The November 17 proposal planned a single-model confidence baseline and an ensemble comparison. The fixed-answer study established the ensemble's scoring benefit and its difficulty with shared errors. We then examined SURE [5], a single-model literature baseline. Our Round 16 reproduction uses cross-entropy, RegMixup, a correctness-ranking loss (CRL), sharpness-aware minimization (SAM, radius 0.05) and stochastic weight averaging (SWA). It reached 74.854% accuracy on motion blur severity 5 versus 66.992% for the ensemble. On Gaussian noise severity 3, SURE achieved 36.630%, below both MSP (38.422%) and the ensemble (39.336%). This contrast motivated a frequency-domain intervention. The cosine classifier normalizes the pooled feature vector, which also motivated testing its pre-head norm as a separate error signal.

**Clean-APR.** Inspired by amplitude-phase recombination [6], we replace half of SURE's auxiliary RegMixup batch with amplitude-mixed views. For each replaced image, we retain its phase and label, interpolate its Fourier amplitude with a clean training partner's amplitude using a uniform mixing weight, then invert the transform. The auxiliary batch size and number of forward calls stay fixed.

**SIRC-Norm.** Following SIRC [7], we obtain the logits and pooled feature vector from the same forward pass. For feature norm s, the risk score is max(1 - MSP, 10 to the power of -12) multiplied by 1 + exp(clip(-a(s - b), -30, 30)). The clean validation norm mean and standard deviation set a = 1/std and b = mean - std. Scoring changes the ordering used for abstention. Class predictions and the original softmax probabilities are preserved.

**Controls.** We compare Clean-APR with MSP scoring against SURE to measure the augmentation change. We then compare SIRC-Norm with MSP on the same Clean-APR checkpoint to isolate re-ranking. The five seeds were 142, 242, 342, 442 and 542. Matching seeds, initial weights for the relevant training runs, split and 200-epoch budget supported paired comparisons. A two-seed efficiency ablation jointly substituted FriendlyLookSAM [8, 9] and removed CRL. It retained the cosine head.

Table 2. Five-seed mean performance on clean CIFAR-10 and the 12-condition Historical Diagnostic Benchmark.

| Method (passes) | Clean accuracy | Corrupt accuracy | Error AUROC | ECE | Risk@90 |
| --- | --- | --- | --- | --- | --- |
| Single-model MSP (1) | 94.728% | 72.625% | 0.82174 | 18.767% | 23.589% |
| Deep ensemble (3) | 95.548% | 74.165% | 0.83328 | 12.518% | 22.023% |
| Original SURE (1) | 95.800% | 75.813% | 0.86205 | 8.128% | 20.169% |
| Original SURE + SIRC-Norm (1) | 95.800% | 75.813% | 0.86491 | 8.128% | 20.101% |
| Clean-APR with MSP (1) | 95.634% | 79.344% | 0.87671 | 6.725% | 16.475% |
| Clean-APR + SIRC-Norm (1) | 95.634% | 79.344% | 0.87881 | 6.725% | 16.460% |

The combined method reduced risk@90 by 3.7094 percentage points versus original SURE (95% CI [-3.8377, -3.5920]) and 5.5628 points versus the ensemble ([-5.7343, -5.3931]). SIRC-Norm added 0.00210 error AUROC over Clean-APR with MSP ([+0.00166, +0.00253]). Its incremental risk@90 difference was -0.0154 points ([-0.0450, +0.0093]). Intervals use 2,000 paired draws of near-duplicate groups with stratification and bootstrap seed 20261205. They quantify image-level uncertainty for the evaluated checkpoints.

**Confirmatory single-shot blind evaluation.** Evaluated once with zero retraining on the 12 unseen CIFAR-10-C conditions (600,000 prediction events across 5 seeds), Clean-APR + SIRC-Norm maintained consistent gains across unseen noise, blur and digital corruptions (Table 3, Figure 2b).

Table 3. Five-seed Confirmatory Single-Shot Evaluation on 12 unseen CIFAR-10-C conditions (shot noise, defocus blur, frost, elastic transform).

| Method (passes) | Blind accuracy | Error AUROC | ECE | AURC | Risk@90 |
| --- | --- | --- | --- | --- | --- |
| Single-model MSP (1) | 74.736% | 0.83607 | 16.581% | 0.12258 | 21.307% |
| Deep ensemble (3) | 76.275% | 0.84757 | 10.398% | 0.11069 | 19.820% |
| Original SURE (1) | 78.388% | 0.87898 | 6.333% | 0.08856 | 17.328% |
| Original SURE + SIRC-Norm (1) | 78.388% | 0.88124 | 6.333% | 0.08752 | 17.279% |
| Clean-APR with MSP (1) | 80.511% | 0.88766 | 5.713% | 0.06913 | 15.119% |
| Clean-APR + SIRC-Norm (1) | 80.511% | 0.88937 | 5.713% | 0.06836 | 15.097% |

On the blind set, Clean-APR + SIRC-Norm lowered risk@90 by 2.2311 percentage points versus original SURE (95% CI [-2.3451, -2.1083]) and 4.7230 points versus the ensemble ([-4.8759, -4.5653]), while improving error AUROC by +0.01039 ([+0.00882, +0.01195]) and +0.04180 ([+0.03948, +0.04413]), respectively. SIRC-Norm added +0.00170 error AUROC over Clean-APR with MSP ([+0.00125, +0.00212]). Gains were largest on shot noise severity 3 (risk@90 33.85% vs 42.85% for SURE) and defocus blur severity 5 (23.96% vs 29.42%), whereas on frost severity 5 original SURE retained slightly lower risk@90 (19.67% vs 20.35%) with lower AUROC (0.8655 vs 0.8707).

![Selective risk by corruption and severity on historical benchmark](assets/r27-corruption-comparison.png)

Figure 2. Five-seed risk@90 across the four historical corruption families at severities 1, 3 and 5. On fog severity 1, SURE retains the lower risk@90 (1.10% versus 1.19%). The largest accuracy gain is on Gaussian noise severity 3 (Table 4).

![Selective risk on unseen confirmatory blind CIFAR-10-C](assets/r27-blind-corruption-comparison.png)

Figure 2b. Confirmatory single-shot five-seed risk@90 across the four unseen CIFAR-10-C corruptions. Clean-APR + SIRC-Norm lowers selective risk on shot noise, defocus blur and elastic transform while remaining competitive on frost.

Table 4. Historical benchmark accuracy (%) by severity, shown as original SURE / Clean-APR + SIRC-Norm.

| Corruption | Severity 1 | Severity 3 | Severity 5 |
| --- | --- | --- | --- |
| Gaussian noise | 79.25 / 85.48 | 36.63 / 50.13 | 25.69 / 35.25 |
| Motion blur | 93.00 / 93.40 | 81.61 / 84.52 | 74.85 / 78.98 |
| Fog | 95.65 / 95.53 | 94.00 / 94.06 | 79.54 / 82.08 |
| JPEG compression | 89.29 / 90.13 | 83.16 / 84.35 | 77.07 / 78.24 |

<!-- pagebreak -->

## 4. Error analysis and inference cost

On Gaussian noise severity 3, Clean-APR raised accuracy from 36.630% to 50.128%. With SIRC-Norm, risk@90 fell from 61.129% to 46.509%. The fraction of high-confidence predictions (MSP at least 0.95) that were wrong fell from 1,611/7,089 (22.725%) to 1,386/11,848 (11.698%). This fixed-MSP change comes from training. SIRC-Norm re-ranks the same predictions. On Gaussian noise severity 5, 35.246% accuracy and 62.558% risk@90 show that substantial risk remains under extreme corruption.

![Observed CIFAR-10 and CIFAR-10-C examples using seed 142](assets/r27-corruption-cases-en.png)

Figure 3. Selected examples from seed 142. On Gaussian noise severity 3, the MSP baseline called image 50089 a frog at 99.3% confidence. Clean-APR classified it as a truck at 98.0%. On image 50028, Clean-APR still predicted the wrong class and the combined risk score ranked it in the highest-risk 10%, so it was rejected at 90% coverage. These examples illustrate correction and abstention.

Table 5. Mean GPU latency, throughput and peak memory under the shared timing protocol.

| Method | Batch-1 mean / p95 | Batch-128 throughput | Peak memory |
| --- | --- | --- | --- |
| Single-model MSP | 2.737 / 4.057 ms | 7,142.7 images/s | 431.6 MiB |
| Deep ensemble | 7.058 / 10.220 ms | 2,256.0 images/s | 518.6 MiB |
| Original SURE | 2.935 / 4.646 ms | 6,989.0 images/s | 431.6 MiB |
| Clean-APR with MSP | 2.825 / 4.159 ms | 7,050.8 images/s | 431.6 MiB |
| Clean-APR + SIRC-Norm | 2.912 / 4.327 ms | 7,091.4 images/s | 463.6 MiB |

On an NVIDIA GeForce RTX 5070 Ti Laptop GPU, timing started from CPU uint8 image tensors and included transfer, GPU normalization and inference, and return of classes and scores to the CPU. Measurements used float32 with autocast and cuDNN TF32 disabled. Across five seeds, five methods and three repeats, each method-seed-repeat measured 2,600 batch-1 requests and 21 batch-128 requests, totaling 196,575 requests. The combined method used one pass and reduced mean batch-1 latency by 58.74% versus the ensemble (paired difference -4.1460 ms, 95% CI [-4.1761, -4.1171]). Batch-128 throughput, averaged across seeds, was 3.14 times that of the ensemble.

![Five-seed inference efficiency and predictive quality](assets/r27-latency-pareto.png)

Figure 4. The combined method trades a small increase in single-image latency over Clean-APR with MSP for higher error AUROC. Both Clean-APR methods improve selective risk and measured latency relative to the three-member ensemble.

## 5. Limitations, SURE+ comparison and conclusion

Clean test accuracy fell by 0.166 percentage points relative to original SURE. The clean risk@90 difference of +0.0756 points had a 95% interval of [-0.0133, +0.1799]. The FriendlyLookSAM and zero-CRL ablation shortened two-seed training by 37.80% relative to Clean-APR, while increasing corrupted MSP risk@90 by 0.3213 points. Its clean accuracy was 0.665 points below SURE. We retained Clean-APR as the main training recipe.

**Comparison with SURE+ and Round 28 post-hoc orthogonal ablation.** Concurrent preprint SURE+ [11] extends SURE by adding RegPixMix (requiring external fractal/texture images and increasing SAM training passes by 50%), removing CRL and the cosine head, adopting F-SAM with EMA/ReBN, and evaluating double-scoring combinations including SIRC(-H) and ViM [12]. Under our clean-only 4-forward training constraint, we tested a zero-retraining Round 28 post-hoc ablation on the frozen five-seed Clean-APR checkpoints combining clean-validation temperature scaling (T* in 0.880-0.902) with a normalized 95%-variance PCA orthogonal residual (k = 22-24 of 512 dims, following ViM [12] and CANARY [13]) via multiplicative dual gating (keeping top-1 classes invariant). On the historical 12-condition benchmark and post-hoc replay of the 12 blind conditions, adding the orthogonal residual reduced global AURC from 0.08191 to 0.08047 and from 0.06836 to 0.06807, respectively, and raised gaussian_noise-3 AUROC from 0.78206 to 0.80065 (shot_noise-3 from 0.83553 to 0.84429). However, sharpening logits with T* < 1 degraded shifted ECE-15 (historical 6.725% to 8.346%; blind replay 5.713% to 7.170%), and radial SIRC-Norm outperformed residual gating on macro risk@90 (16.460% vs 16.813% historical; 15.097% vs 15.471% blind replay) and frost-5 (20.349% vs 20.887%), while normalized entropy (-H) underperformed 1 - MSP across all splits. All 750 Round 28 evaluation rows passed independent recomputation with 0.0 maximum difference, confirming our fixed Cosine(8.0) + 1 - MSP + radial SIRC-Norm configuration as the best choice for selective risk and calibration under corruption.

The results cover one ResNet-18 backbone and eight CIFAR-10-C corruption families (four in the historical diagnostic benchmark and four in the confirmatory single-shot blind evaluation). They do not estimate performance on the remaining CIFAR-10-C corruptions or on real-world deployment shifts. Across both the historical and blind evaluations, clean-source amplitude mixing consistently reduced error and selective risk at one forward pass, while the feature-norm gate added a smaller, measurable improvement in error ranking.

## 6. Reproducibility and disclosures

Use the course README and reproduction checklist in docs/course for data access, settings, commands and saved outputs. The Round 27 audits replayed checkpoint selection and clean-validation gate calibration, recomputed all 195 historical and 360 confirmatory blind evaluation rows, and re-aggregated 196,575 saved timing requests. The maximum recorded numeric differences for both evaluation audits and the timing summary were 0.0. Report scripts, implementation and compact evidence are included with the repository. See the accompanying AI-use statement and individual contribution record.

<!-- pagebreak -->

## References

[1] A. Krizhevsky. Learning Multiple Layers of Features from Tiny Images. Technical report, 2009. https://www.cs.toronto.edu/~kriz/cifar.html

[2] D. Hendrycks and T. Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019. https://arxiv.org/abs/1903.12261

[3] D. Hendrycks and K. Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR, 2017. https://arxiv.org/abs/1610.02136

[4] B. Lakshminarayanan, A. Pritzel and C. Blundell. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS, 2017. https://arxiv.org/abs/1612.01474

[5] Y. Li, Y. Chen, X. Yu, D. Chen and X. Shen. SURE: SUrvey REcipes for building reliable and robust deep networks. CVPR, 2024. https://arxiv.org/abs/2403.00543

[6] G. Chen, P. Peng, L. Ma, J. Li, L. Du and Y. Tian. Amplitude-Phase Recombination: Rethinking Robustness of Convolutional Neural Networks in Frequency Domain. ICCV, 2021. https://arxiv.org/abs/2108.08487

[7] G. Xia and C.-S. Bouganis. Augmenting Softmax Information for Selective Classification with Out-of-Distribution Data. ACCV, 2022. https://arxiv.org/abs/2207.07506

[8] T. Li, P. Zhou, Z. He, X. Cheng and X. Huang. Friendly Sharpness-Aware Minimization. CVPR, 2024. https://arxiv.org/abs/2403.12350

[9] Y. Liu, S. Mai, X. Chen, C.-J. Hsieh and Y. You. Towards Efficient and Scalable Sharpness-Aware Minimization. CVPR, 2022. https://arxiv.org/abs/2203.02714

[10] K. He, X. Zhang, S. Ren and J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016. https://arxiv.org/abs/1512.03385

[11] Y. Li, Y. Sha, Y. Wang, T. Hospedales, X. Shen, S. X. Hu and X. Yu. From Misclassifications to Outliers: Joint Reliability Assessment in Classification (SURE+). arXiv:2603.03903, 2026. https://arxiv.org/abs/2603.03903

[12] H. Wang, Z. Li, L. Feng and W. Zhang. ViM: Out-Of-Distribution with Virtual-logit Matching. CVPR, 2022. https://arxiv.org/abs/2203.10807

[13] W. Shin and S. Kim. A Canary in the Neural Mine: Catching an Image Classifier's Silent, Confident Failures. arXiv:2610.33063, 2026. https://arxiv.org/abs/2610.33063


[14] UCSC REAL. CIFAR-10N human annotation labels and original-index alignment. https://github.com/UCSC-REAL/cifar-10-100n

<!-- pagebreak -->

## Appendix A. CIFAR-10N Worst label-noise extension (Round 29)

This separately retrained extension asks whether M1 (SURE-APR) improves classification when training labels contain real human errors. CIFAR-10N changes training labels; CIFAR-10-C changes test images. These results extend the main clean-training study under a different, fixed recipe. Animal-10N remains pending.

**Data and selection.** Official CIFAR-10N `worse_label` labels [14] were bound by original image index; `clean_label` matched the original CIFAR-10 labels item by item. The existing group-isolated split retained 38,992 Train and 3,901 Validation images. Training, CRL correctness history and checkpoint selection used noisy labels. Clean training labels were used only for alignment and noise-rate audits. The full training pool contains 20,104 incorrect labels out of 50,000 (40.208%); retained Train and Validation contain 15,719 and 1,529, respectively. Each run selected the earliest checkpoint with the highest noisy-validation accuracy. All six models were frozen before testing on the official 10,000 clean CIFAR-10 test images.

**Matched training.** CE, SURE and SURE-APR used randomly initialized CIFAR ResNet-18, seeds 142/242, batch 128 and 200 epochs, with paired backbone initialization and sample order. SGD used learning rate 0.1, momentum 0.9 and weight decay 5e-4. SURE variants retained Cosine(8), Beta(10,10) RegMixup, CRL, SAM (rho=0.05) and SWA from epoch 121 (learning rate 0.05). The noisy-label objective was `CE + 1.0 Auxiliary + 0.2 CRL`, distinct from the main study's 0.5/0.5 weights. SURE-APR replaced half the auxiliary batch: `Auxiliary = 0.5 RegMixup + 0.5 APR` for an even batch. APR inherited the phase-source noisy label; augmentation and sample shuffling used independent random streams. CIFAR crop/flip and [-1,1] normalization were retained; APR operated in denormalized [0,1] pixels. Both SURE variants retained four training forwards per step. Test inference used normalization and one forward, with no APR or test-time augmentation. SIRC-Norm does not change class predictions and was not a separate accuracy comparison.

Table A1. Official clean-test Top-1 accuracy after noisy-label training; sample SD uses ddof=1 across two seeds.

| Method | Seed 142 (%) | Seed 242 (%) | Mean (%) | Sample SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| CE | 76.21 | 77.02 | 76.615 | 0.573 |
| SURE | 82.22 | 82.06 | 82.140 | 0.113 |
| SURE-APR | 84.40 | 83.92 | 84.160 | 0.339 |

**Paired comparison and limits.** SURE-APR minus SURE was +2.18 and +1.86 percentage points for seeds 142 and 242, respectively: mean +2.02 pp, sample SD 0.226 pp. The paired t 95% interval is [-0.013, +4.053] pp (n=2, df=1). Both observed differences are positive, but the interval crosses zero; evidence is insufficient for a statistically established improvement. This is an exploratory, single-dataset method comparison. Without a matched clean-label training control, it does not quantify the loss caused by label noise, establish cross-dataset generalization, or infer Gaussian corruption robustness. Test results were not used to reselect checkpoints or change this batch's recipe or seeds.

<!-- pagebreak -->

## Appendix A (continued). Verification and training records

Table A2. Selected checkpoints and recorded training costs. Test denominators are 10,000 per model.

| Method | Seed | Correct | Best epoch | Epoch time (h) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CE | 142 | 7621 | 78 | 0.628 | 0.759 |
| CE | 242 | 7702 | 85 | 0.675 | 0.758 |
| SURE | 142 | 8222 | 136 | 4.829 | 1.407 |
| SURE | 242 | 8206 | 185 | 3.319 | 1.531 |
| SURE-APR | 142 | 8440 | 161 | 2.783 | 1.526 |
| SURE-APR | 242 | 8392 | 146 | 2.764 | 1.526 |

Epoch time sums training, validation, SWA batch-normalization updates and other recorded work within epochs; checkpoint writing outside epochs may be excluded. Runs span the original and optimized execution paths, so these records do not support a method-speed comparison. Memory is PyTorch peak allocated memory, not whole-device usage.

![Round 29 training loss and noisy-validation accuracy](../experiments/round29/evidence/cifar10n-training-curves.png)

Figure A1. All six 200-epoch training trajectories; Validation uses the original noisy labels. Checkpoints were selected using Validation, not these test results.

**Verification and evidence.** All six selected checkpoints replayed their recorded validation accuracy and loss exactly. Official test pixels and labels matched item by item. Independent CSV recomputation verified 60,000 prediction records, each class's 1,000-image denominator, confusion matrices, accuracy and paired statistics; 27 evaluation-artifact hashes were checked. These checks establish consistency with the saved artifacts, not a generalization guarantee.

The repository contains [results and checkpoint/configuration/prediction hashes](../experiments/round29/evidence/cifar10n-test-results.json), [independent audit](../experiments/round29/evidence/cifar10n-independent-audit.json), [per-class accuracy](../experiments/round29/evidence/cifar10n-per-class.csv), [confusion matrices](../experiments/round29/evidence/cifar10n-confusion-matrices.json) and the [single-dataset protocol amendment](../experiments/round29/dataset-evaluation-amendment.md). Per-image predictions remain under `outputs/experiments/round29/run-v5-speed/evaluation/cifar10n-six-models/`; run and audit commands are in `scripts/rounds/round29/README.md`.
