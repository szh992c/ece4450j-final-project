# ECE4450J Final Project

English | [简体中文](README.md)

**Track B3 · Can changing the training samples reduce errors on corrupted images, while keeping the same single forward pass and scoring rule?**

**Yes. On the 12 CIFAR-10-C conditions evaluated for the first time after model freeze, APR lowers SURE's risk@90 from 17.33% to 15.12%.** Both models keep the 90% most confident predictions by maximum softmax probability (MSP). Over the same conditions, overall accuracy rises from 78.39% to 80.51% and calibration error falls from 6.33% to 5.71%.

## Main results

Original SURE reaches only 36.630% accuracy under severity-3 Gaussian noise. We asked whether the model could still recognize the original class when an image's frequency spectrum changes. APR (amplitude–phase recombination) replaces half of SURE's auxiliary batch: it mixes the Fourier amplitudes of two images, keeps the source phase and the source class label, while the other half of the batch keeps RegMixup's mixed labels. The main study trains only on clean CIFAR-10 images, keeps the original classification and correctness-ranking losses, and ranks predictions with MSP. Accuracy under severity-3 Gaussian noise rises to **50.128%**.

**Method provenance and project contribution** — [SURE by Li et al. (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_SURE_SUrvey_REcipes_for_building_reliable_and_robust_deep_networks_CVPR_2024_paper.pdf), [APR by Chen et al. (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/papers/Chen_Amplitude-Phase_Recombination_Rethinking_Robustness_of_Convolutional_Neural_Networks_in_Frequency_ICCV_2021_paper.pdf), and [FACT by Xu et al. (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.pdf). The [experiment plan](docs/experiments/round27/plan.md) cites APR's amplitude–phase recombination idea. [Our implementation](src/round27_mechanisms.py) keeps the source phase before the inverse transform and linearly interpolates the amplitudes of two images, similar to FACT's Fourier augmentation. Below, APR refers to this SURE variant trained with the augmentation. We study how partially replacing RegMixup, under fixed auxiliary-batch and loss weights, affects classification, calibration and selective risk.

### Five-seed paired comparison

The historical group is used for development diagnostics; the four confirmatory corruption types are evaluated for the first time after model freeze. Both groups contain 12 conditions and share the same 10,000 test images. Metrics are computed per seed and per condition, then averaged with equal weights. Accuracy and ECE15 use all predictions; risk@90 only counts the retained 90% in each condition. All three metrics in the table are percentages.

| Test group | Method | Forward passes | Accuracy ↑ | ECE15 ↓ | risk@90 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Historical | SURE | 1 | 75.813 | 8.128 | 20.169 |
| Historical | **APR + MSP** | **1** | **79.344** | **6.725** | **16.475** |
| Confirmatory | SURE | 1 | 78.388 | 6.333 | 17.328 |
| Confirmatory | **APR + MSP** | **1** | **80.511** | **5.713** | **15.119** |

- **Paired comparison** is computed as APR minus SURE. Historical risk@90 drops by 3.69 percentage points with a 95% bootstrap interval of [−3.82, −3.57] pp; the confirmatory group drops by 2.21 pp with interval [−2.32, −2.09] pp. Risk falls in 10 of the 12 confirmatory conditions and rises slightly for defocus blur 1 and frost 5.
- **Against SURE**, APR raises accuracy and lowers calibration error and selective risk in both groups. Clean accuracy falls from 95.800% to 95.634%, and clean risk@90 rises from 1.013% to 1.040%. Coverage set per condition does not directly describe a fixed deployment threshold.
- **Inference efficiency** was measured on an RTX 5070 Ti Laptop GPU from CPU input to CPU prediction and score. Both models need one forward pass; mean single-image latency is 2.935 ms for SURE and 2.825 ms for APR. These are observations on the same device. [Timing summary](docs/experiments/round27/evidence/phase2-timing-summary.json)

### Ablation: optional lightweight risk re-ranking (SIRC-Norm)

SIRC-Norm re-ranks predictions by combining model confidence with the feature norm before the classification head. On the same APR weights, predicted classes, class probabilities and ECE are unchanged, and single-image latency increases by 0.087 ms. The table below is APR + SIRC-Norm minus APR + MSP; differences use unrounded means.

| Test group | ΔError-detection AUROC ↑ | ΔAURC ↓ | Δrisk@90 (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Historical | +0.00210 | −0.00099 | −0.015 | [−0.045, +0.009] |
| Confirmatory | +0.00170 | −0.00077 | −0.022 | [−0.052, +0.002] |

Both AUROC intervals exclude zero, and AURC improves slightly. However, both risk@90 intervals include zero, and clean risk@90 rises from 1.040% to 1.089%. The main results therefore use APR + MSP; SIRC-Norm is reported for its incremental ranking value.

### Supplementary experiments and evidence

- In six short [APR-ratio and auxiliary-weight runs](docs/experiments/round27/apr-ablation-results.md), 50% APR with auxiliary weight 0.5 had the lowest Gaussian validation risk@90 (48.334%). With only seed 142 and 40 epochs per run, this cannot determine the optimal configuration for five-seed full training.
- The [APR mechanism diagnostic](docs/experiments/round27/evidence/apr-mechanism-diagnostic.json) compares amplitude swap, amplitude mixing and phase swap on clean validation using frozen checkpoints from five paired seeds. The amplitude-swap accuracy gap falls from 55.16 percentage points for SURE to 32.84 for SURE + APR in all 5/5 seeds, while SURE + APR is worse under phase swap. This is post-hoc diagnostic evidence for the amplitude/phase mechanism, not a causal proof or a new test set.
- The [APR alpha-distribution pilot](docs/experiments/round27/apr-alpha-distribution-results.md) compares Uniform, Truncated Normal and Beta(0.5, 0.5) under a fixed 40-epoch recipe with seed 142. Uniform has the lowest observed Gaussian validation risk@90 (48.334%), versus 66.989% for Truncated Normal and 55.995% for Beta. Neither alternative improved the primary development metric, and the result is limited to this short pilot.
- The [main-study calibration replay](docs/experiments/round27/main-remeasurement-results.md) re-checks ECE and related metrics with frozen weights. The confirmatory conditions were exposed after the first evaluation, so the replay is not a second independent blind test.
- The [CIFAR-10N label-noise extension](docs/experiments/round29/cifar10n-results.md) retrained separately; the two-seed accuracy-gain interval crosses zero. [Animal-10N is not finished](docs/experiments/round29/verification.md), so cross-dataset performance remains open.

[Historical summary](docs/experiments/round27/evidence/phase2-summary.json) · [Confirmatory summary](docs/experiments/round27/evidence/phase2-blind-summary.json)

- **Detailed documents**: [Round 27 protocol](docs/experiments/round27/plan.md) · [Phase 0 zero-training SIRC](docs/experiments/round27/phase0-sirc-results.md) · [Phase 1 ablation](docs/experiments/round27/phase1-results.md) · [Phase 2 historical benchmark and timing audit](docs/experiments/round27/phase2-results.md) · [Confirmatory single-shot evaluation](docs/experiments/round27/blind-evaluation-results.md) · [Research and delivery status](docs/project-status.md)

## How the experiments were run

### Data and evaluation

- **Round 16–27 five-seed mainline (seeds `142, 242, 342, 442, 542`)**: after the [2026-11-21 near-duplicate audit](docs/experiments/shared/data-leakage-audit-20261121.md), near-duplicate groups were clustered by 64-bit perceptual hash (pHash, Hamming distance ≤ 4) and groups adjacent to the official test set were removed. Whole groups were then split into **38,992 clean training images** and **3,901 clean validation images**, so similar images never cross splits. SURE (`r16_sure`) and `sure_apr` were retrained and checkpoint-selected under the same split, and the SIRC-Norm gate was calibrated and frozen only on the 3,901 clean validation images.
- **Two corrupted test sets**: besides the 10,000 clean test images, ① `Gaussian Noise`, `Motion Blur`, `Fog` and `JPEG Compression` (severities 1, 3, 5; 12 conditions) form the **historical development and diagnostic benchmark**; ② `Shot Noise`, `Defocus Blur`, `Frost` and `Elastic Transform` (severities 1, 3, 5; 12 conditions) form the **confirmatory group evaluated for the first time after model freeze**. Metrics are computed per condition first, then macro-averaged with equal weights.

### Core metrics and key figures (in order of importance)

- **Primary metric — risk@90 ↓ (selective risk at 90% coverage)**: the fraction of errors among the predictions kept when only the 90% most confident are accepted. It is the primary decision metric for the Track B3 rejection task; paired significance uses 2,000-draw stratified near-duplicate-group bootstrap 95% intervals.
- **Global ranking and calibration — Error AUROC ↑ / AURC ↓ / ECE15 ↓**: these do not depend on a single coverage threshold. They test whether a risk score moves errors to the front of the rejection queue (used to isolate the net gain of pure re-ranking signals such as SIRC-Norm) and measure probability calibration.
- **Base capability and safety boundaries — Accuracy ↑ and MSP ≥ 0.95 high-confidence error rate ↓**: they separate genuine corrections from hiding errors through rejection, while clean-domain metrics guard against trading clean accuracy for corrupted gains.
- **Inference cost**: GPU single-image latency under the same timing boundary on the same device, with the number of forward passes per inference checked for both methods.
- [Metric definitions and worked examples](docs/guides/metrics.md). The main comparison uses `r16_sure` and `sure_apr_msp`; `sure_apr_sirc_norm` appears only in the ablation.

### Early experiments: learned reliability scores and simulated augmentation

In the first two formal experiments, the seed-42 classifier stayed frozen. A reliability model fitted logistic regression on MSP, prediction entropy, the gap between the top two logits and internal feature norms from 6,000 separate training images to predict whether a classification was correct. We compared it with training-free scores such as MSP and margin, and then compared a model fitted only on clean images with one that also used simulated augmented images; both kept the same total weight per original and the same regularization.

On the clean test set, RM-Clean's error-detection AUROC was 0.924725 versus 0.919435 for MSP, but close to margin's 0.924648. With simulated augmentation, AUROC over the 12 corrupted conditions changed by −0.000361 on average relative to RM-Clean with an interval crossing zero; corrupted ECE fell from 10.5539% to 8.5389%. These results show that probabilities closer to actual correctness do not necessarily rank errors more accurately for rejection. [Early formal experiments](docs/experiments/main/results.md)

### SURE improvements: metrics and costs

SURE is the literature baseline. The table summarizes several improvement attempts. Different rounds used different corruption sets and test subsets, so their metrics cannot be added across rounds; lower risk@90 and higher AUROC are better. Costs include training, inference, memory, and the trade of clean accuracy for corrupted risk.

| Attempt | Main metric changes | Costs and trade-offs |
| --- | --- | --- |
| [Round 18: frozen features plus linear head](docs/experiments/round18/results.md) | On the 12 historical CIFAR-10-C conditions, AUROC moved from 0.85979 to 0.85995 and risk@90 from 20.218% to 20.220%; the difference interval crosses zero. | Feature extraction took 5.45–5.52 s per seed for 31,847 views with a 251.4 MiB CUDA peak; CPU fitting took 0.15–0.19 s. Deployment adds a light logistic-regression head. |
| [Round 19: correctness ranking and selection head](docs/experiments/round19/results.md) | Corrupted-validation risk@90 relative to SURE: removing CRL +0.028 pp, coverage ranking +1.908 pp, differentiable selective risk +0.214 pp (interval crosses zero), selection head +2.862 pp. Removing CRL raised MSP ≥ 0.95 errors from 116 to 168. | Eight retraining runs totaled 1.98 GPU hours; no preset gate passed. |
| [Round 20: distillation exit and gated early exit](docs/experiments/round20/results.md) | Distilled early exit moved risk@90 from 20.218% to 20.215% and AUROC from 0.85979 down to 0.85223; the gated version raised risk@90 by 0.116 pp. | Distillation exit grew batch-1 latency from 2.836 ms to 3.470 ms (22.35% slower) with a 7.01% realized exit rate; the gated version took 3.671 ms (29.44% slower). |
| [Round 21: higher early-exit rate](docs/experiments/round21/results.md) | C40 versus full SURE raised corrupted risk@90 by 0.023 and 0.032 pp across two seeds and lowered AUROC by 0.01671 and 0.01855. | Realized exit rates were about 13.04% and 13.35%; batch-1 latency went from 2.739/2.693 ms to 3.000/3.056 ms with no measured speedup. |
| [Round 22: bidirectional same-image ranking pair](docs/experiments/round22/results.md) | On historical CIFAR-10-C, risk@90 fell from 27.4861% to 24.0926%, accuracy rose 3.0292 pp and AUROC rose 0.01576; MSP ≥ 0.95 errors fell from 116 to 60. | Inference stayed at one forward pass; training added a same-image ranking term, but that report gives no separate training time. The one-sided `pair_asymmetric` trailed `pair` by 1.595 pp on average and missed its gate. |
| [Round 23: SURE improvements on new corruptions](docs/experiments/round23/results.md) | Corrupted CE and pair lowered risk@90 by 7.118 and 1.023 pp versus SURE; `pair_asymmetric` trailed by 0.056 pp with an interval crossing zero. Clean accuracy fell 0.550 and 0.700 pp for CE and pair. | All three stayed at one backbone forward pass; CE needs corrupted-sample supervision and pair needs ranking targets. MSP ≥ 0.95 errors fell from 1,985 to 1,428 (CE) and 1,151 (pair). |
| [Round 24: fixed SURE answers with external scoring](docs/experiments/round24/cost-results.md) | CE scoring lowered risk@90 from 29.5463% to 27.9630% and raised AUROC from 0.79657 to 0.88032; among fixed-SURE high-confidence errors, CE newly caught 66 (71 with both candidates) and released none. | A second backbone pass was required: batch-1 latency rose 2.664 ms on average (about 1.837×) and batch-128 throughput fell from 6,523.8 to 3,278.2 images/s. Pair scoring helped less and added 2.492 ms. |
| [Round 27: APR](docs/experiments/round27/phase2-results.md) | APR + MSP reached 16.475% and 15.119% risk@90 on the historical and confirmatory groups. SIRC-Norm slightly improved ranking, but both risk@90 difference intervals cross zero. | APR takes 2.825 ms per image and 2.912 ms with SIRC-Norm. |
| [Round 28: orthogonal three-signal plus temperature-scaling post-processing ablation (benchmarked against `SURE+`, five seeds, zero retraining)](docs/experiments/round28/results.md) | Historical/blind-diagnostic `AURC` fell further to **0.08047 / 0.06807** and high-frequency noise `gaussian_noise-3` / `shot_noise-3` AUROC rose to `0.801 / 0.844`; however, T* < 1 pushed corrupted `ECE15` up, and `SIRC-Norm` kept the best high-coverage `risk@90` (16.460% / 15.097%). | Inference kept **1× forward** (GPU adds < 0.1 ms for the PCA projection) with zero retraining and unchanged top-1 predictions; the independent re-computation audit checked 750 rows with a maximum difference of 0.0. |

#### Round 28 post-processing ablation

[Round 28](docs/experiments/round28/results.md) compares temperature scaling, PCA orthogonal residuals and SIRC-style scoring on frozen APR weights. Ranking and probability calibration can move in different directions across coverages. That round used already-exposed corruption conditions and is a post-hoc diagnostic only.

In short, Round 22's pair gave the largest consistent risk reduction on the original four CIFAR-10-C types; in Round 23's new-corruption check, corrupted CE gave the larger risk gain but both methods sacrificed clean accuracy. Round 24 scored fixed SURE answers with a second pass and clearly improved error detection at about 1.8× batch-1 latency. Rounds 18–21's light feature heads, selection losses and early exits all failed their preset gates.

### Looped CNN: reusing convolutional modules

Round 25 trained three small residual CNNs: A runs one module per stage once; B runs the same module twice in a row; C runs two independent modules. A and B have the same parameter count and B and C the same forward MACs. Each was trained on seeds 142 and 242 with 12,000 training images for 60 epochs of cross-entropy; backbones were then frozen and separate heads fitted on training features. The main results use the separate heads, tested on 2,000 originals and their 12 historical corrupted conditions.

B's corrupted accuracy averaged 0.0396 pp above A with a 95% interval of [−0.7188, +0.8376] pp crossing zero; one seed improved and the other declined. Separate-head batch-1 latency rose from 1.345 ms to 2.161 ms. This small controlled study found no stable accuracy gain from parameter reuse. [Round 25 results](docs/experiments/round25/results.md)

## Repository layout and experiment guide

| Directory | Contents |
| --- | --- |
| [scripts/rounds/](scripts/rounds/README.md) | Round 01–26 subdirectories, each with command entry points, related code, tests and report links; Round 27 entry points are `scripts/train_round27.py`, `scripts/eval_round27.py` and `scripts/eval_blind_round27.py` |
| [docs/experiments/](docs/experiments/README.md) | Protocols, results, analyses and run registrations grouped by experiment; the B3 main study is listed separately |
| [src/](src/README.md) · [scripts/](scripts/README.md) · `tests/` | Original implementations, commands and automated tests; shared modules live here too |
| [docs/course/](docs/course/README.md) | Course report, presentation, AI-use statement and reproduction checklist |
| `data/` · `outputs/` | Local data, model weights and experiment artifacts; large files are not distributed with the Git repository |

For example, to inspect Round 25 entry-point arguments from the repository root:

```powershell
python -m scripts.rounds.round25.run_loop_cnn_round25 --help
```

Each new round entry calls the original modules in `scripts/`; original commands, import paths and source digests of historical artifacts stay compatible. Round indexes are mainly organized by file name; for shared modules or files without a round in the name, see the corresponding experiment documentation. Full training and evaluation also require the matching data, weights and environment.

## Getting started

Install dependencies following the [environment guide](docs/guides/environment.md). Run the commands below from the repository root.

```powershell
python -m scripts.repository list
python -m scripts.repository check --metadata-only
python -m unittest discover -s tests -p "test*.py"
```

With local experiment artifacts available, `python -m scripts.repository check --experiment round24 --verify-artifacts` verifies a round's registration and file digests. Full data, weights, predictions and timing stay local; reproduction dependencies are listed in the [running guide](docs/guides/running.md).

| Looking for | Entry points |
| --- | --- |
| Course materials and presentation | [Course delivery](docs/course/README.md) · [Presentation materials](docs/presentations/current-method-20261120/README.md) |
| Training, evaluation and replay commands | [Script guide](scripts/README.md) · [Source guide](src/README.md) |
| Experiment protocols, results and local runs | [Experiment index](docs/experiments/README.md) · [Run registry](docs/experiments/runs.json) |
| Layout, archives and publishing | [Maintenance guide](docs/guides/maintenance.md) · [Archive records](docs/experiments/shared/history/maintenance-20261202/README.md) |
| Research, references and audits | [Documentation index](docs/README.md) |
