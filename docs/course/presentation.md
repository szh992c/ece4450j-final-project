# IntroML Final Project Presentation (English)

Updated: 2026-12-08 | Format: **11 Main Slides (7:00) + 7 Hidden Q&A Appendix Slides (3:00 Q&A)** | Team: Lin Duo (`524370910195`), Shao Ziheng (`524370910255`) | Native File: `deliverables/presentation-final.pptx` (`deliverables/presentation.pdf`)

## Talk Pacing & Division (7 Minutes Total + 3 Minutes Q&A)

- **Part I — Problem, Protocol, Baselines & Bottleneck -> Proposed Method (Slides 1–5, 3:15 | Lin Duo)**:
  - Slide 1 (`0:00–0:25`, `0:25`): Title, Core Deployment Question & Verified Headline KPIs (`79.34%` Hist / `80.51%` Blind Acc, `16.46%` / `15.10%` `risk@90`, `2.912 ms` `2.42x`, `0.0 Diff`)
  - Slide 2 (`0:25–1:00`, `0:35`): Problem Motivation, Silent `@hc95` Failures (`48.92%` / `40.83%` -> `11.70%`), Selective Classification Metrics & Zero-Leakage Protocol (`38,992 / 3,901`, Hist + Blind 12-C)
  - Slide 3 (`1:00–1:40`, `0:40`): Baseline Progression (`ResNet-18 1x` -> `B3 3x Deep Ensemble` -> `Original SURE 1x`) + SURE Architecture Diagram Highlighting Modified Interfaces (`r27-sure-architecture-en.png`)
  - Slide 4 (`1:40–2:25`, `0:45`): Bottleneck Diagnosis — Why Mixed Images & Soft Labels (`RegMixup`) Hurt Gaussian Noise + Dropped Cosine Feature Norm (`r27-sure-paradox-en.png`)
  - Slide 5 (`2:25–3:15`, `0:50`): Proposed Method (`M1 Clean-APR` + `M2 SIRC-Norm`) with Real `RegMixup` vs `Clean-APR` Sample Comparison (`r27-regmixup-vs-apr-en.png`, `r27-method-diagram-en.png`) & Speaker Handoff (rejected `M3` archived in App. A4)
- **Part II — Quantitative Results, Visual Case Study, Efficiency, Limitations & Q&A Overview (Slides 6–11, 3:45 | Shao Ziheng)**:
  - Slide 6 (`3:15–4:00`, `0:45`): Main 5-Seed Quantitative Results across Historical 12-C & Confirmatory Single-Shot Blind 12-C + Paired Stratified Bootstrap CIs (`r27-corruption-comparison.png`)
  - Slide 7 (`4:00–4:40`, `0:40`): Complete `2x2` Component Ablation (`M1 Clean-APR` vs `M2 SIRC-Norm`) & High-Confidence Error Suppression (`@hc95` / `@hc99`)
  - Slide 8 (`4:40–5:20`, `0:40`): Qualitative Visual Case Analysis on Real `seed 142` CIFAR-10 / CIFAR-10-C Samples (`#50089`, `#50028`, `#50003`, `#50026`, `r27-corruption-cases-en.png`)
  - Slide 9 (`5:20–5:55`, `0:35`): End-to-End RTX 5070 Ti GPU Latency Pareto Frontier (`2.42x` Batch-1, `3.14x` Batch-128) & `M2` Overhead / Train Budget Parity (`r27-latency-pareto.png`)
  - Slide 10 (`5:55–6:25`, `0:30`): Honest Limitations (`-0.166 pp` Clean trade-off, `frost-5`, `gn-5` phase limit, Round 28 check) & Zero-Trust Audits (`0.0` Diff)
  - Slide 11 (`6:25–7:00`, `0:35`): **Summary & Q&A Method Overview (Anchor Slide)** — Concise 3-Column Recap (Bottlenecks / `M1+M2` Formulas / 5-Seed Impact) + Hidden Appendix A1–A7 Quick Index
- **Hidden Appendix for Q&A (Slides 12–18, `Hidden = True` in PowerPoint Show Mode, Included in `presentation.pdf`)**:
  - Appendix A1 (Slide 12): Deep Dive on `M2 (SIRC-Norm)` — Phase 0 Gate (`Norm` vs `Centroid`), Severity 1→3→5 & `risk@80` vs `risk@90` vs `AURC` Breakdown, and Signal Choice vs `Centroid` / `PCA` Residual
  - Appendix A2 (Slide 13): Complete Historical 12-Condition Per-Corruption & Severity Quantitative Table
  - Appendix A3 (Slide 14): B3 Course Baseline Fixed-Answer Decomposition (`B - A = -0.7225 pp`) & Disagreement Filtering
  - Appendix A4 (Slide 15): Negative Diagnostics Archive (`Rounds 18-26` & `M3 FriendlyLookSAM + CRL=0`)
  - Appendix A5 (Slide 16): Compute Budget, Hardware Measurement Contract & Audit Invariants (`phase2-audit.json`)
  - Appendix A6 (Slide 17): Confirmatory Single-Shot Blind Evaluation Details (12 Unseen Conditions, `phase2-blind-audit.json`)
  - Appendix A7 (Slide 18): Comparison with `SURE+` (2026, arXiv:2603.03903) & Round 28 Post-Hoc Orthogonal Ablation (`round28-audit.json`)

---

## Word-for-Word Timed Spoken Script (Synced With PowerPoint Presenter Notes)

> **节奏提醒**：按 130 词/分钟（偏清晰从容的教室口播语速）设计，Part I 约 420 词（`3:15`），Part II 约 490 词（`3:45`），合计正好 `7:00`。

### Part I — Lin Duo (`0:00–3:15`)

- **Slide 1 (`0:00–0:25`) — Title & Headline KPIs**
  > *要点提示：自信破题，抛出“1x 单模型能否超越 3x Deep Ensemble”的核心问题，快速点出右下角 4 个顶层指标。*
  >
  > Hello everyone. For Track B3 selective image classification under corruption, deployment asks a concrete question: can a single 1x forward-pass ResNet-18 match or beat a 3x Deep Ensemble when input images are corrupted? Across five matched seeds, our clean-trained Clean-APR plus SIRC-Norm reaches 79.34% accuracy and 16.46% risk@90 on 12 historical shifts, holds 80.51% accuracy and 15.10% risk@90 on 12 unseen blind shifts, and runs 2.42x faster at 2.912 ms per image with zero audit discrepancy.

- **Slide 2 (`0:25–1:00`) — Problem, Motivation & Clean-Only Protocol**
  > *要点提示：先用 `48.92%` / `40.83%` 的高置信错判冲击力解释为什么不能只看 Top-1 Accuracy，再简要带过底部的防泄漏划分与两层评测设计。*
  >
  > Why does standard accuracy miss the real failure mode? Under Gaussian Noise 3, a plain single-pass ResNet-18 gets 48.92% of its >=95%-confident predictions wrong, and even a 3x Deep Ensemble still leaves 40.83% wrong. Selective classification pairs prediction y_hat with risk score R(x) so low-confidence corrupted samples abstain, scored by Accuracy, risk@90, Error AUROC, and ECE-15. To keep every gain leak-free, we first remove near-duplicates via pHash and dHash, splitting CIFAR-10 cleanly into 38,992 train and 3,901 validation images with zero corruption exposure, and verify generalization on both 12 historical shifts and a single-shot blind set of 12 unseen shifts.

- **Slide 3 (`1:00–1:40`) — Baselines & Original SURE Architecture**
  > *要点提示：按上表从 Plain ResNet-18 -> B3 3x Deep Ensemble（重点提 `0.37%` 一致误判与 `7.058 ms` 开销）-> Original SURE 递进，然后手指向下方架构图的红框（RegMixup）和绿框（Cosine 丢弃的特征范数）。*
  >
  > Look at the baseline progression in the table. Plain ResNet-18 gives 72.63% shifted accuracy and 23.59% risk@90. The course B3 3x Deep Ensemble drops risk@90 to 22.02%; in our fixed-answer mechanism check (seeds 42-44), ensemble confidence alone cuts risk by 0.7225 pp by filtering 14.12% of member-disagreement errors, yet catches only 0.37% of unanimous errors and costs 7.058 ms per image. Turning to the single-pass literature SOTA, Original SURE (CVPR 2024) combines RegMixup, a Cosine Classifier, Correctness Ranking Loss, SAM, and SWA to hit 75.81% accuracy and 8.13% ECE. Look at the architecture diagram below: we pinpoint two surgical interfaces — highlighted in red on Branch B RegMixup, and in green on the pre-head feature norm dropped by the Cosine head.

- **Slide 4 (`1:40–2:25`) — Bottleneck Diagnosis: Mixed Images/Soft Labels & Gaussian Noise**
  > *要点提示：用左右柱状反差（Motion Blur 5 暴涨 vs Gaussian Noise 3 倒退）解释 RegMixup 像素线性混合 + 软标签为什么伤高频噪声，同时引出 Cosine 头丢弃径向范数的问题。*
  >
  > This reveals a striking paradox inside Original SURE across five seeds. On Motion Blur 5 (left), SURE outperforms the 3x Ensemble by +7.86 pp (74.85% vs 66.99%) because RegMixup pixel interpolation acts like spatial smoothing. Yet on Gaussian Noise 3 (right), that exact same recipe collapses: accuracy drops to 36.63% and risk@90 worsens to 61.13%, actually losing to plain single-model MSP! Linear pixel and soft-label mixing distorts clean foreground semantics without forcing invariance to high-frequency amplitude perturbations. At the same time, SURE cosine normalization discards pre-head norm ||h(x)||_2 — leaving valuable shift magnitude unused.

- **Slide 5 (`2:25–3:15`) — Our Method (`M1 Clean-APR` + `M2 SIRC-Norm`) & Handoff**
  > *要点提示：先看左上角真实卡车图 `#50089` 的三联对比（直觉 5 秒讲清“保留相位+混幅值+硬标签”），再顺着下方流程图讲训练和推理两路 0 额外前向开销，最后自然交接给 Shao Ziheng。*
  >
  > Here is our targeted fix. Look at the real CIFAR-10 truck #50089 at top-left: RegMixup ghosts two images with soft labels, whereas M1 Clean-APR transforms inputs via 2D real-FFT, linearly mixes only the amplitude spectra with a clean batch partner, and keeps the object exact phase P(x_i) and hard label y_i intact. In training (diagram bottom-top), replacing half of RegMixup with Clean-APR adds zero extra forward passes (16.57 hours vs 16.72 for SURE). At test time (bottom), M2 SIRC-Norm reads the pre-head norm s2 = ||h(x)||_2 from that same 1x forward pass using a gate (a, b) frozen on the 3,901 Clean Val set. I will now hand over to Shao Ziheng for the five-seed results and visual case analysis.

---

### Part II — Shao Ziheng (`3:15–7:00`)

- **Slide 6 (`3:15–4:00`) — Main 5-Seed Quantitative Results (Historical & Blind)**
  > *要点提示：承接交接，先报 Historical 12-C 全项胜出，再重点强调 Confirmatory Blind 12-C 零重训一次盲测同样全面领先（直接回应过拟合质疑）。*
  >
  > Thank you. Across all 5 matched seeds, SURE-APR + SIRC-Norm advances every B3 metric in a single pass. On the historical 12 conditions (600,000 events), macro accuracy climbs from 74.17% Ensemble and 75.81% SURE to 79.34%, ECE-15 drops to 6.73%, and risk@90 improves by 5.56 pp over Ensemble and 3.71 pp over SURE. Crucially, to rule out overfitting to historical Gaussian noise, we evaluated frozen checkpoints and Clean-Val gates once on 12 completely unseen blind conditions: accuracy reaches 80.51%, risk@90 drops to 15.10% (-4.72 pp vs Ensemble, -2.23 pp vs SURE), and we win all 12 conditions against the 3x Ensemble on both sets.

- **Slide 7 (`4:00–4:40`) — Complete `2x2` Ablation & High-Confidence Safety**
  > *要点提示：逐行指明 Row 1->3 归因 M1 Clean-APR（大幅提准、GN-3 高置信错判率腰斩），Row 1->2 和 3->4 归因 M2 SIRC-Norm（24/24 AURC 全胜、重度偏移自动放大、`risk@80` 增益是 `risk@90` 的 3–4 倍）。*
  >
  > Our complete 2x2 ablation separates what each module buys. Comparing rows 1 vs 3, M1 Clean-APR drives the accuracy leap (+13.50 pp on GN-3), cuts ECE-15, and slashes >=95% confident silent errors on GN-3 from 22.73% down to 11.70% even as confident acceptance grows from 7,089 to 11,848 predictions. Comparing rows 1 vs 2 and 3 vs 4, M2 SIRC-Norm achieves 24 out of 24 shift AURC wins on both Original SURE and SURE-APR without extra forward passes. Crucially, its norm gate scales with corruption severity — adding +0.00875 AUROC on GN-5, +0.00714 on Shot-5, and +0.00393 on Frost-5 — and delivers 3 to 4 times larger risk reductions at risk@80 (Shot-3 -0.373 pp, GN-3 -0.257 pp) than at risk@90, outperforming Centroid and PCA residuals in Appendix A1.

- **Slide 8 (`4:40–5:20`) — Qualitative Visual Case Analysis (`seed 142`)**
  > *要点提示：对应下方三张总结卡片依次点图讲解：`#50089` 展示 M1 纠偏，`#50028` 展示 M2 在无法挽救的高噪下成功拒答，最后带过 `#50003` 与 `#50026` 模糊保持优势。*
  >
  > Looking at real seed-142 CIFAR-10-C test images makes both mechanisms tangible. On #50089 under Gaussian Noise 3, plain MSP confidently misclassifies a truck as a frog at 99.3%, and Original SURE also fails at 74.7%. Our M1 Clean-APR preserves spatial phase during training and cleanly recovers truck at 98.0% confidence. Next on #50028, when heavy noise corrupts the object beyond all models, plain MSP silently accepts the wrong frog prediction, while M2 SIRC-Norm detects the shrunken feature norm, pushes #50028 into the 96.1% risk percentile, and triggers rejection at 90% coverage — all while preserving clean accuracy (#50003) and sharpening Motion Blur 5 (#50026, 93.0% deer).

- **Slide 9 (`5:20–5:55`) — End-to-End GPU Efficiency & M2 Gate Overhead**
  > *要点提示：强调严格端到端 CPU-to-CPU RTX 5070 Ti 计时口径，`2.42x` 提速与 `3.14x` 吞吐量帕累托支配，并点出 M2 仅增 `+0.087 ms` 与训练总时长持平（`16.57h` vs `16.72h`），M3 负消融归档至附录 A4。*
  >
  > On deployment speed, every timing figure follows a unified CPU-to-CPU float32 contract on an RTX 5070 Ti across 196,575 requests. SURE-APR + SIRC-Norm dominates the Pareto frontier: Batch-1 latency drops 58.74% from 7.058 ms to 2.912 ms (2.42x faster than the 3x Ensemble), adding only 0.087 ms over SURE-APR MSP and matching Original SURE (2.935 ms), while Batch-128 throughput jumps 3.14x to 7,091 images per second. Offline 5-seed training stays matched at 16.57 hours vs 16.72 for SURE, with our rejected M3 speedup ablation archived in Appendix A4.

- **Slide 10 (`5:55–6:25`) — Honest Limitations, Boundaries & Independent Audits**
  > *要点提示：快速、坦诚地列出四点边界（Clean 微降、`frost-5`、`gn-5` 物理相位毁损上限、Round 28 实验结论），并用 4 个 `0.0` Diff 审计收尾建立最高可信度。*
  >
  > Before wrapping up, we highlight four honest boundaries. First, clean accuracy slips by 0.166 pp vs Original SURE (though still ahead of 3x Ensemble), and on blind frost-5 Original SURE retains a slightly lower risk@90 despite our higher AUROC. Second, when gaussian_noise-5 destroys phase geometry itself, accuracy caps at 35.25%, and SIRC-Norm alters risk ranking rather than hard logit thresholds. Third, our 5-seed proof covers ResNet-18 on 8 corruptions; our Round 28 post-hoc check (Appendix A7) also explains why Clean-Val Temperature Scaling plus PCA residuals was NOT promoted over SIRC-Norm. Fourth, every single row across Historical, Blind, Round 28, and Timing is independently audited to 0.0 difference.

- **Slide 11 (`6:25–7:00`) — Summary & Q&A Method Overview (Anchor Slide)**
  > *要点提示：收束全场并把这一页留在屏幕上进入 3 分钟 Q&A：左列背景痛点、中列 `M1+M2` 公式与零额外开销、右列双集与延迟战绩、底部是 A1–A7 备用页索引。*
  >
  > To leave a clear one-page anchor for Q&A: Standard ensembles catch only 0.37% of unanimous errors at 3x cost, while Original SURE collapses on Gaussian noise because RegMixup mixes pixels with soft labels and Cosine normalization discards ||h(x)||_2. Our Clean-APR fixes high-frequency generalization in training with zero corruption exposure, and SIRC-Norm recovers radial shift risk in the exact same 2.912 ms pass — delivering 79.34% Historical and 80.51% Blind accuracy while beating 3x Ensembles on every B3 metric, all verified to 0.0 diff. Thank you, and we welcome your questions on any module or backup slide A1 through A7.

---

## Q&A Rapid-Response Guide (Slides 12–18)

| Likely Judge Question | Jump To | Core Grounded Response |
| --- | --- | --- |
| 为什么用 `||h(x)||_2`（SIRC-Norm）而不用质心距离或 PCA 残差？为什么 `risk@90` 降幅不如 AUROC/`risk@80`？ | **Appendix A1 (Slide 12)** | 24/24 扰动 AURC 全胜、随强度自动放大（GN-5 +0.00875 / Shot-5 +0.00714 / Frost-5 +0.00393），`risk@80` 降幅是 `risk@90` 的 3–4 倍；Centroid 全面退化，PCA 残差伤模糊/`frost-5` 与 `risk@90`。 |
| Historical 12 个条件每一项的具体指标和负向/边际表现？ | **Appendix A2 (Slide 13)** | 12/12 条件全部击败 3× Ensemble，11/12 在 `risk@90`、12/12 在 AUROC 上击败原版 SURE。 |
| 课程 B3 固定答案（Fixed-Answer）实验具体怎么做？ | **Appendix A3 (Slide 14)** | 固定成员 1 的预测类别，仅替换置信度得分：`B - A = -0.7225 pp`，拦截 14.12% 分歧错误 vs 仅 0.37% 一致共享错误。 |
| Round 18–26 复杂多头路由 / M3 提速消融为何被淘汰？ | **Appendix A4 (Slide 15)** | R18–26 多头打分增延迟且无 Clean-Val 稳定收益；M3 `FriendlyLookSAM+CRL=0` 虽省 37.8% 训练时间，但 Clean 掉 0.665 pp。 |
| 16.57h 训练预算、RTX 5070 Ti 计时口径和零误差审计如何验证？ | **Appendix A5 (Slide 16)** | 5 种子 16.57h（比原版 SURE 16.72h 更短），统一 CPU->GPU->CPU float32 边界 196,575 次请求，4 类审计均为 `0.0` 最大浮点误差。 |
| 是否针对高斯噪声过拟合调参？Blind 12-C 明细如何？ | **Appendix A6 (Slide 17)** | 冻结权重与 Clean-Val 门控在 4 类未曝光盲测上零重训一次评估：`80.51%` Acc、`15.10%` `risk@90`（`shot_noise-3` `53.3% -> 61.7%`）。 |
| 与 2026 新论文 `SURE+` 相比有何区别？后验温度缩放+PCA 有效吗？ | **Appendix A7 (Slide 18)** | `SURE+` 依赖外部纹理与多 50% SAM 前向；Round 28 证实正交 PCA 残差提升噪声 AUROC（`0.801`）与 AURC，但 `T*<1` 恶化偏移 ECE 与 `risk@90`。 |

## Slide Visual & Audit Guarantees

- All plots and tables strictly match `docs/experiments/round27/evidence/` (`phase2-summary.json`, `phase2-timing-summary.json`, `phase2-audit.json`, `phase2-blind-summary.json`, `phase2-blind-audit.json`), `docs/experiments/round28/evidence/` (`round28-summary.json`, `round28-audit.json`), `outputs/course-materials/case-study-20261206.json`, and `docs/experiments/b3-ensemble/results.md`.
- Real CIFAR-10 / CIFAR-10-C sample inspection figures (`assets/r27-corruption-cases-en.png` and `assets/r27-regmixup-vs-apr-en.png`) execute/transform actual CIFAR-10 samples (`seed 142` checkpoints `#50003`, `#50089`, `#50028`, `#50026`) without synthetic editing.
