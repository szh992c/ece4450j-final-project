# Seven-minute talk script (English)

For slides 1–8 of the [English PPTX](deliverables/current-method-en.pptx). The 420 seconds are a rehearsal allocation, not a measured duration. Full speaker notes in the deck retain precise values, sources and Q&A details.

## 1. Same prediction. Fewer missed errors. (25 seconds)

We ask whether a classifier can judge the reliability of an answer it has already produced. Our method adds an independent auxiliary model while keeping the primary class unchanged. At the same 90 percent acceptance budget, mean accepted risk falls from 29.931 to 29.486 percent, a gain of 0.445 percentage points, or 1.49 percent relative. I will explain where the signals come from and how much computation this improvement costs.

## 2. Classification and error detection are separate tasks (45 seconds)

Classification predicts a category. Error detection estimates whether that prediction is wrong. We fix the seed 42 answer and change only which predictions are accepted. Each domain contains 69,373 images, and every method accepts 62,436, about 90 percent. Risk at 90 percent is accepted errors divided by accepted images. M averages clean and fixed-augmented risk equally. The same acceptance count makes leakage comparable. This offline ranking budget differs from coverage under a frozen deployment threshold.

## 3. The auxiliary model adds evidence about the original prediction (65 seconds)

The same image enters primary 42 and auxiliary 43. The primary sends its label directly to the final output and supplies four reliability features. The auxiliary supplies four more signals about the primary answer. A training-fitted Scaler and logistic regression turn the eight values into an error score. Both ResNet-18 models and their batch-normalization statistics are frozen; inference uses two full forwards. Auxiliary 44 is a fixed replication, not a replacement chosen after confirmation. The B3 ensemble instead averages three class-probability vectors and recomputes its label and errors. R1 retains the primary label, so its measured benefit is error detection on the same prediction.

## 4. Four primary features plus four auxiliary signals (65 seconds)

The primary features are MSP, entropy, top-one minus top-two logit margin, and the pooled-feature L2 norm. The auxiliary contributes its probability for the primary predicted class, that class's margin over other classes, JS divergence between the two distributions, and prediction agreement. Support probability and margin refer to the primary answer. We use fixed L2 logistic regression with C equal to 0.1, targeting whether the primary is wrong. Scaler is fitted only on training data; each paired view has weight 0.5. Disagreement is one learned input, not an automatic rejection rule.

## 5. Freeze the method before independent confirmation (65 seconds)

The 40,000 classifier-training images have zero overlap with 6,000 Reliability originals. Reliability is split into 3,000 Fit, 1,500 Policy and 1,500 Check images; paired views stay together. Internal screening freezes the candidate, Scaler and clean-Policy threshold. CINIC uses ImageNet-origin test images only. Old-image checks and near-duplicate grouping leave 69,373 originals in 68,303 groups. We use 2,000 class-stratified paired group-bootstrap draws, shared across methods and views. Round 12 performs no new fitting or training. Internal Check had historical use; this was the first candidate scoring on these external images, although source modes were viewed earlier.

## 6. Risk falls modestly at the same acceptance budget (70 seconds)

MSP has clean and augmented risk of 25.663 and 34.200 percent; R1-43 has 25.131 and 33.841. The chart shows ours minus MSP: −0.532, −0.359 and −0.445 percentage points for clean, augmented and mean M. Negative means lower risk. Relative M reduction is 1.49 percent. The exact M difference, −0.445256 points, has a paired 95 percent interval of [−0.529889, −0.357086]. Against refitted R0, M falls by 0.304312 points. Auxiliary 44 passes replication; 43 remains primary. Net accepted errors fall by 332 clean and 224 augmented, after subtracting refilled errors. The interval covers image sampling, not all training seeds.

## 7. The gain costs one extra full forward pass (55 seconds)

Across two timing pools, RM averages 4.19–4.22 milliseconds per image, while R1 averages 7.33–7.40, about 1.75 times as long. Delta is +3.140–3.174ms, roughly 75 percent more. At batch128 the ratio is about1.87; throughput falls from5,451–5,474 to2,917–2,919 images per second. The gain costs one full auxiliary forward. Timing uses one RTX5070Ti Laptop and includes preparation, transfer, all forwards, scoring and CPU decision from CPU-resident inputs. Decoding, queuing and startup are excluded. Pool ranges are not confidence intervals; comparison uses same-session RM.

## 8. Independent evidence helps, with deployment limits (30 seconds)

Round13 calls the auxiliary on demand,keeping the same primary answer. On valid,M improves by0.599points versus MSP,95%CI[-0.684,-0.520],and the full-R1 quality tolerance passes. Calls are19.33% clean and25.30% augmented. Mean latency saves29.6–38.0% versus full R1;all three cost pools pass. Frozen-cutoff coverage is89.73%/86.25%,distinct from offline90% acceptance. Appendix10 retains P95,MSP ratios and batches.

## Q&A preparation

- Slide 9: all comparators, paired intervals, point-estimate criteria and the fixed primary seed.
- Slide 10: complete inference timing, P95, memory scope, code and local reproduction artifacts.
- Slide 11: newly rejected versus refilled errors, shared overconfident failures and threshold coverage shift.

Sources: [fixed method plan](../../experiments/round11/plan.md), [confirmation report](../../experiments/publication/round12.md), [metrics](../../experiments/publication/evidence/round12/metrics.json), [timing data](../../experiments/publication/evidence/round12/cost-summary.json). Codex assisted with implementation, audits and materials; actual team contributions, human verification and rehearsal must be documented by the team.
