# Seven-minute script: round 14

Slides 1–8 of the [English deck](deliverables/current-method-en.pptx), updated 2026-11-22. Planned timing: 25/45/65/55/65/75/55/35 seconds, totaling 420 seconds. This is a speaking budget; no timed team rehearsal has been recorded. Speaker notes retain precise values and sources.

## 1. Same prediction. Fewer missed errors. (25 seconds)

We study how to detect errors after a classifier has already produced an answer. C25 calls an independent auxiliary model on demand and keeps the primary model's predicted class. Across five complete training pipelines, C25-A reduces mean accepted risk relative to MSP by 0.669 percentage points on CINIC and 0.631 points on nine shared STL classes. All five groups improve in both domains.

## 2. Classification and error detection (45 seconds)

Classification predicts a class; the error score chooses which predictions to accept first. Each domain uses the same 90% acceptance budget: 59,308 of 65,897 CINIC images and 6,455 of 7,172 STL images. Risk at 90% is the error fraction within this accepted set. M averages risk on clean and fixed paired-augmented views. This ranking budget is separate from deployment coverage under a frozen cutoff. A three-member ensemble can change the class, so it needs its own error labels.

## 3. C25 calls the auxiliary on demand (65 seconds)

Each image first completes the primary forward pass and receives four primary features and an R0 error score. The auxiliary runs only when R0 strictly exceeds the development cutoff: the higher of the two views' 75th-percentile order statistics. Routed images use the eight-feature R1-A score; other images use R0. Both paths keep the primary class. A is the predetermined primary version and B is fixed replication, with separate fitting and calibration in each group. Current C25 always completes the primary model; savings come from fewer auxiliary calls.

## 4. Four primary features and four auxiliary signals (55 seconds)

The primary features are MSP, entropy, the raw-logit top-two margin and pooled-feature norm. Auxiliary signals measure probability and margin supporting the primary class, JS divergence between distributions and prediction agreement. L2 logistic regression uses C=0.1. Each group's Scaler fits only on its 2,926 Fit originals, with weight 0.5 for each view. RM-Clean uses clean views of the same originals. Disagreement is a learned input; it is insufficient as a rejection rule on its own.

## 5. Five pipelines and a frozen evaluation (65 seconds)

Main/A/B seeds begin at 142/143/144 and increase by 100 for each group: fifteen ResNet-18 models, each trained for 200 epochs. GPU augmentation, float32, SGD and Cosine settings are shared; we choose the earliest best clean-Validation checkpoint. Exact pixels and pHash distance at most four define intact near-duplicate groups. The split has 38,992 Train, 3,901 Validation, 2,926 Fit and 2,921 holdout images. All weights, Scalers, cutoffs and inclusion lists are sealed before scoring. CINIC is historical confirmation. STL is this round's external test, excluding monkey and retaining ten outputs; frog predictions count as errors.

## 6. Mean accepted risk falls across five groups (75 seconds)

Mean M falls from 31.132% to 30.463% on CINIC and from 20.019% to 19.388% on STL. Paired differences are −0.669 and −0.631 percentage points. The criterion allows individual seed regressions; in this run, all five improve in both domains. Both df=4 seed-t intervals and 10,000-draw hierarchical paired intervals have negative upper bounds. The seed interval addresses training randomness, while the hierarchical interval also samples within-class image groups, sharing weights across methods, seeds and paired views. Full R1-A has slightly lower M than C25-A; all comparators appear in the appendix.

## 7. Conditional calls reduce full-R1 latency (55 seconds)

The main chart shows post-hoc point means after jointly removing anomalous blocks. C25-A saves 34.7% and 38.3% versus full R1-A but still takes 1.40 and 1.33 times MSP latency. Original CINIC saving of 98.10% includes Windows sleep; STL's 42.61% includes an unexplained slow request. Original observations, intervals and P95 remain in the appendix. No new intervals were calculated for this chart, so it does not provide fresh confirmation of stable cost. Timing runs from decoded CPU input to CPU decision, including actual auxiliary inference.

## 8. Stable detection gains with a quality tradeoff (35 seconds)

Five-group evidence supports mean gains over MSP, while quality preservation versus full R1 fails in both domains. CINIC's clean-risk difference interval exceeds +0.10 points; STL exceeds its clean-risk and hierarchical M limits. Scope is this fixed split, five training groups and the tested classes. Earlier rounds attempted actual backbone early exit, but candidates did not pass quality and cost together. A future single-exit distillation study needs a new experiment.

## Questions and answers

- Slide 9: all eleven methods, mean M and SD; the ensemble uses its own predictions and error labels.
- Slide 10: original timing, actual call rates, batch 128, P95 and memory; pooled P95 differs from the formal five-seed estimand.
- Slide 11: historical round-12 cases explaining newly rejected, refilled and confidently shared errors.
- Slide 12: early-exit rounds 7/8/9, their separate baselines and outcomes, and a proposed study that has not run.

Sources: [round-14 results](../../experiments/round14/results.md), [cost events](../../experiments/round14/cost-events/README.md), [early-exit assessment](../../research/early-exit-round14-assessment.md). Codex and ppt-master assisted material preparation; team understanding, contributions, rehearsal and course submission still require human records.
