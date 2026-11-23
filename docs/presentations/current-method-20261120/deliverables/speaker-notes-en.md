# 01_cover

This is Risk-Guided Conditional Auxiliary Error Detection. After a classifier predicts a label, an error scorer decides whether to accept that answer and asks another independently trained model when needed. The goal is to keep the primary class prediction while reducing errors among accepted answers.

Source: Round 14 fixed protocol and results, docs/experiments/round14/plan.md and results.md. Evidence comes from five complete training groups and external confirmation.

---

# 02_motivation

This real STL image is a truck. The primary model predicts automobile with 99.6% confidence. MSP means maximum softmax probability and normally accepts confident predictions first, but confidence on one image does not guarantee correctness. Both methods accept this error at 90% coverage, and the auxiliary never runs. The example motivates another source of information and also exposes a remaining blind spot: another model can help only if the gate gives it an opportunity.

Source: current error-analysis.json, Round 14 STL, group 1, clean, ID4003521. Input is the unchanged RGB32 image, without crop or generated pixels. The example is explanatory, not statistical evidence of an overall gain.

---

# 03_acceptance

We hold the accepted count fixed for a fair comparison. Rank predictions by estimated error risk, accept the most reliable 90%, and abstain on the rest. Abstention can send an answer to a later process or human review. In this illustrative example, nine errors among ninety accepted images give 10% accepted risk. Risk@90 uses accepted images as its denominator. M averages risk on clean and paired perturbed views. At equal accepted count, lower risk means better ranking.

Source: Round 14 preregistered metrics. CINIC accepts59308 of65897 originals per view, STL6455 of7172, both ceil(0.9N). Fixed original-ID hashing breaks ties; labels never determine ranking. This offline acceptance budget differs from actual deployment coverage at a frozen cutoff.

---

# 04_method

Every image completes the primary network and receives a class and an initial error score. Lower-risk images keep that score. Only a score strictly above the development gate triggers an auxiliary forward pass. Its signals update the error score, which determines acceptance or abstention. The final class always comes from the primary. Savings come from fewer auxiliary calls. The primary itself does not exit early. Actual call rates in the timing pools are23.54% for CINIC and17.00% for STL.

Source: Round 14 protocol and benchmark-summary.json. The gate uses the higher75th-percentile order statistic of the two CINIC development views. Acceptance cutoffs use clean development only. Call rates describe fixed1024-original timing pools rather than the full confirmation sets.

---

# 05_features

The primary supplies four signals: highest class probability, probability spread or entropy, the top-two logit gap, and the pooled feature-vector norm. The auxiliary adds support probability for the primary class, its logit lead over the best alternative, the Jensen-Shannon difference between distributions, and prediction agreement. Standardization plus logistic regression learns whether the primary answer is wrong, using2926 held-out Fit originals. Each group refits its own scorer, and clean and paired perturbed views each receive weight0.5. Disagreement is a learned signal; agreement can also hide a shared error.

Source: Round 14 fitting protocol. Scalers see Fit only. L2 logistic regression retains C=0.1 and the existing settings. The clean-only comparator uses clean views of those same Fit originals. All project scorers use primary prediction errors as their target.

---

# 06_comparison

Each of the five training groups has a primary and two planned auxiliary members. Lower M is better. MSP, Margin and DOCTOR rank using the primary outputs; always consulting the auxiliary is the complete project method. Conditional auxiliary A has mean M30.463% on CINIC versus31.132% for MSP, a0.669-percentage-point reduction. STL improves by0.631 points. Three-member Ensemble has lower absolute risk, but averaging member probabilities chooses a new class and changes accuracy. It therefore needs its own error labels. The other methods retain the primary class.

Source: Round 14 analysis-summary.json and all-quality.csv. CINIC includes65897 originals, STL7172 in nine shared classes. The predetermined primary comparison is conditional auxiliary A minus MSP. All eleven methods and planned auxiliary B replication remain in the appendix.

---

# 07_seed_evidence

Bars show our M minus MSP, so negative means fewer missed errors. All five groups improve in each domain. The CINIC mean is−0.669 points, with seed t95 from−0.836 to−0.502. STL averages−0.631, with seed t95 from−0.866 to−0.395. The seed interval describes training randomness. The hierarchical paired bootstrap also samples near-duplicate groups within classes. Both types of interval have upper bounds below zero in both domains, meeting the planned average-gain criterion.

Source: analysis-summary.json and seed-differences.csv. CINIC SD0.134433 pp; hierarchical95[−0.790833,−0.558442]. STL SD0.189783 pp; hierarchical95[−0.839793,−0.419481]. The two-sided t interval has df4;10000 bootstrap draws share sampling weights across methods, seeds and paired views. The criterion allowed individual seed degradation; none occurred here.

---

# 08_error_analysis

Newly blocked errors are accepted by MSP but rejected by our method. Newly admitted errors move the other way. CINIC averages2182.4 blocked and1785.7 admitted, for396.7 net fewer missed errors. STL nets40.7 fewer. Dividing those counts by the accepted count and multiplying by100 reproduces the formal risk difference. Most MSP errors remain accepted by both. Here, repairing means intercepting an erroneous output; the primary class itself remains unchanged.

Source: complete current error-accounting.csv and error-analysis.json across20 domain/seed/view slices. Counts average prediction events over five groups and two views, not unique originals. CINIC shared errors16281.1; STL blocked169.3, admitted128.6 and shared1122.9. Accepted denominators are59308 and6455. These descriptive counts do not receive newly invented inference intervals.

---

# 09_real_cases

All three cases come from Round14 CINIC, group1, clean. The dog on the left is predicted as cat, while the called auxiliary predicts dog. Our method blocks the error that MSP accepts. The truck in the middle is predicted as automobile by both models. After calling the auxiliary, ours accepts an error MSP had rejected. The ship on the right is predicted as airplane with99.7% confidence, never triggers a call and remains accepted. Another model can help or share an error. Confident errors may have no opportunity to gain auxiliary information. Full counts and intervals establish the overall gain.

Source: current error-analysis.json, IDs3017752/3064278/3058460. Fixed group1 clean cases use the minimum SHA256("round10-v1:<ID>") within each declared case category. Blocked cases require a real call and disagreement; still-missed cases require MSP≥0.99 and cached agreement. Cached answers are not actual calls when routing skips the auxiliary. All inputs retain full RGB32 pixels.

---

# 10_limitations

This timing chart shows post-hoc means after removing the same anomalous blocks across methods. These are point estimates only. CINIC latency is about3.03ms for MSP,6.50ms for always consulting, and4.24ms for ours. STL is2.83,6.09 and3.75ms. Ours saves34.69% and38.33% versus always calling but remains slower than MSP. Relative to always calling, M rises slightly and clean-risk interval upper bounds exceed the0.10-point target, so quality retention is not established. All primary errors with at least99% confidence in these two domains remain accepted without an auxiliary call. Original timing contains sleep and an unexplained slow request, requiring stable remeasurement.

Source: Round14 analysis-summary.json, benchmark-summary.json and cost-events/events.json. ΔM versus always calling A is+0.022594/+0.086754 pp. Targets require M upper bounds≤+0.20pp and clean≤+0.10pp; STL hierarchical M upper bound+0.209237 also exceeds the target. High-confidence errors average4830.3/327.1 events, with zero actual calls. Shared-block savings have no new intervals. Original evidence remains in the appendix.

---

# 11_conclusion

Risk-Guided Conditional Auxiliary Error Detection retains the primary class and misses fewer errors at fixed90% coverage. Mean accepted risk falls by0.669 and0.631 percentage points relative to MSP on CINIC and STL. Every training group improves, and both interval types stay below zero. Conditional calls save time relative to always consulting, but the quality-retention target is missed and confident errors remain a blind spot. The conclusion covers this fixed split, five training groups, measured conditions and nine shared STL classes. Next studies need separately preregistered confident-error exploration and stable timing.

Source: Round14 results.md and review.md. The current confirmation sets will not tune the revised method. Seven minutes is a talk plan rather than a recorded team rehearsal.

---

# 12_experiment

Primary/auxiliaryA/auxiliaryB seeds are142/143/144,242/243/244,342/343/344,442/443/444 and542/543/544. Fifteen ResNet-18 members each train200 epochs in float32 with batch128, SGD learning rate0.1, momentum0.9, weight decay0.0005 and Cosine200. GPU augmentation uses crop32 padding4, flip0.5 and fixed normalization. The earliest checkpoint with best clean-validation accuracy is selected. Exact pixels and pHash64 distance≤4 form intact near-duplicate groups; mixed-class groups are excluded. Shared splits contain38992 training,3901 validation,2926 Fit and2921 development originals. Gate calibration uses the higher q75 from paired CINIC development views; acceptance calibration uses clean development only. Models, scalers, cutoffs and inclusion lists are sealed before common evaluation. STL excludes monkey, maps car to automobile, uses bilinear RGB32 resizing and preserves ten output probabilities, so frog predictions count as errors.

Source: Round14 plan.md, execution.md and sealed source/fitting evidence. CINIC includes65897 images; STL7172, with every shared class meeting the minimum independent-group criterion. Full evaluations also retain CIFAR-10 and twelve predetermined CIFAR-10-C conditions.

---

# 13_all_comparators

The complete table retains MSP, Margin, DOCTOR-alpha, three-member Deep Ensemble, the clean-only fitted scorer, four-signal primary scorer, always-consult auxiliaryA/B, conditional auxiliaryA/B and supplementary Entropy. Entries show five-group M mean plus sample SD. A is the predetermined primary version and B the planned replication; confirmation scores do not select a version. Our primary averages30.463% on CINIC and19.388% on STL, below MSP. Always consulting A is slightly better, and Ensemble has the lowest absolute risk in both domains. Ensemble averages member probabilities and recomputes its own class and errors.

Source: Round14 analysis-summary.json and all-quality.csv. Archive keys map one-to-one to formal names in narrative-data.json for reproduction. Complete risk-coverage curves remain under docs/experiments/round14/curves/.

---

# 14_diagnostics

AUROC measures ranking errors above correct answers, so higher is better. AURC integrates risk over acceptance levels, so lower is better. On clean CINIC, ours improves AUROC from0.8084 to0.8141 and AURC from0.1356 to0.1333, with accuracy unchanged at68.484%. STL moves from0.8632 to0.8664 and0.0509 to0.0497, retaining81.740% accuracy. Ensemble changes classes and has higher accuracy. Calibration is separate for class and error probabilities. ECE compares binned probability with observed outcomes. Error ECE falls from22.34% to11.92% on CINIC and12.17% to4.36% on STL. This does not imply a comparable change to primary class probabilities, which ours retains.

Source: Round14 all-quality.csv and classification-calibration.csv. Table values are five-group clean means. Accuracy uses all originals. Class and error NLL/Brier/ECE remain separate; scores used only for ranking do not masquerade as fitted error probabilities.

---

# 15_timing

Original batch1 savings versus always consulting A are98.10% on CINIC and42.61% on STL, with95% intervals33.75%–99.75% and37.57%–61.10%. P95-increase upper bounds are−17.59% and−22.39%; P95 is95th-percentile latency. CINIC includes a22303.5-second Windows sleep segment, and STL an unexplained46.37-second request. Original data and predetermined intervals remain intact. Shared-block removal gives34.69% and38.33% savings as post-hoc point descriptions without new intervals. Calls23.54%/17.00% describe fixed1024-original timing pools. Batch128 request means are27.231/25.800ms. Timing runs from decoded CPU input to CPU decision and includes actual auxiliary forward passes. Each domain and seed uses two fresh processes with five interleaved blocks each. All three members remain GPU-resident, so memory is not a minimal single-method deployment footprint.

Source: benchmark-summary.json, cost-summary.csv and cost-events/events.json. Measurement covers20 processes,2048000 batch1 and40000 batch requests. Anomalous blocks are removed jointly across methods. No new bootstrap or stable timing confirmation occurred.

---

# 16_early_exit

Early-exit stops the primary computation at a shallow layer. Ours completes the primary before deciding about an auxiliary. Round7 early classification saved16.20% but increased M by0.178 points and failed quality. Round8 equal final scoring saved10.13%, below its15% target, with M+0.028 and quality not established. Round9 two-percent early rejection improved M by0.148 points, below its0.20 target, and had no formal timing. These candidates did not establish both quality and cost goals. A single exit with distillation could be a bounded new study, but it has not run in this repository. Fix the exit, training and acceptance-risk/cost targets before evaluating it.

Source: docs/research/early-exit-round14-assessment.md and historical early-exit-evidence.json. Exact historical differences are+0.177778,+0.027778,−0.148148 pp; savings16.1994%,10.1291%. Each round uses its own reference and data scope; these are not direct fair comparisons with Round14.
