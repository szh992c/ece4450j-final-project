# Individual Contribution Record

ECE4450J Final Project, Track B3. Group 2. December 15, 2026.

## Primary responsibilities

| Member | Responsibilities | Technical or analytical work |
| --- | --- | --- |
| Duo Lin (524370910195) | Literature review, data splitting, baseline reproduction and method design | Reviewed selective classification and augmentation methods, prepared the group-isolated split, reproduced baselines and designed the SURE + APR training change. |
| Ziheng Shao (524370910255) | Experimental design and ablation study | Designed the paired comparisons and examined the effect of APR share, auxiliary loss weight and the alpha sampling distribution in validation pilots. |

## Duo Lin

The split separates 38,992 clean training images from 3,901 clean validation images. The baseline comparison tests standard ResNet-18, the three-member ensemble and SURE. The method retains the SURE loss weights on clean images and introduces 64 APR examples in the auxiliary batch.

**Evidence.** Report Tables 1, 4 and 5, references [4]-[8], docs/experiments/b3-ensemble/fixed-answer.md, src/round27_mechanisms.py (clean_apr_mix and hybrid_mixup_apr_batch) and src/round27_training.py. The earlier member record documents split checks and baseline runs.

## Ziheng Shao

The main experiment compares five matched seeds under a fixed coverage rule. The validation ablations vary the APR fraction and auxiliary weight separately, then compare Uniform, Truncated Normal and Beta alpha distributions. They identify the lowest observed Gaussian validation risk in each short pilot and explain why these results cannot establish a full-budget optimum.

**Evidence.** Report Sections 4, 7 and 8, docs/experiments/round27/apr-ratio-aux-weight-pilot.md, docs/experiments/round27/apr-alpha-distribution-results.md, scripts/rounds/round27/run_apr_ablation.py, scripts/rounds/round27/run_alpha_distribution_ablation.py and the protocol, metrics, contrasts and audits under docs/experiments/round27/evidence/apr-ablation-* and docs/experiments/round27/evidence/apr-alpha-distribution-*. The earlier member record documents independent recomputation checks.

## Supporting records

The project history preserves the December 7 member records in commit e113740 (docs/course/individual-contributions.md). The records cover the earlier baseline, training and verification work. The December 15 revision adds a frozen-checkpoint mechanism diagnostic (Report Section 3) and the alpha-distribution pilot (Report Section 8), implemented and analyzed with OpenAI Codex assistance using the frozen checkpoints and saved outputs. These artifacts support the described responsibilities but do not replace member review; the summary carries no new signatures. The AI-use statement describes tools and verification.
