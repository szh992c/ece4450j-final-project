# ECE4450J Track B3 Submission README

**Selective Image Classification under Corruption**

Duo Lin and Ziheng Shao · Updated December 12, 2026

We compare single-model confidence with a three-member ResNet-18 ensemble and test a single-pass SURE variant with Clean-APR and SIRC-Norm on CIFAR-10, 12 historical CIFAR-10-C diagnostic conditions, and 12 unseen confirmatory blind CIFAR-10-C conditions.

The report's Appendix A and the deck's hidden A8 add a separately retrained, two-seed CIFAR-10N Worst comparison. SURE-APR achieves 84.160% mean official clean-test accuracy versus 82.140% for SURE; the paired gain is +2.02 pp with a 95% t interval of [-0.013, +4.053] pp. The interval crosses zero, so this extension is exploratory. Animal-10N remains pending. See the [Round 29 results](../experiments/round29/cifar10n-results.md) and [independent audit](../experiments/round29/evidence/cifar10n-independent-audit.json).

## Final submission files

| Course item | File or entry point |
| --- | --- |
| Final report | [Final report PDF](deliverables/final-report.pdf) |
| Code and dependency file | [Source](../../src/) · [Scripts](../../scripts/) · [Requirements](../../requirements.txt) |
| Environment, data access and run order | [Reproduction checklist](reproduction-checklist.md) |
| Saved key results and audit | [Round 27 evaluation summary](../experiments/round27/evidence/phase2-summary.json) · [Per-seed metrics](../experiments/round27/evidence/phase2-metrics.csv) · [Timing summary](../experiments/round27/evidence/phase2-timing-summary.json) · [Audit](../experiments/round27/evidence/phase2-audit.json) · [Confirmatory blind summary](../experiments/round27/evidence/phase2-blind-summary.json) · [Blind metrics](../experiments/round27/evidence/phase2-blind-metrics.csv) · [Blind audit](../experiments/round27/evidence/phase2-blind-audit.json) |
| AI use | [AI-use statement PDF](deliverables/ai-use-statement.pdf) · [Editable inventory and review record](ai-use-statement.md), pending team confirmation |
| Individual contributions | [Contribution record PDF](deliverables/individual-contributions.pdf) · [Editable source](individual-contributions.md) |

Keep this README in docs/course so its relative links resolve. See the [file index](deliverables/README.md) and [integrity manifest](deliverables/manifest.json) for the English PDFs and their versions.

## Environment, data access and run order

Use Python 3.11. Install the appropriate CPU or CUDA PyTorch build and the pinned dependencies in requirements.txt. Cached-result checks work without retraining. Full Round 27 training and the reported timing comparison require CUDA and the original run prerequisites.

For a Python-standard-library check of the saved Round 27/28 aggregates, Round 29 appendix statistics, A10 APR evidence/table/notes, A11 ECE bin-count recomputation and current deliverable digests, run from the repository root.

```powershell
python -B -m scripts.verify_course_submission
```

Obtain [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and the [CIFAR-10-C benchmark](https://zenodo.org/records/2535967). Prepare the canonical dataset directories from the repository root. Review the saved B3 and Round 27 outputs first, then use the ordered replay or full-run commands in the [reproduction checklist](reproduction-checklist.md).

## Presentation and previous milestones

The English [PowerPoint](deliverables/presentation-final.pptx) has 11 visible slides and eleven hidden Q&A slides. The [slide PDF](deliverables/presentation.pdf) includes all 22 pages; A8 is page 19, A9 is page 20, A10 is page 21 and A11 is page 22. A10 adds a later six-configuration, single-seed, 40-epoch APR sensitivity check. B matches the original training recipe and has the lowest Gaussian validation risk in that short run, without establishing a full-budget optimum or significance across seeds. The APR appendix preserved the previous 20 pages. A11 adds calibration results from replaying the original frozen main-study models and preserves all previous 21 pages and notes. This is a replay of already exposed conditions, not a new blind evaluation; [remeasurement results](../experiments/round27/main-remeasurement-results.md) report ECE definitions and numerical/count differences. Slide 2 states the RQ before introducing the protocol: clean CIFAR-10 for training, clean CIFAR-10 validation for checkpoint selection and scoring calibration, and CIFAR-10-C only for testing. Official views of the same labeled image motivate the historical/confirmatory condition sets. Slide 8 pairs clean images with two real classification/rejection cases. A9 shows all eight selected corruption types and severity examples; [image and case evidence](data/cifar10c-overview-evidence.json) records their sources. The report has 12 pages, with Appendix A on pages 11–12. The handbook schedules presentations for December 15 or 17, 2026, with seven minutes for the talk and three minutes for questions. It lists December 20, 2026 as the final report deadline. Canvas announcements govern the actual dates and logistics.

The [one-page proposal](deliverables/proposal.pdf) and [baseline checkpoint](deliverables/baseline-checkpoint.pdf) cover the November 17 and December 1 milestones, respectively.

## Team confirmation

Record each member's actual contribution and supporting artifact in the contribution table. Confirm the AI tool inventory and record the actual timed rehearsal in the [rehearsal log](rehearsal-log.md). Check Canvas for the assigned presentation slot, upload instructions and submission receipts.

The report discloses the role of the 12 historical CIFAR-10-C conditions in choosing the Round 27 extension and its expansion to five seeds, and adds a zero-retraining single-shot confirmatory evaluation on 12 unseen CIFAR-10-C conditions (`shot_noise`, `defocus_blur`, `frost`, `elastic_transform`) using the already frozen checkpoints and clean-validation gates.

The two ZIP files under outputs/course-materials are historical snapshots. Prepare the final hand-in from the files indexed here and include the runtime prerequisites listed in the reproduction checklist when providing full model replay. The editable contribution and AI records currently contain fields for member completion.
