# ECE4450J Track B3 Submission README

**Selective Image Classification under Corruption**

Duo Lin and Ziheng Shao · December 6, 2026

We compare single-model confidence with a three-member ResNet-18 ensemble and test a single-pass SURE variant with Clean-APR and SIRC-Norm on CIFAR-10 and 12 historical CIFAR-10-C conditions.

## Final submission files

| Course item | File or entry point |
| --- | --- |
| Final report | [Final report PDF](deliverables/final-report.pdf) |
| Code and dependency file | [Source](../../src/) · [Scripts](../../scripts/) · [Requirements](../../requirements.txt) |
| Environment, data access and run order | [Reproduction checklist](reproduction-checklist.md) |
| Saved key results and audit | [Round 27 evaluation summary](../experiments/round27/evidence/phase2-summary.json) · [Per-seed metrics](../experiments/round27/evidence/phase2-metrics.csv) · [Timing summary](../experiments/round27/evidence/phase2-timing-summary.json) · [Audit](../experiments/round27/evidence/phase2-audit.json) |
| AI use | [AI-use statement PDF](deliverables/ai-use-statement.pdf) |
| Individual contributions | [Contribution record PDF](deliverables/individual-contributions.pdf) · [Editable source](individual-contributions.md) |

Keep this README in docs/course so its relative links resolve. See the [file index](deliverables/README.md) and [integrity manifest](deliverables/manifest.json) for the English PDFs and their versions.

## Environment, data access and run order

Use Python 3.11. Install the appropriate CPU or CUDA PyTorch build and the pinned dependencies in requirements.txt. Cached-result checks work without retraining. Full Round 27 training and the reported timing comparison require CUDA and the original run prerequisites.

Obtain [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and the [CIFAR-10-C benchmark](https://zenodo.org/records/2535967). Prepare the canonical dataset directories from the repository root. Review the saved B3 and Round 27 outputs first, then use the ordered replay or full-run commands in the [reproduction checklist](reproduction-checklist.md).

## Presentation and previous milestones

The English [PowerPoint](deliverables/presentation-final.pptx) has 11 visible slides and five hidden Q&A slides. The [slide PDF](deliverables/presentation.pdf) includes all 16 pages. The handbook schedules presentations for December 15 or 17, 2026, with seven minutes for the talk and three minutes for questions. It lists December 20, 2026 as the final report deadline. Canvas announcements govern the actual dates and logistics.

The [one-page proposal](deliverables/proposal.pdf) and [baseline checkpoint](deliverables/baseline-checkpoint.pdf) cover the November 17 and December 1 milestones, respectively.

## Team confirmation

Record each member's actual contribution and supporting artifact in the contribution table. Confirm the AI tool inventory and record the actual timed rehearsal in the [rehearsal log](rehearsal-log.md). Check Canvas for the assigned presentation slot, upload instructions and submission receipts.
