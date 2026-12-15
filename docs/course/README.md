# ECE4450J Track B3 Submission README

**Selective Image Classification under Corruption**

Duo Lin and Ziheng Shao · Updated December 15, 2026

The report compares standard ResNet-18, a three-member ensemble, SURE and SURE + APR. Development and New each contain 12 CIFAR-10-C conditions. At fixed MSP scoring, SURE + APR reduced New Risk@90 from 17.328% to 15.119% versus SURE. Section 3 adds a five-seed frozen-checkpoint amplitude/phase diagnostic for the mechanism, Section 7 reports the separate six-setting validation ablation, and Section 8 reports the alpha-distribution pilot. In that single-seed pilot, Uniform had the lowest observed Gaussian validation Risk@90 (48.334%) versus Truncated Normal (66.989%) and Beta (55.995%). SIRC-Norm is a secondary scoring check.

The report's Appendix A includes a separately retrained, two-seed CIFAR-10N Worst comparison. SURE-APR achieves 84.160% mean official clean-test accuracy versus 82.140% for SURE; the paired gain is +2.02 pp with a 95% t interval of [-0.013, +4.053] pp. The interval crosses zero, so this extension is exploratory. Animal-10N remains pending. See the [Round 29 results](../experiments/round29/cifar10n-results.md) and [independent audit](../experiments/round29/evidence/cifar10n-independent-audit.json).

## Final submission files

| Course item | File or entry point |
| --- | --- |
| Final report | [Final report PDF](deliverables/final-report.pdf) |
| Code and dependency file | [Source-code ZIP](../../outputs/course-materials/source-code-20261215.zip) · [Source](../../src/) · [Scripts](../../scripts/) · [Requirements](../../requirements.txt) · [Reproduction guide](../../REPRODUCE.md) |
| Environment, data access and run order | [Reproduction checklist](reproduction-checklist.md) |
| Saved key results and audit | [Round 27 evaluation summary](../experiments/round27/evidence/phase2-summary.json) · [Per-seed metrics](../experiments/round27/evidence/phase2-metrics.csv) · [Timing summary](../experiments/round27/evidence/phase2-timing-summary.json) · [Audit](../experiments/round27/evidence/phase2-audit.json) · [Confirmatory blind summary](../experiments/round27/evidence/phase2-blind-summary.json) · [Blind metrics](../experiments/round27/evidence/phase2-blind-metrics.csv) · [Blind audit](../experiments/round27/evidence/phase2-blind-audit.json) · [Mechanism diagnostic](../experiments/round27/evidence/apr-mechanism-diagnostic.json) · [Alpha-distribution metrics](../experiments/round27/evidence/apr-alpha-distribution-metrics.csv) · [Alpha-distribution audit](../experiments/round27/evidence/apr-alpha-distribution-audit.json) |
| AI use | [AI-use statement PDF](deliverables/ai-use-statement.pdf) · [Editable inventory and review record](ai-use-statement.md), pending team confirmation |
| Individual contributions | [Contribution record PDF](deliverables/individual-contributions.pdf) · [Editable source](individual-contributions.md) |

Keep this README in docs/course so its relative links resolve. See the [file index](deliverables/README.md) and [integrity manifest](deliverables/manifest.json) for the English PDFs and their versions.

## Environment, data access and run order

Use Python 3.11. Install the appropriate CPU or CUDA PyTorch build and the pinned dependencies in requirements.txt. Cached-result checks work without retraining. Full Round 27 training and the reported timing comparison require CUDA and the original run prerequisites.

To verify the three report PDFs against their recorded hashes, check the saved metrics against report Tables 6-8, 13 and 14, independently recompute the mechanism diagnostic and alpha-distribution contrasts, and recompute Appendix A statistics, run the following command from the repository root. The full check without this option also validates the 19-page Group 2 deck's native tables and charts against saved evidence.

```powershell
python -B -m scripts.verify_course_submission --report-only
```

Obtain [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and the [CIFAR-10-C benchmark](https://zenodo.org/records/2535967). Prepare the canonical dataset directories from the repository root. Review the saved B3 and Round 27 outputs first, then use the ordered replay or full-run commands in the [reproduction checklist](reproduction-checklist.md).

## Presentation and previous milestones

The English [PowerPoint](deliverables/presentation-final.pptx) is the 19-page Group 2 deck supplied for the December 15 presentation. It has 12 main slides and seven visible appendix slides (A1-A7); the [slide PDF](deliverables/presentation.pdf) contains the same 19 pages. The deck's native tables and charts are cross-checked against Round 27 evidence by the full submission check. The report has 13 pages, with Appendix A on pages 12-13. The handbook schedules presentations for December 15 or 17, 2026, with seven minutes for the talk and three minutes for questions. It lists December 20, 2026 as the final report deadline. Canvas announcements govern the actual dates and logistics.

The [one-page proposal](deliverables/proposal.pdf) and [baseline checkpoint](deliverables/baseline-checkpoint.pdf) cover the November 17 and December 1 milestones, respectively.

## Team confirmation

Review the updated contribution table and confirm the AI tool inventory and record the actual timed rehearsal in the [rehearsal log](rehearsal-log.md). Check Canvas for the assigned presentation slot, upload instructions and submission receipts.

The report discloses the role of the 12 historical CIFAR-10-C conditions in choosing the Round 27 extension and its expansion to five seeds, and adds a zero-retraining single-shot confirmatory evaluation on 12 unseen CIFAR-10-C conditions (`shot_noise`, `defocus_blur`, `frost`, `elastic_transform`) using the already frozen checkpoints and clean-validation gates.

The older `course-materials.zip` and `reproduction-package.zip` are historical snapshots. The current source-code package is built by `scripts/build_source_submission.py`; it includes code, documentation and compact evidence, but excludes datasets, model weights and per-image predictions. Include the runtime prerequisites listed in the reproduction checklist when providing full model replay. The December 7 confirmations predate the revised report and the December 15 analyses; confirmation of the current revision remains pending.
