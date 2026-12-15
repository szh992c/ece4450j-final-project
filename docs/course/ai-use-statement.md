# AI Use Statement

ECE4450J Final Project, Track B3. Group 2. Updated December 15, 2026.

## December 7 inventory and review

The project history records Antigravity and OpenAI Codex. AI assistance covered Python code, tests and experiment scripts, including Clean-APR augmentation, SIRC evaluation, latency benchmarking, blind evaluation and audit. AI also helped locate reference papers, organize existing results, and prepare figures, slides and report text. Both members confirmed the inventory below and confirmed no other AI tools were used.

| Tool or service | Recorded assistance | Member confirmation |
| --- | --- | --- |
| OpenAI Codex | Code, debugging, experiment review, numerical checks, English documents and submission review | Confirmed by Duo Lin & Ziheng Shao (2026-11-13 to 2026-12-07). |
| Antigravity | Round 27 experiment work, code, figures, confirmatory blind evaluation, report and presentation preparation | Confirmed by Duo Lin & Ziheng Shao (2026-12-06 to 2026-12-07, Google Antigravity). |
| Additional AI tools or services | None | Confirmed complete inventory (OpenAI Codex and Antigravity only), 2026-12-07. |

## Verification

The numerical claims are traceable to saved metric tables, bootstrap outputs and timing receipts. The saved Round 27 audits replayed five clean-validation selections and gate calibrations, recomputed 195 historical and 360 confirmatory blind evaluation rows, and re-aggregated 196,575 GPU timing requests. The recorded maximum differences for evaluation metrics and timing aggregation were 0.0. Unit tests cover augmentation, scoring, and blind-evaluation contracts. Both members' review records are below.

| Review area | Member, date, evidence and observed result |
| --- | --- |
| Code and reused implementations | Duo Lin & Ziheng Shao (2026-12-07): reviewed `src/round27_mechanisms.py`, `src/round27_training.py`, `src/round27_timing.py`, `scripts/eval_blind_round27.py`, `scripts/audit_round27.py`, `scripts/audit_blind_round27.py`; 15 unit tests in `tests/test_round27.py`, `tests/test_download_cifar10c.py`, `tests/test_sure_round23.py` passed. |
| Numbers, figures and conclusions | Ziheng Shao & Duo Lin (2026-12-07): ran `scripts.audit_round27` (`195` rows + `196,575` timing requests, `max_diff = 0.0`), `scripts.audit_blind_round27` (`360` rows + `25` checkpoints, `max_diff = 0.0`), and `scripts.verify_course_submission` (status: passed). |
| Citations and source papers | Ziheng Shao & Duo Lin (2026-12-07): recorded a review of the earlier report citations against paper PDFs (`SURE`, `APR`, `SIRC`, `MSP`, `Deep Ensembles`, `Friendly-SAM`, `LookSAM`, `ResNet`). |
| Data use and experimental scope | Duo Lin & Ziheng Shao (2026-12-07): verified pHash+dHash clean split (`38,992 / 3,901`), Clean-Val-only gate calibration, historical 12-C disclosure, and zero-retraining single-shot blind evaluation on 12 unseen CIFAR-10-C conditions. |

The December 7 confirmations apply to the earlier inventory and checks.

## December 15 report revision

OpenAI Codex assisted with aligning the report to the Group 2 presentation, preparing the contribution summary, checking references and plotting risk against coverage. The report uses the MSP results for SURE + APR. The revised tables use the saved clean, Development and New metrics. The curve was recalculated from stored logits and checked against 240 Risk@90 values. The six validation risks were recalculated from accepted error counts. Official publication records and dataset metadata were used to check citations.

Following the presentation feedback, Codex also implemented and ran two analyses. The first is a post-hoc, frozen-checkpoint diagnostic on the 3,901 clean validation images across five paired seeds, comparing clean inputs with amplitude swap, half amplitude mixing and phase swap. It is diagnostic evidence for the amplitude/phase mechanism, not a causal proof. The second is a seed-142, 40-epoch alpha-distribution pilot that reused the existing Uniform B run and newly trained Truncated Normal and Beta(0.5, 0.5) under paired initialization, order, augmentation and partner streams. It evaluated one fixed Gaussian validation view after clean-validation selection and did not access the official test set. Codex verified saved checkpoints and logits, generated compact evidence, updated the report and updated the submission checker; the added unit and smoke checks passed.

These checks cover saved artifacts and the two new validation-only analyses. The alpha-distribution result did not improve the fixed Gaussian validation Risk@90 over Uniform, and the report states this negative result with its single-seed and short-schedule limits. The earlier member confirmations do not cover this December 15 revision; member review and confirmation remain pending.
