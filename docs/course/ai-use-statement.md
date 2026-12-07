# AI Use Statement

ECE4450J Final Project, Track B3. Updated December 7, 2026. Confirmed by Duo Lin and Ziheng Shao.

## Tools and assistance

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
| Citations and source papers | Ziheng Shao & Duo Lin (2026-12-07): verified all 10 references in `docs/references/` against arXiv PDFs (`SURE`, `APR`, `SIRC`, `MSP`, `Deep Ensembles`, `Friendly-SAM`, `LookSAM`, `ResNet`). |
| Data use and experimental scope | Duo Lin & Ziheng Shao (2026-12-07): verified pHash+dHash clean split (`38,992 / 3,901`), Clean-Val-only gate calibration, historical 12-C disclosure, and zero-retraining single-shot blind evaluation on 12 unseen CIFAR-10-C conditions. |

Record each member's contribution and task-specific AI assistance in the accompanying contribution record. The team is responsible for explaining the workflow and verifying its conclusions.

Inventory additions or corrections: None; inventory complete as of 2026-12-07.

Both members' inventory and review confirmation: Duo Lin (2026-12-07) and Ziheng Shao (2026-12-07).
