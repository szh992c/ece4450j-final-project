# Individual Contribution Record

ECE4450J Final Project, Track B3. Updated December 7, 2026.

Both members should complete their own record and review it together. Describe a substantive technical or analytical artifact, the actions personally performed, and evidence that connects the member to those actions. A file path identifies an artifact. Add a commit, dated run record, annotated review or other record of personal involvement. Joint work may appear in both records with each person's role specified.

## Duo Lin

Student ID 524370910195. Confirmed 2026-12-07.

| Field | Member entry |
| --- | --- |
| Technical or analytical task and result | Data-split isolation, B3 3-member Deep Ensemble baseline & fixed-answer analysis, SURE bottleneck diagnosis, Clean-APR + SIRC-Norm method design, 5-seed full training/evaluation (`79.344%` Acc / `16.460%` risk@90 on 12 historical conditions; `80.511%` Acc / `15.097%` risk@90 on 12 unseen blind conditions), and unified GPU timing (`2.912 ms` batch-1 vs `7.058 ms` Ensemble). |
| Actions I personally performed | Designed and executed pHash+dHash near-duplicate-isolated splits, B3 baseline & fixed-answer experiments, Round 27 Phase 0/1/2 5-seed training and evaluation, RTX 5070 Ti CPU-to-CPU latency benchmarks, and single-shot confirmatory blind evaluation. |
| Artifact path and section | `src/round27_mechanisms.py` (`clean_apr_mix`, `sirc_risk_scores`), `src/round27_training.py`, `src/round27_timing.py`, `scripts/eval_blind_round27.py`, `docs/experiments/b3-ensemble/fixed-answer.md`, `docs/experiments/round27/phase2-results.md`, `docs/experiments/round27/blind-evaluation-results.md`. |
| Evidence of my involvement | Git commits `7965950`, `ec4ff76`, `32bcaf6`; dated run receipts under `outputs/experiments/round27/runs/phase1-20261205`, `phase2-20261206`, `phase2-eval-20261206`, `phase2-timing-20261206`, `phase2-blind-eval-20261207`; `docs/experiments/round27/evidence/`. |
| Verification I personally completed | Verified 5-seed Clean Val checkpoint selection, zero weight mutation during inference, 2,000-draw paired stratified bootstrap CIs, and `python -m unittest tests/test_round27.py tests/test_download_cifar10c.py` (15 tests OK, 2026-12-07). |
| AI assistance for this task and my review | Used Antigravity and OpenAI Codex for boilerplate scripting, plotting, and English drafting; personally reviewed FFT amplitude-mixing logic, SIRC-Norm gate calibration, GPU timing boundaries, and all reported tables. |
| Joint work and collaborator's role | Jointly designed Round 27 protocol and reviewed final report/slides with Ziheng Shao; Ziheng Shao independently executed reproduction, code review, and zero-tolerance recomputation audits. |
| Contribution share, if the team uses shares | Task-based attribution (no percentage split; both members contributed substantive technical/analytical artifacts and jointly reviewed the full workflow). |
| Member sign-off and date | Duo Lin, 2026-12-07 |

Suggested evidence locations for actual attribution include [the B3 analysis](../experiments/b3-ensemble/fixed-answer.md), [member scaling](../experiments/b3-ensemble/member-scaling.md), [augmentation and scoring code](../../src/round27_mechanisms.py), [training code](../../src/round27_training.py), and [the audit implementation](../../scripts/audit_round27.py). Select the artifacts relevant to your own work.

<!-- pagebreak -->

## Ziheng Shao

Student ID 524370910255. Confirmed 2026-12-07.

| Field | Member entry |
| --- | --- |
| Technical or analytical task and result | Independent experiment reproduction, line-by-line code & protocol review, zero-trust recomputation audits (`phase2-audit.json` covering 195 historical rows + 196,575 timing requests; `phase2-blind-audit.json` covering 25 checkpoints + 360 blind rows, all `max_diff = 0.0`), and cross-verification of report/slide numbers against reference papers and saved evidence. |
| Actions I personally performed | Reviewed split isolation, leakage boundaries, and model-selection invariants; executed independent recomputation audits from raw `best.pt` checkpoints and Clean Val gates; verified submission deliverable digests and metric consistency across report, slides, and CSV/JSON evidence. |
| Artifact path and section | `scripts/audit_round27.py` (`audit_training_runs`, `audit_evaluation`, `audit_timing`), `scripts/audit_blind_round27.py` (`audit_blind_evaluation`), `scripts/verify_course_submission.py`, `docs/experiments/round27/evidence/phase2-audit.json`, `docs/experiments/round27/evidence/phase2-blind-audit.json`. |
| Evidence of my involvement | Git commits `5589a6a`, `ec4ff76`, `32bcaf6`; independent audit receipts `phase2-audit-20261206.json` (`pass: true`) and `phase2-blind-audit-20261207.json` (`pass: true`). |
| Verification I personally completed | Executed `scripts.audit_round27`, `scripts.audit_blind_round27`, `python -B -m scripts.verify_course_submission` (passed: 8 deliverables, 455 historical + 360 blind rows), and `scripts.repository check --metadata-only` (835 rows / 47 reports, 2026-12-07). |
| AI assistance and review | Used Antigravity and OpenAI Codex for audit script scaffolding, slide/report formatting, and cross-checks; personally verified independent softmax/ECE/AUROC/risk@90 recomputation parity (`0.0` diff), reference paper attributions, and slide/PDF rendering. |
| Joint work and collaborator's role | Jointly reviewed the B3/Round 27 workflow, historical vs confirmatory blind scope disclosure, and final presentation with Duo Lin; Duo Lin led model training, GPU timing, and blind evaluation runs. |
| Contribution share, if the team uses shares | Task-based attribution (no percentage split; both members contributed substantive technical/analytical artifacts and jointly reviewed the full workflow). |
| Member sign-off and date | Ziheng Shao, 2026-12-07 |

Suggested evidence locations for actual attribution include [the B3 analysis](../experiments/b3-ensemble/fixed-answer.md), [member scaling](../experiments/b3-ensemble/member-scaling.md), [augmentation and scoring code](../../src/round27_mechanisms.py), [training code](../../src/round27_training.py), and [the audit implementation](../../scripts/audit_round27.py). Select the artifacts relevant to your own work.

## Team review

Both members should be prepared to explain data splits, validation-based checkpoint selection, the historical benchmark's role in method development, the two main experiments, metric definitions and inference timing. Record a timed rehearsal in [the rehearsal log](rehearsal-log.md).

Joint review date and both members' confirmation: 2026-12-07 — Confirmed by Duo Lin and Ziheng Shao.
