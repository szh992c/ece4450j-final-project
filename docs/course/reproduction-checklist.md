# Reproduction Checklist

## 1. Prepare the environment and data

From the repository root, use Python 3.11 and install the appropriate PyTorch and Torchvision build before the pinned project dependencies. The original timed runs used CUDA on a GeForce RTX 5070 Ti Laptop GPU.

Activate the project environment first. The original machine uses the Conda environment ece4450j. A shell's default Python and the local .venv may point to another environment.

```powershell
conda activate ece4450j
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.repository check --metadata-only
```

- [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html). Extract the official Python batches under data/cifar-10-batches-py. Keep the original training and test order.
- [CIFAR-10-C](https://zenodo.org/records/2535967) is distributed under CC BY 4.0. Put labels.npy and the four official arrays gaussian_noise.npy, motion_blur.npy, fog.npy and jpeg_compression.npy under data/cifar10-c. The full-archive downloader verifies the published checksum. Use it for initial setup because it writes the dataset files.
- The original B3 protocol uses a 40,000 / 6,000 / 4,000 image split (seed 42) and 200 epochs per member (seeds 42, 43 and 44). The later Round 27 protocol uses the inherited 38,992 / 3,901 group-isolated split and 200 epochs per seed (142, 242, 342, 442 and 542). Keep the saved split and initialization artifacts at the paths used by the replay and training scripts.

```powershell
python -m scripts.download_cifar10c --full-archive
```

## 2. Check the saved results

Start with the [five-seed metrics CSV](../experiments/round27/evidence/phase2-metrics.csv), [evaluation summary](../experiments/round27/evidence/phase2-summary.json), [timing summary](../experiments/round27/evidence/phase2-timing-summary.json) and [audit receipt](../experiments/round27/evidence/phase2-audit.json). The CSV has per-seed and per-condition totals. The summaries hold equal-weight means and paired intervals. The B3 comparison is recorded in the [ensemble results](../experiments/b3-ensemble/results.md) and [fixed-answer analysis](../experiments/b3-ensemble/fixed-answer.md).

The report-only command verifies saved metric aggregates, high-confidence counts, report Tables 6-8, 13 and 14, the five-seed APR mechanism diagnostic, the alpha-distribution contrasts, Appendix A statistics and the three report PDF hashes. It can run with Python 3.11 before installing the model dependencies. It checks 455 historical metric rows (seven methods, five seeds, 13 conditions), 360 confirmatory blind metric rows (six methods, five seeds, 12 unseen conditions), 40 mechanism-diagnostic rows and the three alpha-distribution runs. The saved full-model audits separately record 195 historical and 360 blind recomputed rows.

```powershell
python -B -m scripts.verify_course_submission --report-only
```

With the original B3 decision caches and verified audit directory available, replay the B3 comparison and fixed-answer analysis without training or GPU inference. Choose fresh output directories.

```powershell
python -m scripts.replay_b3_ensemble --output outputs/course-b3-replay
python -m scripts.analyze_b3_fixed_answer --output outputs/course-b3-fixed-answer
```

## 3. Reproduce the Round 27 experiments

The full chain requires CUDA, local datasets, the Round 14 split and initialization files, and the saved Round 16 reference checkpoints and decision caches. The [Round 16 setup and runner](../experiments/round16/README.md) and [Round 27 protocol](../experiments/round27/plan.md) describe these inputs. The lightweight repository evidence supports review of the reported numbers. Full replay requires restoring or rebuilding the run directories.

Preserve these paths relative to the repository root when distributing the original-run prerequisites. Group g is 1 through 5 and principal seed s is 142, 242, 342, 442 or 542, respectively.

| Runtime input | Required path |
| --- | --- |
| Group-isolated split, original pixels, labels, groups and source bindings | outputs/experiments/round14/runs/sources-20261121, including split-manifest.json, manifest.json, summary.json, cifar-pixels.npy and cifar-origins.npz |
| Initialization records and three-member reference weights | outputs/experiments/round14/runs/pipelines-20261121/group-g/main-s/config.json and best.pt, aux-A-(s+1)/best.pt and aux-B-(s+2)/best.pt |
| Original SURE reference weights | outputs/experiments/round16/runs/training-20261125/seed-s/best.pt |
| Reference decisions for clean and 12 corruption conditions | outputs/experiments/round16/runs/comparison-20261126/evaluation/domain/group-g, including MSP-decisions.npz, Deep Ensemble-decisions.npz and SURE-decisions.npz |
| Saved Round 27 model replay | outputs/experiments/round27/runs/phase1-20261205 and phase2-20261206, including each sure_apr-seed-s run's config.json, history.json, summary.json and best.pt |
| Saved evaluation and timing audit | outputs/experiments/round27/runs/phase2-eval-20261206 and phase2-timing-20261206 |

The source bindings verify file hashes. Keep the source directory's manifest and referenced files together. The small frozen split and seed-initialization metadata (`split-manifest.json`, `manifest.json`, `summary.json`, `cifar-origins.npz`, and the 15 `pipelines-20261121/group-g/*/config.json` files, ~2.45 MB total) are tracked directly in Git so training can run from a fresh clone once CIFAR-10 is present; large binary files (`cifar-pixels.npy` 227 MB, `best.pt` checkpoints, and Round 16 `.npz` caches) exceed GitHub's 100 MB per-file limit and are distributed separately as runtime binary prerequisites. The historical ZIPs under outputs/course-materials predate Round 27. A relocated full-model run has yet to be verified.

Run the two-seed phase before the five-seed phase. Phase 1 compares Clean-APR with the training-speed ablation. Phase 2 loads Phase 1, trains the remaining three Clean-APR seeds, then runs evaluation, timing and the audit. The optional Phase 0 gate experiment uses the archived SURE models.

```powershell
# Optional Phase 0
python -B -m scripts.eval_sirc_round27 --output outputs/course-r27-phase0
python -B -m scripts.run_phase1_round27
python -B -m scripts.run_phase2_round27
```

To recompute the archived Phase 2 result without retraining, run the audit against the existing checkpoints, evaluation and timing files. This reruns locked-model evaluation and re-aggregates the saved timings. Use a fresh output filename.

```powershell
python -B -m scripts.audit_round27 `
  --runs outputs/experiments/round27/runs/phase1-20261205 outputs/experiments/round27/runs/phase2-20261206 `
  --eval-dir outputs/experiments/round27/runs/phase2-eval-20261206 `
  --timing-dir outputs/experiments/round27/runs/phase2-timing-20261206 `
  --output outputs/experiments/round27/runs/phase2-audit-replay.json
```

To fetch the unseen confirmatory blind slices (`shot_noise`, `defocus_blur`, `frost`, `elastic_transform`) and run the single-shot blind evaluation and audit:

```powershell
python -u -m scripts.download_cifar10c --source-file data/cifar10-c/source.json --corruptions shot_noise,defocus_blur,frost,elastic_transform --output-name cifar10-c-blind
python -u -m scripts.eval_blind_round27
python -u -m scripts.audit_blind_round27
```

The mechanism diagnostic reloads five frozen SURE checkpoints and their paired SURE + APR checkpoints, then compares clean, amplitude-swap, half-amplitude-mix and phase-swap views on the 3,901 clean validation images. It does not train or access a test set:

```powershell
python -B -m scripts.analyze_apr_mechanism_round27
```

The alpha-distribution pilot reuses run B as Uniform and trains only Truncated Normal and Beta(0.5, 0.5) for 40 epochs each. It requires the restored Round 27 B run plus the same CUDA, data and initialization prerequisites as the six-cell ablation:

```powershell
python -B -m unittest tests.test_round27_alpha_ablation -v
python -u -B -m scripts.rounds.round27.run_alpha_distribution_ablation --output outputs/experiments/round27/runs/apr-alpha-distribution-repro --stage all
```

The saved run is `outputs/experiments/round27/runs/apr-alpha-distribution-v1-20261215-final`; compact evidence is published under `docs/experiments/round27/evidence/apr-alpha-distribution-*` and interpreted in [the result note](../experiments/round27/apr-alpha-distribution-results.md).

## 4. Build the English submission PDFs and slides

Report generation uses ReportLab and pypdf with the Windows fonts referenced by the build script. The current report includes the mechanism diagnostic, alpha-distribution pilot and the separately retrained CIFAR-10N Worst extension in Appendix A (pages 12-13). The current deck is the supplied 19-page Group 2 PPTX, with 12 main slides and visible appendices A1-A7. Export the 19-page PDF with `scripts/render_presentation_native.py`; this read-only workflow records each rendered page, the PDF hash, and the source-file hash. The historical deck-builder workflows below are retained for prior-version recovery and are not needed to reproduce the current Group 2 deck. Use fresh output paths for each build and compare rendered figures, tables, and text with the source before replacing indexed files.

```powershell
python -B -m scripts.build_course_pdfs --output outputs/course-pdf-rebuild --sources final-report ai-use-statement individual-contributions baseline-checkpoint
python -B -m scripts.render_presentation_native --input docs/course/deliverables/presentation-final.pptx --output outputs/group2-ppt-render --slides 19
```

Then copy `outputs/group2-ppt-render/presentation.pdf` to `docs/course/deliverables/presentation.pdf` and update `docs/course/deliverables/manifest.json` with the new byte count, SHA-256, page count, and render receipt. The render command opens PowerPoint read-only and does not modify the source PPTX.

### Historical deck-builder workflows

These workflows reproduce prior 18-22 page decks. They are useful for provenance recovery, not current-deck regeneration.

#### Rebuild the CIFAR-10N appendix revision

The following reproduces the appendix addition from the previous 18-slide source in Git commit `6f4141d`, using the installed `ppt-master` skill (Python with python-pptx and its SVG dependencies). The appendix builder reads the saved Round 29 result and independent audit, checks their statistics, updates the report source and current script, and writes the two edited pages, A8 and its notes in the imported workspace. It does not train or evaluate models. This workflow adds A8 once; use the previous source below, not the already extended 19-slide deck. The original local archive remains available under `outputs/course-materials/cifar10n-appendix-20261212/previous-deliverables/`, but is not required from a Git clone.

```powershell
$pptSkill = 'C:/Users/ld/.codex/skills/ppt-master'
python -c "from pathlib import Path; import subprocess; p=Path('outputs/course-appendix-source/presentation-final.pptx'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(subprocess.check_output(['git','show','6f4141d:docs/course/deliverables/presentation-final.pptx']))"
python "$pptSkill/scripts/pptx_to_svg.py" outputs/course-appendix-source/presentation-final.pptx -o outputs/course-appendix-rebuild --inheritance-mode both --roundtrip
python -B -m scripts.append_cifar10n_course_results --workspace outputs/course-appendix-rebuild
python "$pptSkill/scripts/svg_authoring_view.py" outputs/course-appendix-rebuild/authoring-svg-flat --refresh-summary
python "$pptSkill/scripts/svg_quality_checker.py" outputs/course-appendix-rebuild --roundtrip --json
python "$pptSkill/scripts/svg_to_pptx.py" outputs/course-appendix-rebuild --roundtrip --native-charts-and-tables --primary-language en-US
# Use the exact PPTX path printed by the exporter.
python -B -m scripts.render_presentation_native --input <exported-pptx> --output outputs/course-appendix-render --slides 19
python -B -m scripts.build_course_pdfs --output outputs/course-appendix-pdf --sources final-report
```

The saved [Round 29 result](../experiments/round29/evidence/cifar10n-test-results.json) and [independent audit](../experiments/round29/evidence/cifar10n-independent-audit.json) record six models, 60,000 official clean-test predictions and a paired t interval across seeds 142/242. The [experiment results](../experiments/round29/cifar10n-results.md) link per-class metrics, confusion matrices and training curves. Full checkpoint/prediction replay requires the runtime directory `outputs/experiments/round29/run-v5-speed`; its commands are in [the Round 29 runner README](../../scripts/rounds/round29/README.md). Animal remains pending. No new training, model selection or test evaluation is part of course-material rebuilding.

#### Rebuild the CIFAR-10-C overview and visual conditions

This revision uses the 19-slide source from Git commit `b551012`. The tracked 32×32 PNGs and [evidence](data/cifar10c-overview-evidence.json) allow material rebuilding without downloading data or running models. The [builder](../../scripts/add_cifar10c_presentation_overview.py) checks source PNG hashes, adds the two main-page revisions and A9, and updates slide 2's script. Omit `--use-saved-evidence` only when the official local arrays, source manifests and earlier case/decision records are present and pixel extraction is required. The historical and confirmatory sets are four types each, at severities 1/3/5; this is not evaluation on the whole corruption benchmark.

```powershell
$pptSkill = 'C:/Users/ld/.codex/skills/ppt-master'
python -c "from pathlib import Path; import subprocess; p=Path('outputs/course-overview-source/presentation-final.pptx'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(subprocess.check_output(['git','show','b551012:docs/course/deliverables/presentation-final.pptx']))"
python "$pptSkill/scripts/pptx_to_svg.py" outputs/course-overview-source/presentation-final.pptx -o outputs/course-overview-rebuild --inheritance-mode both --roundtrip
python -B -m scripts.add_cifar10c_presentation_overview --workspace outputs/course-overview-rebuild --use-saved-evidence
python "$pptSkill/scripts/svg_authoring_view.py" outputs/course-overview-rebuild/authoring-svg-flat --refresh-summary
python "$pptSkill/scripts/svg_quality_checker.py" outputs/course-overview-rebuild --roundtrip --json
python "$pptSkill/scripts/svg_to_pptx.py" outputs/course-overview-rebuild --roundtrip --native-charts-and-tables --primary-language en-US
python -B -m scripts.render_presentation_native --input <exported-pptx> --output outputs/course-overview-render --slides 20
```

Slide 8's baseline predicted classes and one-decimal confidence values were rechecked from the saved Round 16 probabilities; small raw-probability differences from the earlier case artifact are retained in the evidence rather than claimed as exact agreement. APR predictions and rejection values retain that earlier course case source; this revision performs no model inference. Cases are descriptive and do not isolate M2's contribution or establish a causal augmentation mechanism.

#### Revise only the RQ and CIFAR training/test transition

Import a 20-slide source (Git commit `ed1c818`) into a fresh native round trip for the historical RQ-only workflow below. The same builder can update only slide 2 and its notes; this mode preserves the existing roster and avoids appending A9 again. It reuses the tracked official images and performs no model training or evaluation. The [current verification](data/rq-cifar-transition-verification.json) records the rendered comparison and unchanged source pages.

```powershell
$pptSkill = 'C:/Users/ld/.codex/skills/ppt-master'
python -c "from pathlib import Path; import subprocess; p=Path('outputs/course-rq-source/presentation-final.pptx'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(subprocess.check_output(['git','show','ed1c818:docs/course/deliverables/presentation-final.pptx']))"
python "$pptSkill/scripts/pptx_to_svg.py" outputs/course-rq-source/presentation-final.pptx -o outputs/course-rq-rebuild --inheritance-mode both --roundtrip
python -B -m scripts.add_cifar10c_presentation_overview --workspace outputs/course-rq-rebuild --use-saved-evidence --rq-page-only
python "$pptSkill/scripts/svg_authoring_view.py" outputs/course-rq-rebuild/authoring-svg-flat --refresh-summary
python "$pptSkill/scripts/svg_quality_checker.py" outputs/course-rq-rebuild --roundtrip --json
python "$pptSkill/scripts/svg_to_pptx.py" outputs/course-rq-rebuild --roundtrip --native-charts-and-tables --primary-language en-US
python -B -m scripts.render_presentation_native --input <exported-pptx> --output outputs/course-rq-render --slides 20
```


#### Rebuild the APR ratio/auxiliary-weight appendix A10

Use the 20-slide source from Git commit `ed1c818`, not the current 21-slide deck. The [APR appendix builder](../../scripts/append_apr_ablation_presentation.py) verifies frozen metric/contrast hashes and independent artifact audits, recomputes accuracy and risk from counts, appends an editable six-row table and writes English notes. It preserves the existing 20 slide XML parts and notes. The matching [Q&A script](presentation.md) explains that B corresponds to the original recipe, while this later check uses one seed and 40 epochs without SWA or SIRC. The [verification receipt](data/apr-ablation-appendix-verification.json) binds evidence and records the original-page/render comparison. Rebuilding this appendix performs no training or model evaluation.

```powershell
$pptSkill = 'C:/Users/ld/.codex/skills/ppt-master'
python -c "from pathlib import Path; import subprocess; p=Path('outputs/course-apr-source/presentation-final.pptx'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(subprocess.check_output(['git','show','ed1c818:docs/course/deliverables/presentation-final.pptx']))"
python "$pptSkill/scripts/pptx_to_svg.py" outputs/course-apr-source/presentation-final.pptx -o outputs/course-apr-rebuild --inheritance-mode both --roundtrip
python -B -m scripts.append_apr_ablation_presentation --workspace outputs/course-apr-rebuild
python "$pptSkill/scripts/svg_authoring_view.py" outputs/course-apr-rebuild/authoring-svg-flat --refresh-summary
python "$pptSkill/scripts/svg_quality_checker.py" outputs/course-apr-rebuild --roundtrip --json
python "$pptSkill/scripts/svg_to_pptx.py" outputs/course-apr-rebuild --roundtrip --native-charts-and-tables --primary-language en-US
# Use the exact PPTX path printed by the exporter.
python -B -m scripts.render_presentation_native --input <exported-pptx> --output outputs/course-apr-render --slides 21
```

Verify the source and exported page XML/notes, render the exported deck with PowerPoint and compare all 20 prior pages before replacing deliverables and updating manifest hashes. A10 is hidden page 21, with 3,901 validation images and 3,511 accepted predictions per risk@90 calculation. It uses a shared fixed Gaussian validation view with sigma 0.10 in [0,1] pixels. It does not revisit the original official test results or select the original main-study recipe.


#### Reproduce the main-study ECE replay and A11

The [main remeasurement note](../experiments/round27/main-remeasurement-results.md) defines full-population ECE15, the five-seed/condition averaging and the distinction from selective risk. Model replay needs the original 25 checkpoints and source/CIFAR directories, while A11 rebuilding only needs the compact verified evidence. The [replay entry](../../scripts/remeasure_round27.py) saves each model/domain's logits and feature norm. The [independent audit](../../scripts/audit_main_remeasurement.py) rechecks 625 prediction files, 750 metric rows, 11,250 ECE bin rows and threshold-count differences. No model training, checkpoint reselection, gate fitting or new timing is part of this task. Original confirmatory conditions are already exposed, so this is not a new blind test.

```powershell
python -B -m unittest tests.test_round27_remeasurement -v
python -u -B -m scripts.remeasure_round27 --stage smoke --output outputs/experiments/round27/runs/main-remeasurement-smoke-new
python -u -B -m scripts.remeasure_round27 --stage full --output outputs/experiments/round27/runs/main-remeasurement-new
python -B -m scripts.audit_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new
python -B -m scripts.publish_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new
```

For A11, use the pre-A11 21-slide deck from `outputs/course-materials/main-metrics-20261213/previous-deliverables/presentation-final.pptx`. It contains the verified A10 appendix. From a fresh clone without that local archive, build A10 from the 20-slide `ed1c818` source using the previous section, then use that exported 21-slide deck as the source below. Do not append A11 to the already extended 22-slide deck. The [A11 builder](../../scripts/append_main_metrics_presentation.py) recomputes ECE means/SD from per-seed evidence and requires the independent audit bindings.

```powershell
$pptSkill = 'C:/Users/ld/.codex/skills/ppt-master'
python "$pptSkill/scripts/pptx_to_svg.py" <pre-a11-21-slide-pptx> -o outputs/course-main-metrics-rebuild --inheritance-mode both --roundtrip
python -B -m scripts.append_main_metrics_presentation --workspace outputs/course-main-metrics-rebuild
python "$pptSkill/scripts/svg_authoring_view.py" outputs/course-main-metrics-rebuild/authoring-svg-flat --refresh-summary
python "$pptSkill/scripts/svg_quality_checker.py" outputs/course-main-metrics-rebuild --roundtrip --json
python "$pptSkill/scripts/svg_to_pptx.py" outputs/course-main-metrics-rebuild --roundtrip --native-charts-and-tables --primary-language en-US
python -B -m scripts.render_presentation_native --input <exported-pptx> --output outputs/course-main-metrics-render --slides 22
```

The [A11 verification](data/main-metrics-appendix-verification.json) records native table values, English notes, unchanged previous 21 pages and the original/replay differences. Compare rendered pages, notes and XML before publishing new deliverables and updating manifest hashes. ECE is shown as a percentage; differences are in pp. SIRC is a risk score, not a class-probability calibration map. SD uses ddof=1 across five seed-level condition means.
