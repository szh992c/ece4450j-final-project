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

This standard-library command verifies saved metric aggregates, high-confidence counts and the deliverable manifest. It can run with Python 3.11 before installing the model dependencies. It checks 455 historical metric rows (seven methods, five seeds, 13 conditions) and 360 confirmatory blind metric rows (six methods, five seeds, 12 unseen conditions). The saved full-model audits separately record 195 historical and 360 blind recomputed rows.

```powershell
python -B -m scripts.verify_course_submission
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

## 4. Build the English submission PDFs and slides

Report generation uses ReportLab and pypdf with the Windows fonts referenced by the build script. The current report includes the separately retrained CIFAR-10N Worst extension in Appendix A (pages 11–12). The current deck has 19 slides: 11 main and eight hidden appendix slides. Its latest revision uses a PPT Master native round trip to edit the dataset-scope statement and navigation, and append A8; the other 16 pages retain source slide content. The JavaScript builder can also read the current 19-slide source and preserve A8 while rebuilding the main slides. Use fresh output paths for each build. Compare rendered figures, tables, text and notes with the sources before replacing indexed files.

```powershell
python -B -m scripts.build_course_pdfs --output outputs/course-pdf-rebuild --sources final-report ai-use-statement individual-contributions baseline-checkpoint
$runtimeRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Get-Command pdftoppm).Source))))
& "$runtimeRoot/node/bin/node.exe" --check scripts/build_round27_english_presentation.mjs
& "$runtimeRoot/node/bin/node.exe" scripts/build_round27_english_presentation.mjs --runtime-root $runtimeRoot --output outputs/course-ppt-rebuild/presentation-final.pptx
python -B -m scripts.render_presentation_native --input outputs/course-ppt-rebuild/presentation-final.pptx --output outputs/course-ppt-render --slides 19
```

The runtime-root command assumes the bundled Poppler layout `dependencies/native/poppler/Library/bin/pdftoppm.exe`. If using a separate Poppler installation, supply the actual bundled `dependencies` directory as `--runtime-root`. The historical Python builder remains available for older revisions; current speaker notes come from the Markdown script.

### Rebuild the CIFAR-10N appendix revision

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
