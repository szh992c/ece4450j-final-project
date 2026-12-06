# Reproduction Checklist

## 1. Prepare the environment and data

From the repository root, use Python 3.11 and install the appropriate PyTorch and Torchvision build before the pinned project dependencies. The original timed runs used CUDA on a GeForce RTX 5070 Ti Laptop GPU.

```powershell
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

With the original B3 decision caches and verified audit directory available, replay the B3 comparison and fixed-answer analysis without training or GPU inference. Choose fresh output directories.

```powershell
python -m scripts.replay_b3_ensemble --output outputs/course-b3-replay
python -m scripts.analyze_b3_fixed_answer --output outputs/course-b3-fixed-answer
```

## 3. Reproduce the Round 27 experiments

The full chain requires CUDA, local datasets, the Round 14 split and initialization files, and the saved Round 16 reference checkpoints and decision caches. The [Round 16 setup and runner](../experiments/round16/README.md) and [Round 27 protocol](../experiments/round27/plan.md) describe these inputs. The lightweight repository evidence supports review of the reported numbers. Full replay requires restoring or rebuilding the run directories.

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

## 4. Build the English submission PDFs and slides

Report generation uses ReportLab and pypdf with the Windows fonts referenced by the build script. Slide generation uses Python, Pillow, pywin32 and desktop PowerPoint on Windows. Use fresh output paths for each build. Compare the rendered figures, tables, text and notes with the sources before replacing the indexed files.

```powershell
python -B -m scripts.build_course_pdfs --output outputs/course-pdf-rebuild --sources final-report ai-use-statement individual-contributions baseline-checkpoint
python -B -m scripts.build_round27_english_presentation --output outputs/course-ppt-rebuild/presentation-final.pptx
python -B -m scripts.render_presentation_native --input outputs/course-ppt-rebuild/presentation-final.pptx --output outputs/course-ppt-render --slides 16
```
