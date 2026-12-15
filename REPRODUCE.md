# Reproduction guide

This repository contains the source code, evaluation entry points, compact saved evidence, and reproduction metadata for the final project. Large datasets and model checkpoints are intentionally not included in the source package; follow the data links below and restore checkpoints only if full training or GPU replay is needed.

## Environment

Use Python 3.11. Install a PyTorch and torchvision build suitable for your CPU or CUDA device first, then install the pinned project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.repository check --metadata-only
```

The reported GPU timings and full training runs originally used a GeForce RTX 5070 Ti Laptop GPU. Saved-evidence checks do not require a GPU.

## Quick verification

From the repository root, verify report PDF hashes, Round 27/28 metric aggregates, Round 29 statistics, the five-seed APR mechanism diagnostic, the alpha-distribution ablation, and report tables without rerunning models:

```powershell
python -B -m scripts.verify_course_submission --report-only
```

The full submission check additionally validates the 19-page Group 2 PPTX, its PDF export, and the native tables/charts against saved evidence:

```powershell
python -B -m scripts.verify_course_submission
```

Both checks work from the repository root or from the extracted source-code package because the package includes the compact evidence and render receipt they read. Neither check reruns model evaluation.

To rebuild the source-code submission ZIP without datasets, weights, or per-image predictions:

```powershell
python -B -m scripts.build_source_submission
```

## Data

- Download CIFAR-10 from the [official archive](https://www.cs.toronto.edu/~kriz/cifar.html) and extract the Python batches under `data/cifar-10-batches-py`.
- Download CIFAR-10-C from [Zenodo](https://zenodo.org/records/2535967). The checksum-verifying downloader can prepare the full archive or only the selected slices:

```powershell
python -m scripts.download_cifar10c --full-archive
python -u -m scripts.download_cifar10c --source-file data/cifar10-c/source.json --corruptions shot_noise,defocus_blur,frost,elastic_transform --output-name cifar10-c-blind
```

For the Appendix A CIFAR-10N extension, the Round 29 runner can fetch the official labels:

```powershell
python -m scripts.rounds.round29.run_noise_round29 prepare --dataset cifar10n --download
```

Do not use CIFAR-10-C for model selection. Clean CIFAR-10 training and clean validation are used for training, checkpoint selection, and score calibration; CIFAR-10-C is used only for the historical development and single-shot confirmatory test sets.

## Saved results and replay

Start with the compact evidence under `docs/experiments/round27/evidence/`. The [course reproduction checklist](docs/course/reproduction-checklist.md) gives the complete ordered workflow, including B3 cache replay, Round 27 phases, blind evaluation, and independent audits. Full retraining requires the Round 14 split and initialization metadata, the original checkpoints, and the local run directories listed there.

The main reported comparison uses five paired seeds (`142`, `242`, `342`, `442`, `542`) and MSP scoring. Historical development contains 12 CIFAR-10-C conditions; the confirmatory New set contains 12 different conditions. The APR sensitivity table is a separate single-seed, 40-epoch pilot and does not establish a full-budget optimum.

The mechanism diagnostic reuses the frozen SURE and SURE + APR checkpoints on clean validation only. It compares clean inputs with amplitude swap, half amplitude mixing, and phase swap; it is a post-hoc diagnostic, not a causal proof. The alpha-distribution pilot reuses the existing Uniform baseline (`B`, seed 142) and retrains Truncated Normal and Beta(0.5, 0.5) with the same 40-epoch recipe, RNG stream, partners, crops and flips.

## Full experiment order

1. Install the environment and prepare CIFAR-10 and CIFAR-10-C as described above.
2. Restore the Round 14 split/initialization inputs and Round 16 reference artifacts listed in the reproduction checklist.
3. Replay the saved B3 baseline decisions, then run Round 27 Phase 1 and Phase 2:

   ```powershell
   python -m scripts.replay_b3_ensemble --output outputs/course-b3-replay
   python -m scripts.analyze_b3_fixed_answer --output outputs/course-b3-fixed-answer
   python -B -m scripts.run_phase1_round27
   python -B -m scripts.run_phase2_round27
   ```

4. Audit the restored Phase 2 run, download the confirmatory slices, and run the single-shot blind evaluation and audit:

   ```powershell
   python -B -m scripts.audit_round27 --runs outputs/experiments/round27/runs/phase1-20261205 outputs/experiments/round27/runs/phase2-20261206 --eval-dir outputs/experiments/round27/runs/phase2-eval-20261206 --timing-dir outputs/experiments/round27/runs/phase2-timing-20261206 --output outputs/experiments/round27/runs/phase2-audit-replay.json
   python -u -m scripts.download_cifar10c --source-file data/cifar10-c/source.json --corruptions shot_noise,defocus_blur,frost,elastic_transform --output-name cifar10-c-blind
   python -u -m scripts.eval_blind_round27
   python -u -m scripts.audit_blind_round27
   ```

5. Run the separate APR share/weight pilot after the main study:

   ```powershell
   python -u -m scripts.rounds.round27.run_apr_ablation --output outputs/experiments/round27/runs/apr-ablation-v1-20261212-final --stage all
   ```

6. Recompute the APR mechanism diagnostic from the frozen checkpoints and clean validation split:

   ```powershell
   python -B -m scripts.analyze_apr_mechanism_round27
   ```

7. Run the alpha-distribution pilot after the Uniform `B` run exists. Uniform is reused; only Truncated Normal and Beta(0.5, 0.5) are trained for 40 epochs:

   ```powershell
   python -u -B -m scripts.rounds.round27.run_alpha_distribution_ablation --output outputs/experiments/round27/runs/apr-alpha-distribution-repro --stage all
   ```

   The saved run used `outputs/experiments/round27/runs/apr-alpha-distribution-v1-20261215-final`. Its compact results are under `docs/experiments/round27/evidence/apr-alpha-distribution-*`, with the design and limits in `docs/experiments/round27/apr-alpha-distribution-results.md`.

8. The report's CIFAR-10N appendix uses the separate Round 29 runner. Its preparation, smoke, training, evaluation and report commands are listed in `scripts/rounds/round29/README.md`; CIFAR-10N-only evaluation uses `scripts.rounds.round29.evaluate_dataset` and `audit_dataset`.

9. Rebuild or verify the course files with `scripts.build_course_pdfs`, `scripts.render_presentation_native` and `scripts.verify_course_submission`. The exact prerequisites and output paths are in the reproduction checklist.
