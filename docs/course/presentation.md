# IntroML Final Project Presentation (English)

Updated: 2026-12-08 | Format: **11 Main Slides (7:00) + 7 Hidden Q&A Appendix Slides (3:00 Q&A)** | Team: Lin Duo (`524370910195`), Shao Ziheng (`524370910255`) | Native File: `deliverables/presentation-final.pptx` (`deliverables/presentation.pdf`)

## Talk Pacing & Division (7 Minutes Total)

- **Part I — Problem, Protocol, Baselines & Bottleneck Method (Slides 1–6, ~3:35 | Lin Duo)**:
  - Slide 1 (`0:25`): Title, Core Claim & Headline Metrics (`1x` Single Model vs `3x` Ensemble)
  - Slide 2 (`0:35`): Problem Motivation & High-Confidence Corruption Failures (`r27-corruption-cases-en.png`)
  - Slide 3 (`0:30`): Clean train/validation split (`38,992 / 3,901`), proposal revisions and the historical CIFAR-10-C benchmark used in the phase promotion decision
  - Slide 4 (`0:35`): Course B3 Baseline: What 3-Member Deep Ensemble Buys (Disagreement `14.12%` vs Unanimous `0.37%`) & Its `3x` Cost
  - Slide 5 (`0:45`): SURE reproduction and the observed performance gap between motion blur and Gaussian noise (`r27-sure-paradox-en.png`)
  - Slide 6 (`0:45`): Proposed Solution: `M1 Clean-APR` + `M2 SIRC-Norm` (`0` extra test passes) & `M3` Ablation (`r27-method-diagram-en.png`)
- **Part II — Quantitative Results, GPU Efficiency, Error Boundaries & Conclusion (Slides 7–11, ~3:25 | Shao Ziheng)**:
  - Slide 7 (`0:45`): Main 5-Seed Results & Paired Stratified Bootstrap CIs (`r27-corruption-comparison.png`)
  - Slide 8 (`0:40`): End-to-End RTX 5070 Ti GPU Latency Pareto Frontier (`2.42x` Faster, `3.14x` Throughput) & `M3` Trade-Off (`r27-latency-pareto.png`)
  - Slide 9 (`0:35`): Error Mechanism & High-Confidence Safety (`hc95` `22.73% -> 11.70%` on `gaussian_noise-3`) + High-Noise Phase Boundary
  - Slide 10 (`0:30`): Limitations, Clean Trade-Off (`-0.166 pp`), Fixed Threshold vs Ranking & Scope Validity Threats
  - Slide 11 (`0:25`): Conclusion, Independent Recomputation Audit (`0.0` Diff) & Reproducibility Package
  - `0:30` buffer for transitions or overrun. Confirm pacing in a timed rehearsal.
- **Hidden Appendix for Q&A (Slides 12–16, `Hidden = True` in PowerPoint Show Mode, Included in `presentation.pdf`)**:
  - Appendix A1 (Slide 12): Phase 0 Zero-Training SIRC Gate Ablation (`SIRC-Norm` vs rejected `SIRC-Centroid`)
  - Appendix A2 (Slide 13): Complete 12-Condition Per-Corruption & Severity Quantitative Table
  - Appendix A3 (Slide 14): B3 Course Baseline Fixed-Answer Decomposition (`B - A = -0.7225 pp`) & Member Scaling Context
  - Appendix A4 (Slide 15): Negative Diagnostics Archive (`Rounds 18-26` & `M3 FriendlyLookSAM + CRL=0`)
  - Appendix A5 (Slide 16): Compute Budget, Hardware Measurement Contract & Audit Invariants (`phase2-audit-20261206.json`)
  - Appendix A6 (Slide 17): Confirmatory Single-Shot Blind Evaluation (12 Unseen Conditions, `phase2-blind-audit-20261207.json`)
  - Appendix A7 (Slide 18): Comparison with `SURE+` (2026) & Round 28 Post-Hoc Orthogonal Ablation (`round28-audit.json`)

## Slide Visual & Audit Guarantees

- All plots and tables strictly match `docs/experiments/round27/evidence/` (`phase2-summary.json`, `phase2-timing-summary.json`, `phase2-audit.json`, `phase2-blind-summary.json`, `phase2-blind-audit.json`), `docs/experiments/round27/phase0-sirc-results.md`, `phase1-results.md`, `outputs/course-materials/case-study-20261206.json`, and `docs/experiments/b3-ensemble/results.md`.
- Real CIFAR-10 / CIFAR-10-C sample inspection figure (`assets/r27-corruption-cases-en.png`) executes actual `seed 142` checkpoints (`#50003`, `#50089`, `#50028`, `#50026`) without synthetic editing.
