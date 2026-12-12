# Presentation Rehearsal Log

Record rehearsals that actually took place. The empty table indicates that a timed rehearsal has yet to be recorded. The slide outline gives planned speaking assignments that both members should confirm during rehearsal.

| Date | Members and speaking assignments | Actual talk / Q&A duration | Slide timing and overruns | Individual questions and answers | Corrections and follow-up |
| --- | --- | --- | --- | --- | --- |

## Rehearsal checklist

- [ ] Compare the current PDF with the PowerPoint's 11 visible slides and eleven hidden Q&A slides.
- [ ] On slide 2, state the RQ first: can one model identify unreliable predictions under corruption as well as a three-member ensemble using one forward pass? Explain that clean CIFAR-10 is used for training, clean CIFAR-10 validation selects checkpoints and calibrates scoring, and CIFAR-10-C is used only for testing. On slide 2/A9, explain unchanged labels, repeated test originals, the two corruption groups and severities 1/3/5. On slide 8, distinguish a corrected class from an incorrect class rejected by the combined score.
- [ ] Check the B3 fixed-answer comparison and the five-seed Round 27 results against their evidence.
- [ ] Explain Clean-APR's training contribution and SIRC-Norm's incremental error-ranking contribution; distinguish its AUROC intervals above zero from risk@90 intervals crossing zero.
- [ ] Explain CE, soft-label RegMixup and correctness ranking, the 50/50 auxiliary loss replacement, and the separation of SAM/SWA from SIRC inference scoring.
- [ ] Explain why Animal-10N / Food-101N need dataset-specific noisy-label training and remain outside the verified project scope.
- [ ] Explain A8's separate CIFAR-10N retraining, noisy Train/Val labels, 1.0/0.2 loss weights, +2.02 pp paired gain and two-seed interval crossing zero; do not claim cross-dataset generalization.
- [ ] Jump to A10 (page 21) only if asked about APR ratio/weight. Explain that B matches the main training recipe, but this later one-seed, 40-epoch run has no SWA or SIRC. Its fixed Gaussian validation view is separate from official CIFAR-10-C testing; no full-budget optimum or cross-seed significance is established.
- [ ] Use A11 (page 22) to explain full-population ECE15 and condition/seed averaging. SIRC preserves classifier probabilities and cannot itself improve ECE. Distinguish the original blind test from the later frozen-model replay and disclose threshold-adjacent numerical count changes.
- [ ] Point to the red/green interfaces in the SURE architecture and follow the training/inference paths in the method diagram.
- [ ] Explain how historical CIFAR-10-C results informed method development and phase promotion.
- [ ] Explain risk@90, fixed deployment thresholds, paired intervals and the CPU-to-CPU GPU timing boundary.
- [ ] Time the current 726-word script, including spoken numbers, pointing and handoff, against the seven-minute allowance; keep the slide-two RQ/protocol within its 45-second slot and the slide-four RegMixup/Gaussian comparison within its 40-second slot. The 6:40 plan is a target, not a recorded rehearsal. Reserve three minutes for Q&A.
- [ ] Ask each member at least one individual question about the full workflow and their own artifact.
- [ ] Record unresolved questions and revisions.

## Recording

Append one row per rehearsal, including interrupted attempts and their follow-up. After reviewing the record, each member can reference their actual rehearsal and review work in [the contribution record](individual-contributions.md).
