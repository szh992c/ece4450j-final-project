# Presentation Rehearsal Log

Record rehearsals that actually took place. The empty table indicates that a timed rehearsal has yet to be recorded. The slide outline gives planned speaking assignments that both members should confirm during rehearsal.

| Date | Members and speaking assignments | Actual talk / Q&A duration | Slide timing and overruns | Individual questions and answers | Corrections and follow-up |
| --- | --- | --- | --- | --- | --- |

## Rehearsal checklist

- [ ] Compare the current PDF and PPTX with the 19-page Group 2 deck: 12 main slides and visible appendices A1-A7, with no hidden pages.
- [ ] On slide 2, state the question and evaluation protocol: clean CIFAR-10 training, clean validation for checkpoint selection, CIFAR-10-C only for evaluation, and Risk@90 over the 9,000 most confident predictions.
- [ ] On slides 3 and 8, explain the SURE baseline, the APR training change and the five-seed New results. Disclose that Development informed method and extension decisions, while New was evaluated once after freezing models and gates.
- [ ] On slides 4-6, explain the SURE training batch, soft-label RegMixup, the Fourier amplitude-phase change and why only the auxiliary batch changes. Emphasize one forward pass at inference.
- [ ] On slide 9, distinguish a corrected class from an incorrect class rejected by the confidence cutoff using the two truck cases.
- [ ] On slide 10, explain the six-setting APR share/weight pilot: one seed, 40 epochs, one Gaussian validation view, and no full-budget or cross-seed optimum claim.
- [ ] On slide 11, explain the inference-cost comparison and that timing includes the CPU-GPU round trip.
- [ ] Use A1-A4 for the main table, per-corruption Risk@90, timing and paired intervals; use A5-A7 for the training batch, Fourier reconstruction and split.
- [ ] Explain the report's separate CIFAR-10N Worst appendix when asked about label noise: two seeds, SURE + APR 84.160% versus SURE 82.140%, and a paired t interval crossing zero. Animal-10N remains unverified.
- [ ] Explain the limitations: one backbone, eight corruption types, shared test originals, Development-based method decisions, fixed-condition ranking, and no deployment-mixture guarantee.
- [ ] Time the actual rehearsal against the seven-minute talk allowance and reserve three minutes for Q&A. Do not record a duration unless it was measured.
- [ ] Ask each member at least one individual question about the full workflow and their own artifact.
- [ ] Record unresolved questions and revisions.

## Recording

Append one row per rehearsal, including interrupted attempts and their follow-up. After reviewing the record, each member can reference their actual rehearsal and review work in [the contribution record](individual-contributions.md).
