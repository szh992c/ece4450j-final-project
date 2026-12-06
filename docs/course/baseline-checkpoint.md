# Baseline Checkpoint

ECE4450J Final Project, Track B3. November 15, 2026. Team details updated November 18, 2026.

Duo Lin (524370910195) and Ziheng Shao (524370910255)

## Split and working baseline

The seed-42 stratified split partitions the original CIFAR-10 training images into 40,000 classifier-training, 6,000 reliability-training and 4,000 validation images. The saved indices are mutually exclusive. A CIFAR-adapted ResNet-18 trained from scratch for 200 epochs. Clean validation accuracy selected epoch 194. Reloading that checkpoint reproduced validation accuracy of 95.50% (3,820 of 4,000 correct). The frozen classifier produced logits and 512-dimensional pooled features in evaluation mode. On the separate reliability-training split it classified 5,704 of 6,000 images correctly (95.0667%).

## Preliminary validation results

Table 1. Development-stage metrics measured on the 4,000 validation images.

| Method | Error AUROC | AURC | ECE |
| --- | --- | --- | --- |
| MSP | 0.926354 | 0.006473 | 2.3124% |
| Margin | 0.930876 | 0.005704 | -- |
| DOCTOR-alpha | 0.926796 | 0.006454 | -- |
| Entropy | 0.926526 | 0.006532 | -- |
| RM-Clean | 0.932187 | 0.005655 | 1.1417% |
| RM-NoNorm | 0.932260 | 0.005646 | 1.1493% |

RM-Clean's AUROC improvement was smaller over Margin than over MSP. At 90% coverage, MSP, Margin and both reliability models each accepted 42 wrong predictions. Removing the feature norm had little effect in this preliminary comparison. The logistic regressions used a StandardScaler fitted on the 6,000 reliability-training records, L2 regularization with C = 1 and the lbfgs solver. The four- and three-feature fits converged in 22 and 19 iterations, respectively.

## Risks and follow-up

The small validation gains needed an independent test. The planned next steps were a matched-weight augmentation comparison and a frozen test protocol. On November 17, two additional ensemble members finished 200 epochs each and achieved 95.475% and 95.375% at their best checkpoints on the same clean validation split. Their test comparison appears in the final report.

## Reproduction

The historical development pipeline uses src.evaluate_baselines and src.train_reliability. The saved seed-42 classifier is in outputs/train-20261114-154340-749171/best.pt. The saved reliability model is in outputs/rm-clean-mvp-20261114-212830-479925/models.joblib. See the course README for environment and data access and docs/experiments/b3-ensemble for the later comparison and evidence.
