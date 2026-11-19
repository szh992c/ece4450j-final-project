# Recognizing unreliable image predictions

ECE4450J B3 project proposal, November 17, 2026. Duo Lin (524370910195) and Ziheng Shao (524370910255).

## Question and data

An image classifier can give the wrong label with high confidence. We ask whether a small model, trained to recognize correct and incorrect predictions, can identify these mistakes better than the classifier's confidence alone. We then test whether training this error detector with altered images helps it handle image changes. We also combine three separately trained classifiers and measure the improvement and extra running cost. [1][2]

We use public CIFAR-10 images with ten class labels. With seed 42, we split the training set by class into 40,000 images for the classifier, 6,000 for the error detector, and 4,000 for validation, with no overlap. Testing uses 10,000 clean images and their CIFAR-10-C versions with Gaussian noise, motion blur, fog or JPEG compression at severity levels 1, 3 and 5: 12 settings. [3] Known labels let us compare mistakes on the same images. This dataset cannot show whether human review helps or whether the system handles every possible image change.

## Methods and two experiments

We train a ResNet-18 image classifier from scratch on 32 x 32 images for 200 passes through the training data (epochs). We select its weights using validation only. The simple comparison methods use its highest class probability (MSP) or the gap between its two highest raw class scores (Margin).

Our error detector uses Logistic Regression, a small model that combines four numbers: MSP, Margin, the spread of class probabilities (entropy), and the length of the classifier's internal image summary, a vector of 512 numbers. We scale these inputs using clean training data and penalize large coefficients (L2 regularization). It assigns a score estimating whether the classifier's label is correct; it keeps that label unchanged.

1. Compare ways to identify mistakes. Keep the classifier and images fixed, then compare MSP, Margin and the learned score. Separately, average the class probabilities from three independently initialized ResNet-18 models with the same split and 200-epoch budget per model (a deep ensemble). Recompute the combined labels and mistakes, and report accuracy changes and the cost of running three models.
2. Test whether altered training images help. Train the detector on clean images alone or on clean images plus simulated noise, blur and brightness changes. Keep the original images, scaling, coefficient penalty and total training weight per original image fixed. Label each altered image by whether the classifier gets it right. Also remove the internal-vector length to test whether this input helps.

Our main measure is how well each score separates wrong and correct predictions (error-detection AUROC). We also report accuracy and how closely confidence matches the observed fraction of correct predictions (ECE, 15 bins). We rank images by their scores and plot the error rate as we keep fewer predictions (risk-coverage curve). We report the curve's area (AURC) and the error rate among the most trusted 90% (risk@90). We also choose a cutoff on clean validation to keep about 90%, then freeze it for testing. Each corrupted setting has equal weight in the average. Resampling the same original images across methods gives uncertainty estimates (paired bootstrap).

The original two experiments are complete under rules fixed before testing. The ensemble comparison reuses previously examined test data, so it provides a historical comparison with no new independent test. We do not tune parameters on test results and report findings even when a method does not improve performance.

## Roles and deliverables

| Member / student ID | Proposed responsibility, subject to team confirmation |
| --- | --- |
| Duo Lin / 524370910195 | Data split, classifier and ensemble training, data exploration and source checks |
| Ziheng Shao / 524370910255 | Reliability models, statistical checks, corruption examples and reproduction |

Both members will check the results and prepare to explain the full workflow. Deadlines: proposal November 17; baseline checkpoint December 1; seven-minute presentation plus three-minute Q&A December 15 or 17; report, code, reproduction steps and AI-use statement December 20. Actual contributions and human checks will be recorded separately from these proposed roles.

[1] MSP: Hendrycks & Gimpel, https://arxiv.org/abs/1610.02136 . [2] Deep Ensembles: Lakshminarayanan et al., https://arxiv.org/abs/1612.01474 . [3] CIFAR-10-C data: https://zenodo.org/records/2535967 .
