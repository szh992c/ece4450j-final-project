# Round 27 主实验关键指标重测与 ECE 复核

本次重载原正式研究的 25 份冻结权重，对五种子、干净测试集及 24 个已使用官方受扰条件重放。独立复算 750 行方法指标、11,250 行 ECE 分箱记录，保存 625 份逐图 logits／特征范数文件。没有训练、重新选模、调整门控或重新计时；原验证条件已曝光，本次是结果复核，不是新的盲测。

## 数据、指标与实际设置

- 原正式训练：38,992 Train / 3,901 Clean Validation；种子 142、242、342、442、542；200 轮，SWA 后期选模，余下配方保持原记录。
- 测试：10,000 张官方 CIFAR-10 原图，每类 1,000 张。历史 12 条件与原验证 12 条件分别为四种受扰类型 × 强度 1/3/5，每条件 10,000 张；这些视图重复使用同一批原图。
- ECE15：取各模型自身分类概率的 MSP 和 Top-1 正确性，15 个 [0,1] 等宽箱，`min(floor(15 × MSP), 14)`，MSP=1 进入最后一箱；全体 10,000 个预测参与，空箱贡献为零。
- 独立计算式：`ECE = Σ_b |correct_count_b − confidence_sum_b| / N`，等价于按箱样本数加权的准确率与置信度绝对差。先分别计算各种子／条件，再按条件、种子等权平均；不拼接预测后计算 ECE。
- ensemble 先对三个成员各自 softmax 概率取均值，再取 MSP／分类；不平均 logits。SIRC 只改变风险排序，自身不是分类概率，不能将 `1 − SIRC risk` 当作 ECE 的置信度。
- risk@80/90/95 分别接受 8,000／9,000／9,500 个最低风险预测，按原图 ID 的 `round10-v1` SHA-256 打破同分；错误为 AUROC 正类，AURC 为所有接受前缀风险的平均。
- 重放：float32，CPU uint8 到 [-1,1] 归一化，CUDA batch 256，关闭 cuDNN／matmul TF32 与 autocast，固定 cuDNN 算法；SIRC 使用原 Clean Validation 门控，重算门控只用于核对，未重拟合。

## 主实验重测结果

ECE、Accuracy 和 risk@90 下表为百分比；AUROC／AURC 为 [0,1] 原单位。每个表格的结果先按条件和种子等权平均。

### 干净测试集

| 方法 | Accuracy (%) | ECE15 (%) | AUROC | AURC | risk@90 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain MSP | 94.728 | 3.036 | 0.92743 | 0.00658 | 1.718 |
| 3-member ensemble | 95.548 | 1.051 | 0.94310 | 0.00395 | 1.207 |
| SURE | 95.800 | 0.936 | 0.94942 | 0.00330 | 1.013 |
| SURE + SIRC | 95.800 | 0.936 | 0.94925 | 0.00330 | 1.024 |
| Clean-APR + MSP | 95.634 | 0.827 | 0.95079 | 0.00340 | 1.040 |
| Clean-APR + SIRC | 95.634 | 0.827 | 0.95086 | 0.00339 | 1.089 |

### 12 历史条件宏平均

| 方法 | Accuracy (%) | ECE15 (%) | AUROC | AURC | risk@90 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain MSP | 72.625 | 18.767 | 0.82174 | 0.14403 | 23.589 |
| 3-member ensemble | 74.165 | 12.518 | 0.83328 | 0.13140 | 22.023 |
| SURE | 75.813 | 8.128 | 0.86205 | 0.11577 | 20.169 |
| SURE + SIRC | 75.813 | 8.128 | 0.86491 | 0.11451 | 20.101 |
| Clean-APR + MSP | 79.344 | 6.725 | 0.87671 | 0.08291 | 16.475 |
| Clean-APR + SIRC | 79.344 | 6.725 | 0.87881 | 0.08191 | 16.460 |

### 12 原验证条件重放宏平均

| 方法 | Accuracy (%) | ECE15 (%) | AUROC | AURC | risk@90 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain MSP | 74.736 | 16.581 | 0.83607 | 0.12258 | 21.307 |
| 3-member ensemble | 76.275 | 10.398 | 0.84757 | 0.11069 | 19.820 |
| SURE | 78.388 | 6.333 | 0.87898 | 0.08856 | 17.328 |
| SURE + SIRC | 78.388 | 6.333 | 0.88124 | 0.08752 | 17.279 |
| Clean-APR + MSP | 80.511 | 5.713 | 0.88766 | 0.06913 | 15.119 |
| Clean-APR + SIRC | 80.511 | 5.713 | 0.88937 | 0.06836 | 15.097 |

### Gaussian Noise 3

| 方法 | Accuracy (%) | ECE15 (%) | AUROC | AURC | risk@90 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain MSP | 38.422 | 46.671 | 0.68596 | 0.44657 | 59.780 |
| 3-member ensemble | 39.336 | 37.817 | 0.67930 | 0.43569 | 58.902 |
| SURE | 36.630 | 30.232 | 0.72201 | 0.43713 | 61.129 |
| SURE + SIRC | 36.630 | 30.232 | 0.73193 | 0.43135 | 60.958 |
| Clean-APR + MSP | 50.128 | 22.025 | 0.77514 | 0.27015 | 46.573 |
| Clean-APR + SIRC | 50.128 | 22.025 | 0.78206 | 0.26605 | 46.509 |

### ECE 五种子波动

样本标准差使用 ddof=1，单位为 pp；每个种子先对该组条件等权平均，再计算五种子均值与 SD。SD 描述本次模型间波动，不是显著性检验或总体泛化保证。

| 方法 | Clean ECE均值 / SD | Historical ECE均值 / SD | 原验证重放 ECE均值 / SD |
| --- | ---: | ---: | ---: |
| Plain MSP | 3.036% / 0.164 pp | 18.767% / 0.705 pp | 16.581% / 0.725 pp |
| 3-member ensemble | 1.051% / 0.043 pp | 12.518% / 0.361 pp | 10.398% / 0.392 pp |
| SURE | 0.936% / 0.073 pp | 8.128% / 0.887 pp | 6.333% / 0.624 pp |
| SURE + SIRC | 0.936% / 0.073 pp | 8.128% / 0.887 pp | 6.333% / 0.624 pp |
| Clean-APR + MSP | 0.827% / 0.050 pp | 6.725% / 0.521 pp | 5.713% / 0.593 pp |
| Clean-APR + SIRC | 0.827% / 0.050 pp | 6.725% / 0.521 pp | 5.713% / 0.593 pp |

### 逐条件 ECE 差值

以下先在每个条件内平均五种子，再计算 Clean-APR − SURE；负值表示 APR 的 ECE 较低。这是条件均值比较，未进行逐条件显著性检验。

| 条件 | APR − SURE ECE (pp) |
| --- | ---: |
| cifar-clean | -0.110 |
| gaussian_noise-1 | -3.493 |
| gaussian_noise-3 | -8.207 |
| gaussian_noise-5 | -1.851 |
| motion_blur-1 | +0.036 |
| motion_blur-3 | -0.855 |
| motion_blur-5 | -1.544 |
| fog-1 | +0.038 |
| fog-3 | +0.061 |
| fog-5 | -1.024 |
| jpeg_compression-1 | +0.014 |
| jpeg_compression-3 | -0.119 |
| jpeg_compression-5 | +0.110 |
| shot_noise-1 | -0.903 |
| shot_noise-3 | -4.455 |
| shot_noise-5 | -0.583 |
| defocus_blur-1 | -0.042 |
| defocus_blur-3 | -0.120 |
| defocus_blur-5 | -1.820 |
| frost-1 | +0.107 |
| frost-3 | -0.118 |
| frost-5 | +0.615 |
| elastic_transform-1 | -0.203 |
| elastic_transform-3 | -0.255 |
| elastic_transform-5 | +0.334 |

## 原始记录与重放差异

原 ECE 报告值按展示精度保持一致。本次没有把微小非零差异改写成 0；以下为全部种子、条件、方法的逐行最大绝对差。

| 指标 | 最大绝对差（原始 fraction 单位） |
| --- | ---: |
| accuracy | 0 |
| ece_15_bins | 2.82765004189e-08 |
| error_auroc | 6.76262013055e-07 |
| aurc | 4.93808846258e-07 |
| risk_at_80 | 0 |
| risk_at_90 | 0 |
| risk_at_95 | 0 |

原指标比较超出声明容差的项数：0；整数错误／高置信计数差异：3。

复核期间发现旧 SURE 基线普通前向 batch 128 与本次特征提取前向 batch 256 有约 1e-5 的 logits 数值差。使用旧普通前向路径重放种子 142 干净集时，SURE 保存的 logits 与普通 MSP 保存的概率都逐项一致；CPU 两种归一化写法也逐项一致。这说明前向路径／批次改变会影响浮点细节。不能因此把所有重放输出称为逐字节一致；完整比较保存在原始差值 CSV。


### 已追溯的高置信阈值计数差异

以下图片的分类与正确性不变，MSP 在阈值附近发生微小浮点跨越。原计数和重放计数分别保留，未用重放覆盖旧记录。

| 种子／条件／方法 | 计数项 | 原图ID | 原 MSP | 重放 MSP | 阈值 | 类别预测 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 342 / gaussian_noise-1 / r16_ensemble | hc99_predictions | 50227 | 0.989999976896 | 0.990000038756 | 0.99 | 4 |
| 542 / motion_blur-5 / r16_ensemble | hc95_errors | 52495 | 0.950000016825 | 0.949999953152 | 0.95 | 3 |
| 542 / motion_blur-5 / r16_ensemble | hc95_predictions | 52495 | 0.950000016825 | 0.949999953152 | 0.95 | 3 |

## 能够支持的结论

Clean-APR 在本次固定主研究的干净、历史和原验证重放组中 ECE 都低于 SURE 与 ensemble。同一 checkpoint 加入 SIRC 后 Accuracy、ECE、NLL 与 Brier 完全相同，排序指标可变；因此校准改善归于分类模型／训练配方，不能归于 SIRC 重排序。ECE 的降低不意味着所有置信度箱、每个受扰条件或未来部署分布都得到改善，也不能据此宣布跨种子统计显著。

## 证据和复现

[完整指标](evidence/main-remeasurement-metrics.csv) · [ECE 分箱](evidence/main-remeasurement-ece-bins.csv) · [逐种子汇总](evidence/main-remeasurement-per-seed.csv) · [汇总](evidence/main-remeasurement-summary.json) · [独立审计](evidence/main-remeasurement-audit.json) · [固定重放协议](evidence/main-remeasurement-protocol.json) · [原始差值](evidence/main-remeasurement-original-differences.csv)。

```powershell
python -B -m unittest tests.test_round27_remeasurement -v
python -u -B -m scripts.remeasure_round27 --stage smoke --output outputs/experiments/round27/runs/main-remeasurement-smoke-new
python -u -B -m scripts.remeasure_round27 --stage full --output outputs/experiments/round27/runs/main-remeasurement-new
python -B -m scripts.audit_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new
python -B -m scripts.publish_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new
```

实际本地逐图产物在 `outputs/experiments/round27/runs/main-remeasurement-20261213-full/predictions/`。原 Phase 2／原验证 evidence 保留，重放副本使用独立文件名。本次未更新训练时间或延迟，它们仍引用原统一计时合同与历史计时产物。
