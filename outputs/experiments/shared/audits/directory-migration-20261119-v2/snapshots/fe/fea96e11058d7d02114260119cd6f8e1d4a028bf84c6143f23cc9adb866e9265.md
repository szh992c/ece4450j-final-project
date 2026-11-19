# Project Proposal

## 基于冻结分类器的图像分类可靠性估计与拒答

课程：ECE4450J。整理日期：2026-11-15。团队署名待补充。

本材料根据 2026-11-13 至 11-14 已确定的项目计划整理。研究问题、数据职责和主指标在首次最终测试前确定；本文保留原设计，不依据已观察到的最终结果重新提出假设。

## 背景与目标

图像分类器通常会给出置信度很高的错误预测。Maximum Softmax Probability（MSP）可作为无需训练的错误检测基线，但它并不自动保证预测正确或在分布变化后仍然校准。[1][2][3]

本项目拟在不改变分类器类别预测的前提下，为每次预测估计可靠性，并对低分预测提示人工检查。研究贡献是固定条件下的受控比较、可复现实验和失败分析，不预设学习模型必须优于简单基线。

## 两个研究问题

1. 在同一冻结分类器和相同测试原图上，Logistic Regression 可靠性模型能否比 MSP 更有效地识别分类错误？加入 Logit Margin，判断学习组合特征是否优于更强的简单排序分数。
2. 在相同训练原图、每张原图总权重、共享标准化器及正则设置下，模拟增强是否改善可靠性模型在选定受扰条件上的错误检测与拒答表现？

## 方法与受控实验

分类器采用从头训练、适配 32×32 CIFAR-10 的 ResNet-18：首层为 3×3、stride 1，移除初始 max pooling，输出十类。分类器仅用 Classifier Train 更新参数，在 Validation 上选择 checkpoint 后冻结。

RM 的四个输入是 MSP、Prediction Entropy、Logit Margin，以及全局平均池化后、FC 前原始向量的 L2 范数。每条正确性标签由预测类别是否等于真实类别得到；增强图片重新推理、重新标注，不能继承原图的正确性标签。

主 RM 为标准化后的 L2 Logistic Regression。RM-Clean 与 RM-Augmented 共用仅在干净 Reliability Train 上拟合的 StandardScaler，使用 C=1、lbfgs、无类别平衡。去掉 Feature Norm 的三特征模型作为消融，主对照仍保留四特征。

| 数据 | 原图数 | 职责 |
| --- | ---: | --- |
| Classifier Train | 40,000 | 更新 ResNet 参数 |
| Reliability Train | 6,000 | 生成 RM 特征和标签、拟合 RM |
| Validation | 4,000 | checkpoint／开发选择、拒答阈值 |
| CIFAR-10 Test | 10,000 | 冻结后的干净测试 |

前三个划分来自官方训练集，按真实类别分层、seed 42、互不重叠。同一原图及增强版本不跨划分。CIFAR-10-C 只在最终阶段评估 Gaussian Noise、Motion Blur、Fog、JPEG Compression，severity 1／3／5，共 12 个完整条件。[4]

RM-Clean 每张原图一条干净记录、权重 1；RM-Augmented 每张原图一条干净和一条增强记录、各权重 0.5。两组每张原图总权重都为 1、总权重都为 6,000，控制权重与正则化的相对影响。增强为固定种子随机选择 Noise、Gaussian Blur、Brightness，以轻、中度为主，参数在训练图片检查后冻结。

## 指标与成功标准

主指标为 Error Detection AUROC，错误是正类，错误分数越大越像错误。支持指标包括 Risk-Coverage、AURC 和概率分数的 15-bin ECE。RM 输出称为估计正确概率，其校准质量须经测试检验。

拒答阈值在干净 Validation 上按约 90% coverage 分别选择，正式测试保持不变。12 个受扰条件逐一报告并等权宏平均，干净测试单独报告。资源允许时按原图 ID 做配对 bootstrap，各条件和方法共用原图抽样。

成功标准是两个实验完整可复现、同一输入能输出类别／可靠性／接受决定、包含完整干净与受扰结果及失败分析。负面结果也满足研究目标；ECE 改善不能代替 AUROC 改善，不能在测试后更换主指标追求正结果。

## 交付与安排

- 代码：数据划分、分类器、特征提取、两种 RM、统一评估、绘图和拒答 Demo。
- 实验：完整指标表、三张核心图、约六个失败案例、模型与逐样本缓存。
- 课程材料：Proposal、Baseline Checkpoint、Presentation、Final Report、复现说明和 AI-use Statement。

计划窗口为 11 月中旬准备方案和数据，11 月下旬完成分类器与开发基线，12 月上旬完成增强对照和最终实验，12 月中旬展示，12 月 18-20 日整理提交。当前实现和实验已提前推进；实际运行时间另存于运行轨迹，不将计划日期当作执行记录。

## 参考资料

[1] Hendrycks & Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. https://arxiv.org/abs/1610.02136

[2] Guo et al. On Calibration of Modern Neural Networks. https://proceedings.mlr.press/v70/guo17a.html

[3] Ovadia et al. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html

[4] CIFAR-10-C 官方发布说明. https://zenodo.org/records/2535967
