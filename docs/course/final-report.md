# 基于冻结分类器的图像分类可靠性估计与拒答

## ECE4450J Final Report 技术稿

整理日期：2026-11-15。团队署名、课程页数要求和 AI 使用政策待确认。技术结果依据已冻结并核验的完整实验，不将待确认的课程事项视为已完成。

## 摘要

本文在固定的 CIFAR-10 ResNet-18 分类器上，比较简单置信度分数与 Logistic Regression 可靠性模型，用于识别分类错误和拒绝低可靠性预测。训练、可靠性训练和开发验证使用互斥原图；两个 RM 共用干净训练特征的标准化器，增强对照控制每张原图总权重与正则设置。最终评估包含 10,000 张干净测试原图及同一批原图的 12 个 CIFAR-10-C 条件。

RM-Clean 的干净 Error AUROC 为 0.924725，MSP 为 0.919435；相对 Margin 的差值仅 0.000077，区间包含 0。四特征增强 RM 的受扰 AUROC 宏平均差值为 -0.000361，95% 配对区间 [-0.000826, +0.000084]，AURC 与干净排序退化。去 Norm 消融支持特征迁移瓶颈，但三特征增强收益很小。结果表明，受扰概率校准改善与错误排序改善可以不同；本项目提供受控比较、可复现负结果和失败分析，结论限定为固定模型与选定条件。

## 1. 问题与相关工作

分类准确率描述平均分类表现，但用户还需要判断某一次预测是否值得接受。高 softmax 分数的错误预测以及分布变化后的过度自信，使“预测类别”和“预测可靠性”成为不同的任务。MSP 是无需额外训练的常见基线。[1] 校准研究讨论预测分数与实际正确率的一致程度，[2] 分布偏移研究则表明这种一致性不能直接延续到受扰数据。[3]

本文的两个研究问题为：RQ1，学习组合特征能否比 MSP 和 Logit Margin 更有效地识别错误；RQ2，在原图、权重和正则设置受控时，模拟增强是否改善选定受扰条件上的错误检测与拒答。选择性分类通过接受可靠样本、拒绝其他样本来分析 risk 与 coverage 的权衡。[5] 本项目不改变类别预测，不研究未知类别识别，不预设学习方法必须胜过所有简单分数。

## 2. 数据与冻结分类器

| 数据 | 原图数 | 用途 |
| --- | ---: | --- |
| Classifier Train | 40,000 | 更新分类器参数 |
| Reliability Train | 6,000 | RM 特征、正确性标签与模型拟合 |
| Validation | 4,000 | checkpoint／开发选择与阈值 |
| CIFAR-10 Test | 10,000 | 冻结后的干净评估 |

前三个划分来自 50,000 张官方训练图片，按十个真实类别分层、seed 42，并保存原图索引。同一原图及其增强版本属于同一划分。最终测试不参与模型、增强参数、正则化或阈值选择。

分类器为 CIFAR 适配 ResNet-18：首层 3×3、stride 1、padding 1，移除初始 max pooling，FC 输出十类；从随机初始化训练。SGD 的初始学习率为 0.1、momentum 0.9、weight decay 0.0005，CosineAnnealingLR 的 T_max=200，batch size 128、workers 0、seed 42。训练使用随机裁剪与水平翻转；固定 mean/std 都为 0.5，评估不使用随机增强。

200 轮训练在 Validation 上选中第 194 轮 checkpoint，Validation Accuracy 为 95.50%。随后分类器保持 evaluation mode，并禁用梯度；参数、BatchNorm 统计量和原始预测在基线与 RM 之间共享。实验使用 RTX 5070 Ti Laptop GPU、PyTorch 2.13.0+cu130、Torchvision 0.28.0+cu130、scikit-learn 1.9.1。

CIFAR-10-C 选取 Gaussian Noise、Motion Blur、Fog 和 JPEG Compression，severity 为 1、3、5，每个条件包含完整 10,000 张原图。[4] 受扰记录共 120,000 条，不能当作 120,000 张独立图片；干净结果单独报告，12 个条件等权宏平均。

## 3. 可靠性模型与公平对照

定义 correct=1 当分类器预测等于真实类别，否则为 0。对每次冻结推理提取 MSP、自然对数 Entropy、最大与次大 logit 的 Margin，以及 FC 前 512 维原始池化向量的 L2 Norm。向量未经 L2 归一化，Norm 不是人为固定的常数。

两个主 RM 使用标准化后的四特征 Logistic Regression，L2、C=1、lbfgs、class_weight=None、max_iter=2000、tol=1e-8。StandardScaler 仅拟合 6,000 条干净 Reliability Train，并由两模型共用；Validation 与测试只 transform。三特征 NoNorm 模型使用同一转换后的前三列，是单列消融而非事后替换主模型。

| 模型 | 训练记录 | 每条权重 | 每张原图总权重 |
| --- | --- | ---: | ---: |
| RM-Clean | 每原图一条干净记录，6,000 条 | 1 | 1 |
| RM-Augmented | 每原图干净与增强各一条，12,000 条 | 0.5 | 1 |

两组总权重均为 6,000，保持相同正则设置，避免记录数变化同时改变权重与正则项的相对影响。[6] 干净训练有 296 个错误；增强记录有 971 个错误。增强图片必须重新运行分类器并标注 correct，不能继承干净标签。

每张原图以固定种子均匀选择一种变换：Gaussian Noise sigma 0.02-0.06、Gaussian Blur sigma 0.4-0.9（kernel 5）、Brightness factor 0.7-1.3；浮点像素在 [0,1] 裁剪后采用固定分类器归一化。参数根据训练图片检查后固定，训练／验证增强种子为 20261114／20261115。没有使用 CIFAR-10-C 选择增强强度。

## 4. 评估协议

错误是 AUROC 的正类，分数越大越像错误：MSP 使用 1-MSP，Margin 使用 -Margin，RM 使用 1-P(correct)。主指标为 Error Detection AUROC；RQ2 使用 12 条件差值的等权宏平均，不能在测试后改以 ECE 定义胜负。

Risk-Coverage 按可靠性从高到低保留样本，risk 为保留集错误率；AURC 采用 k/n、k=1..n 的右端点风险均值，同分采用均匀顺序下的期望，不用真实标签打破同分。零覆盖率的 risk 未定义。ECE 使用 15 个等宽概率分箱，空箱跳过；Margin 不作为概率计算 ECE。

概率方法分别在干净 Validation 上选择约 90% coverage 的阈值，最终测试保持不变：MSP 0.974579、RM-Clean 0.854758、RM-Augmented 0.804385。全部拒绝时 risk 为未定义。测试 RC 曲线用于分析排序，不反向选择 Demo 阈值。

配对 bootstrap 使用 2,000 次抽样、seed 20261114，在真实类别内有放回抽取原图 ID，各方法与全部受扰条件共用抽样，计算 95% percentile 区间。它反映固定已拟合模型的测试图片不确定性，没有覆盖重训或校正多重比较。

## 5. 主实验结果

共享分类器的干净 Accuracy 为 94.97%（9,497 正确、503 错误），受扰 Accuracy 宏平均为 72.3792%。RM 不改变这些准确率。

| 方法 | 干净 AUROC | 受扰宏平均 AUROC | 干净 AURC | 受扰宏平均 AURC | 受扰宏平均 ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSP | 0.919435 | 0.823946 | 0.007147 | 0.142355 | 18.6442% |
| Margin | 0.924648 | 0.822307 | 0.006432 | 0.142318 | - |
| RM-Clean | 0.924725 | 0.824659 | 0.006434 | 0.141737 | 10.5539% |
| RM-Augmented | 0.920415 | 0.824299 | 0.006899 | 0.142207 | 8.5389% |

RQ1：RM-Clean 相对 MSP 的干净 AUROC 差值为 +0.005290，区间 [0.002486, 0.008459]；相对 Margin 为 +0.000077，区间 [-0.000479, +0.000698]。干净 RM 优于 MSP，与 Margin 基本相当；在 90% coverage 处，RM 与 Margin 都保留 150 个错误，MSP 保留 151 个错误，单一运行点收益很小。

受扰宏平均相对 MSP 的差值为 +0.000714，区间 [0.000157, 0.001293]，只有 6/12 条件的 AUROC 更好；相对 Margin 为 +0.002353，区间 [0.001948, 0.002738]，11/12 条件更好。附加 Entropy 的宏平均点估计 0.825024 略高于 RM-Clean，没有该对比区间，不能宣称学习方法全面超过所有简单分数。

RQ2：四特征增强的主指标差值为 -0.000361，区间 [-0.000826, +0.000084]；只有 Noise 三档改善，另外九个条件的点估计均下降。AURC 差值 +0.000470，区间 [0.000287, 0.000662]，为退化；干净 AUROC 差值 -0.004310，区间 [-0.006119, -0.002670]。受扰 ECE 降低与错误排序改善不同，不能据校准改善否定这些负面主结果。

![图1：Accuracy／ECE 与 severity](../../outputs/course-materials/paper-assets/accuracy-ece.png)

图1. Accuracy 为共享分类器结果，ECE 为三种概率方法。Noise 强档的分类与校准退化明显；增强概率的校准改善不代表排序普遍改善。

![图2：AUROC 对照](../../outputs/course-materials/paper-assets/auroc.png)

图2. 干净与四种受扰族的逐档 AUROC，以及 12 条件等权宏平均。图中 RM-Aug 指 RM-Augmented，完整数值和区间保留在表与缓存中。

![图3：Risk-Coverage](../../outputs/course-materials/paper-assets/risk-coverage.png)

图3. 测试前选定 Clean、Noise 3、Motion Blur 3、Fog 3；方点为冻结阈值。不能用曲线重新选择部署阈值。

## 6. 瓶颈与消融

开发数据中 MSP 与 Entropy 的 Spearman 相关约 -0.9998；干净 Validation 上，RM-Clean 与 Margin 排序相关为 0.999932。四列完整、非零、矩阵秩为 4，限制更像互补信息较少，而不是输入稀疏。

Norm 的标准化系数从干净模型的 0.003097 增至增强模型的 0.225893；训练 Noise／Blur 分别使 Norm 均值下降约 0.71／0.92 个干净训练标准差，Brightness 几乎不改变 Norm。增强训练与增强 Validation 的分组变化相近，提示关系的域依赖，而非明显的增强 Train／Validation 不匹配。系数和相关性不是因果证据。

| 模型 | 干净 AUROC | 受扰宏平均 AUROC |
| --- | ---: | ---: |
| RM-Clean | 0.924725 | 0.824659 |
| RM-NoNorm | 0.924776 | 0.824656 |
| RM-Augmented | 0.920415 | 0.824299 |
| RM-Augmented-NoNorm | 0.924592 | 0.824957 |

独立测试中，四特征增强减三特征增强的干净 AUROC 差值为 -0.004176，区间 [-0.006028, -0.002502]；受扰宏平均为 -0.000658，区间 [-0.001118, -0.000209]。去 Norm 避免了多种条件的退化，但 Noise 三档仍是四特征增强更好，不能称 Norm 普遍无用。

三特征增强相对三特征干净 RM 的受扰宏平均收益为 +0.000301，区间 [0.000193, 0.000401]，干净 AUROC 下降 0.000184；这是很小的收益，消融未替换原主对照。开发期训练量检查显示，增加同分布原图主要降低波动；固定 C 时权重总和也变化，因此该检查不能单独分离纯样本量效应，更不能证明信息上限。

## 7. 固定拒答、案例与 Demo

| RM-Clean 条件 | coverage | 接受数 | 拒绝数 | 保留 risk |
| --- | ---: | ---: | ---: | ---: |
| Clean | 89.48% | 8,948 | 1,052 | 1.5981% |
| Noise 3 | 38.20% | 3,820 | 6,180 | 44.3194% |
| Noise 5 | 31.93% | 3,193 | 6,807 | 58.2837% |

干净阈值不构成受扰风险保证。强噪声下，即便大量拒答，保留集错误率仍很高。不同方法的实际 coverage 不同，不能把接受错误数差值当成等覆盖率收益。

六类案例按冻结谓词、声明条件顺序及最小原图 ID 选取，不按改善幅度挑选且不重复原图。六类在首个条件 Clean 中均找到：高 MSP 错误（ID 59）、RM 识别的错误（779）、RM 漏检（61）、正确预测被拒绝（15）、增强 RM 识别的错误（58）及增强 RM 漏检（1227）；它们不是受扰域代表图。

| 案例 | 评估输入（Clean） | 官方标签与可靠性 |
| --- | --- | --- |
| 高 MSP 错误 | ![59](../../outputs/final-analysis-20261115-002450-037160/case-1-clean-id59.png) | ID 59，frog → cat；MSP 0.997，RM-Clean 0.978 |
| RM 识别的错误 | ![779](../../outputs/final-analysis-20261115-002450-037160/case-2-clean-id779.png) | ID 779，dog → frog；MSP 0.975，RM-Clean 0.834 |
| RM 漏检 | ![61](../../outputs/final-analysis-20261115-002450-037160/case-3-clean-id61.png) | ID 61，cat → dog；MSP 0.997，RM-Clean 0.964 |
| 正确预测被拒绝 | ![15](../../outputs/final-analysis-20261115-002450-037160/case-4-clean-id15.png) | ID 15，ship → ship；RM-Clean 0.470 |
| 增强 RM 识别的错误 | ![58](../../outputs/final-analysis-20261115-002450-037160/case-5-clean-id58.png) | ID 58，deer → dog；RM-Clean 0.874，RM-Augmented 0.801 |
| 增强 RM 漏检 | ![1227](../../outputs/final-analysis-20261115-002450-037160/case-6-clean-id1227.png) | ID 1227，cat → dog；RM-Clean 0.809，RM-Augmented 0.810 |

Demo 对无标签的原生 32×32 图片输出类别、估计可靠性及接受／人工检查状态。默认 RM-Clean，支持 MSP 和 RM-Augmented，使用同一冻结模型和各自阈值。验证覆盖六个保存案例、三种方法：类别与决定均一致，概率差异不超过 2.23e-16。已验证范围为 CIFAR-10 十类及本项目受扰条件，不保证高分预测正确或识别未知类别。

## 8. 复现、局限与结论

保存了索引、配置、分类器、共享 scaler、RM、阈值、逐样本 logits／池化向量／特征、接受决定、RC 数值与 bootstrap 抽样。13 条件的指标可从保存预测回放，课程图表从同一源数据制作。50 项测试及独立复算通过，另外 640 张重新推理的 logits／池化向量与缓存一致。

CIFAR-10-C 来自官方归档的规定 HTTP Range 区段，校验响应范围、长度、原始偏移、本地 SHA-256 和标签顺序；没有下载整个归档，因此发布的整包 MD5 未验证。完整指标、区间、案例及命令入口见项目 README 与 docs/final-experiments.md。

实验固定一个分类器、划分和增强种子；bootstrap 不覆盖重训差异和多重比较。Gaussian Noise 与训练增强同类，Gaussian Blur 与测试 Motion Blur 不等同，不能外推到任意未见干扰。未来可在独立记录的新比较中检验互补特征或重复训练，但当前没有新特征收益证据，也未追加复杂网络追求正结果。

本文的结论是：简单 LR 能改善部分错误检测与概率质量，但相对强简单基线的收益有限；模拟增强未改善四特征主指标，Norm 的条件关系具有迁移风险。完整负结果与可复现证据比事后替换指标或模型更能回答原问题。

## 参考文献

[1] Hendrycks & Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. https://arxiv.org/abs/1610.02136

[2] Guo et al. On Calibration of Modern Neural Networks. https://proceedings.mlr.press/v70/guo17a.html

[3] Ovadia et al. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html

[4] CIFAR-10-C 官方发布说明. https://zenodo.org/records/2535967

[5] Geifman & El-Yaniv. Selective Classification for Deep Neural Networks. https://arxiv.org/abs/1705.08500

[6] scikit-learn. Logistic Regression: 目标函数、样本权重与正则化. https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
