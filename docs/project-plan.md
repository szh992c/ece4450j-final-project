# B3 Project Plan V4.1

基于冻结分类器的图像分类可靠性评估与拒答系统。

- 更新日期：2026-11-15
- 状态：两轮审计后经批准整理，作为项目实施与实验设计依据。
- 当前阶段：分类器、基线、两个 RM 与 NoNorm 消融、瓶颈诊断、协议冻结及 [两个最终实验](results.md) 已完成；三张核心图、六类案例、命令行／桌面 Demo 和独立核验已保存。[课程材料与本地提交包](../../course/README.md)已整理，含 Proposal、Baseline Checkpoint、Presentation、Final Report 和 AI-use Statement；支持解压后无图片缓存回放。团队署名、课程格式／展示时长、AI 使用要求及实际提交仍待团队确认。

## 1. 项目目标与研究问题

实现一个能够为每次分类输出可靠性分数、并对低可靠性预测提示人工检查的图像分类系统。

系统由两个部分组成：

- **Classifier：** ResNet-18，完成 CIFAR-10 十分类。
- **Reliability Model（RM）：** 根据分类器输出和隐藏层特征，估计该次分类正确的概率。

两个核心研究问题：

- **RQ1：** 在固定分类器和相同测试样本上，学习得到的可靠性分数，能否比 Maximum Softmax Probability（MSP）更有效地识别分类错误？增加无需训练的 Logit Margin 对照，判断学习组合特征的实际价值。
- **RQ2：** 在相同原始图片、每张原图总权重和正则化设置下，加入模拟干扰训练，能否改善 RM 在选定 CIFAR-10-C 条件上的错误检测与拒答表现？

MSP 是已有的错误检测基线，本项目主要贡献是受控比较、可复现实验和失败分析，不预设新方法一定优于基线。[1]

分类器冻结后，RM 不改变其类别预测和原始分类准确率。项目研究的是错误识别、可靠性估计，以及拒答后保留样本的表现。RM 输出称为“估计正确概率”或“可靠性分数”；其概率解释需要通过测试中的校准结果检验。[2][3]

## 2. 范围与工作量

### 必须完成

- 一个适配 CIFAR-10 的 ResNet-18 分类器。
- MSP、Logit Margin 两个无需额外训练的基线。
- RM-Clean、RM-Augmented 两个 Logistic Regression 可靠性模型。
- 两个核心实验及统一评估 Pipeline。
- 一个展示可靠性分数和低可靠性拒答的 Demo。

### 可选扩展

- 两层 MLP：`4 → 16 → 1`，隐藏层使用激活函数，输出使用 Sigmoid。
- Entropy 单特征基线，放入附表。
- 多个增强随机种子的重复实验。

可选扩展在核心实验完成后再开展。Demo 的已验证范围限定为 CIFAR-10 十类及本计划的受扰条件；未知类别识别不在核心研究范围内。

## 3. 数据集与划分

### 3.1 CIFAR-10

从 CIFAR-10 的 50,000 张训练图片中进行互不重叠的分层划分：

| 数据 | 数量 | 用途 |
| --- | ---: | --- |
| Classifier Train | 40,000 | 更新分类器参数 |
| Reliability Train | 6,000 | 提取正确性标签与特征，训练 RM |
| Validation | 4,000 | 分类器选择、RM 开发选择及拒答阈值选择 |
| CIFAR-10 Test | 10,000 | 最终干净测试 |

约定：

1. 默认划分种子为 `42`，保存原始索引和所属划分；种子如有调整，须在训练前记录。
2. 同一原图及其所有增强版本属于同一个划分，不跨划分流动。
3. 分类器只在 Classifier Train 上更新参数；RM 只在 Reliability Train 上拟合。
4. Validation 作为统一开发集使用，不强制再拆小；控制调参范围并记录选择过程。验证结果不代替最终测试结果。
5. CIFAR-10 Test 与 CIFAR-10-C 均不用于模型选择、增强参数选择或阈值选择。
6. 开发期的初步结果使用 Validation；完成模型、增强和评估规则冻结后，才运行最终测试。

### 3.2 CIFAR-10-C

选择以下四种干扰，每种使用 Severity = 1、3、5：

| 干扰 | 数据文件标识 | Severity |
| --- | --- | --- |
| Gaussian Noise | `gaussian_noise` | 1、3、5 |
| Motion Blur | `motion_blur` | 1、3、5 |
| Fog | `fog` | 1、3、5 |
| JPEG Compression | `jpeg_compression` | 1、3、5 |

共 12 个完整测试条件，每个条件使用 10,000 张图片，合计 120,000 条受扰记录，来自同一批 10,000 张 CIFAR-10 测试原图。[4][5]

每种 corruption 文件按五档 severity 顺序排列。Severity `s` 对应区间为 `[(s - 1) * 10000 : s * 10000]`，图片和标签应保持一致切片，并保存 `original_image_id`。[4][5]

逐条件计算指标，再对 12 个条件作等权宏平均；干净测试单独报告。不同条件共享原图，不能把 120,000 条受扰记录视为 120,000 张独立原图。

## 4. 基础分类器

使用 ResNet-18，从头训练，输出 10 类。针对 32×32 输入作以下适配：

- 首层卷积使用 `3×3, stride=1, padding=1`。
- 移除初始 max pooling。
- 保留 ResNet-18 的主体残差结构。
- 最后全连接层输出维度为 10。

以上为本项目的架构选择；Torchvision 默认 ResNet 使用 `7×7, stride=2` 首层和初始 max pooling，实施时需显式调整。[6]

训练时允许使用常规随机裁剪、水平翻转等增强。记录优化器、学习率策略、batch size、epoch 数、归一化设置、训练种子、依赖版本及硬件。具体训练预算在实施初期根据设备确定，不能依据最终测试表现反复调整。

使用 Validation 选择分类器 checkpoint，之后冻结。所有基线与 RM 共用该 checkpoint 和相同预处理、类别预测及测试样本。

提取 RM 特征、验证和测试时，分类器始终使用 `model.eval()`，并禁用梯度计算；不更新参数或 BatchNorm 运行统计量。关闭梯度不能替代 evaluation mode。[7]

## 5. 可靠性训练数据与特征

设真实类别为 `y`，分类器预测为 `f(x)`，定义正确性标签：

```text
correct(x) = 1，若 f(x) == y
correct(x) = 0，若 f(x) != y
```

对每个输入提取四个特征：

| 特征 | 固定定义 |
| --- | --- |
| MSP | 十类 softmax 概率的最大值 |
| Prediction Entropy | `-sum(p_k * log(p_k))`，使用自然对数 |
| Logit Margin | 最大 logit 减第二大 logit |
| Feature Norm | 全局平均池化后、最后全连接层前特征的 L2 范数 |

Feature Norm 从未经 L2 归一化的隐藏层特征计算，避免范数被预处理固定为常数。Entropy 使用数值稳定的实现。

对增强图片 `T(x)`，必须重新运行冻结分类器，提取四个特征，并根据 `f(T(x)) == y` 重新生成正确性标签。增强图不得继承原图的正确性标签。

缓存记录至少包含：原图 ID、划分、增强类型与参数、真实类别、预测类别、正确性标签、四个特征，以及分类器 checkpoint 标识。

## 6. 可靠性模型与增强对照

### 6.1 主要模型

采用标准化特征上的 L2 正则化 Logistic Regression，输出 `P(correct = 1 | features)` 的估计。

主实验采用以下共同设置：

- 两个 RM 共用一个仅在 6,000 条干净 Reliability Train 特征上拟合的 StandardScaler。
- 默认 `C = 1`、`lbfgs` solver、`class_weight=None`，两组共用相同设置。
- 检查优化收敛；最大迭代数和容差在运行配置中明确保存。
- 如开发期需要改变 `C`，仅基于 Validation 作有限范围选择，并对两组使用同一个最终 `C`；在最终测试前记录并冻结。
- 标准化器对 Validation 和测试数据只执行 transform，不重新拟合。[8]

默认不启用类别平衡权重。类别权重会改变训练目标，不能将其输出直接当作原始样本分布下已校准的正确概率。[9]

2026-11-14 经用户确认加入 `RM-NoNorm` 消融：删除 Feature Norm，使用同一 StandardScaler 转换后的前三列，其余数据、权重与正则设置保持一致；主 RM-Clean 仍采用四特征。MVP 已固定 `max_iter=2000`、`tol=1e-8`，没有按 Validation 指标搜索超参数。

后续已完成同样删除 Norm 的 `RM-Augmented-NoNorm` 开发消融，并按用户要求分析小幅收益的瓶颈。干净 Validation 上四特征增强的排序劣化在去 Norm 后恢复；保留四特征为主对照，两个三特征模型单列分析，详见 [诊断报告](../diagnostics/reliability-bottlenecks.md)。这些开发发现不改变 RQ1／RQ2 的原定主指标或受扰测试条件。

2026-11-15 完成独立测试：四特征增强的受扰 AUROC 宏平均差值 −0.000361，区间包含 0，干净排序和受扰 AURC 退化；去 Norm 消融支持此前的迁移瓶颈。完整结果、解释范围及固定 Demo 阈值见 [最终实验报告](results.md)，没有更换主模型或追加调参。

### 6.2 公平对照

两组使用完全相同的 6,000 张原图：

| 模型 | 训练记录 | 每条 sample weight | 每张原图总权重 |
| --- | --- | ---: | ---: |
| RM-Clean | 每张原图一条干净记录，共 6,000 条 | 1 | 1 |
| RM-Augmented | 每张原图一条干净记录、一条增强记录，共 12,000 条 | 0.5 | 1 |

两组权重总和均为 6,000，并使用相同的正则化设置。无需复制干净记录凑相同行数。scikit-learn 的 Logistic Regression 目标函数受样本权重总和与 `C` 共同影响，因此控制总权重是该设计的一部分。[9]

实际记录数、权重总和以及正确／错误记录数均须报告。增强组的错误比例可能改变，这是训练分布变化的一部分，应在结果分析中说明。

### 6.3 模拟增强

仅在 Reliability Train 原图上生成增强版本，候选变换为：

- Gaussian Noise。
- Gaussian Blur，明确区别于测试中的 Motion Blur。
- Brightness 调整。

每张原图生成一个增强版本，使用固定种子从三种变换中抽取一种。按 2026-11-14 用户确认，增强以轻、中度为主；具体强度通过训练图片检查和允许的验证流程确定，记录像素值范围、裁剪规则、参数分布及随机种子，并在最终测试前冻结。避免使原始类别语义明显不可辨认的变换。

不加载 CIFAR-10-C 图片用于训练或增强参数选择，也不依据最终测试结果修改增强方案。

Gaussian Noise 与部分测试条件属于同类干扰，Gaussian Blur 与 Motion Blur 也存在关联。因此 RQ2 的结论限定为“对选定受扰条件的迁移效果”，分别分析相近干扰与其他干扰，不笼统宣称对任意未见干扰有效。

## 7. 指标与拒答协议

### 7.1 错误检测 AUROC：主指标

错误为正类，分数越大表示越可能分类错误：

| 方法 | 可靠性排序分数，越大越可靠 | 错误检测分数，越大越像错误 |
| --- | --- | --- |
| MSP | `MSP` | `1 - MSP` |
| Logit Margin | `margin` | `-margin` |
| RM | `P(correct)` | `1 - P(correct)` |
| Entropy（可选） | `-entropy` | `entropy` |

AUROC 输入的分数方向必须与正类定义一致。[10] 若某个评估集合只包含正确或只包含错误样本，AUROC 记为未定义并报告原因，不填为 0 或 0.5。

### 7.2 Risk-Coverage 与 AURC：拒答效果

按可靠性从高到低保留样本：

- `coverage = 保留样本数 / 全部样本数`。
- `risk = 保留样本中的错误数 / 保留样本数`。
- 保留样本准确率为 `1 - risk`。

RC 曲线描述保留比例与错误率之间的权衡。[11] 同时报告 AURC，数值越低越好。实现时固定并记录离散积分和同分处理规则；同分不能依据真实正确性排序。零覆盖率下 risk 未定义，不作为实际运行点。

### 7.3 Accuracy 与 ECE：辅助指标

- Accuracy 衡量冻结分类器在干净及受扰条件下的原始分类表现；不同 RM 在同一条件下的原始 Accuracy 相同。
- ECE 衡量分数与实际分类正确率的一致程度，默认使用 15 个等宽分箱，并记录边界及空分箱处理方式。[2]
- 对 MSP、RM-Clean、RM-Augmented 使用相同正确性目标和分箱规则计算 ECE。
- Logit Margin 不作为概率直接计算 ECE。
- ECE 降低不能替代错误检测改善的证据；校准与错误预测能力可能呈现不同变化。[12]

### 7.4 固定阈值与 Demo

默认在干净 Validation 上，为各概率分数方法分别选择约 90% 目标 coverage 的阈值，约定可靠性分数不低于阈值时接受；同分导致偏差时记录实际 coverage。阈值选择仅使用 Validation，最终测试中保持不变。

Demo 展示预测类别、可靠性分数、接受／人工检查状态。低于阈值时提示“不确定，需要人工检查”。

测试时报告冻结阈值下实际 coverage、risk、接受数和拒绝数；全部拒绝时 risk 记为未定义。干净验证集上选定的阈值不构成干扰测试下的风险保证。[3]

测试集上的完整 RC 曲线用于分析排序能力；不据此反向选择 Demo 的部署阈值。

## 8. 两个核心实验

### Experiment 1：Learned Reliability vs 简单分数

**对应 RQ1：** 学习得到的 RM-Clean 是否比 MSP 更能识别分类错误？与 Logit Margin 比较后，学习组合特征是否仍有价值？

- 必做方法：MSP、Logit Margin、RM-Clean。
- 可选方法：Entropy、两层 MLP。
- 数据：CIFAR-10 Test 单独报告；12 个 CIFAR-10-C 条件逐一报告并作等权宏平均。
- 主指标：Error Detection AUROC。
- 支持指标：RC、AURC；概率分数方法的 ECE。

各方法共享冻结分类器及相同预测记录。若 RM 只优于 MSP、未优于 Margin，应明确报告；不将结果概括为学习方法全面优于简单分数。Margin 作为直接分数对照具有原始研究依据。[13]

### Experiment 2：Does Corruption Augmentation Help?

**对应 RQ2：** 相同 Logistic Regression 在加入模拟干扰训练后，是否改善受扰测试表现？

- 比较 RM-Clean 与 RM-Augmented，训练按第 6 节控制。
- 主结果：12 个干扰条件下 `AUROC(RM-Augmented) - AUROC(RM-Clean)` 的等权平均；正值表示主指标改善。
- 同时报告每个条件的差值和改善条件数，避免宏平均掩盖局部退化。
- 支持结果：AURC 差值、RC 曲线、冻结阈值下实际 coverage 与 risk。
- 干净测试单独报告，检查增强是否伴随干净条件退化。

主指标在测试前确定。若 AUROC 与 AURC 方向不一致，解释权衡，不在测试后更换主指标来定义胜负。

## 9. 可信度、复现与结果分析

### 9.1 最小复现要求

保存数据划分、全部运行配置、随机种子、依赖版本、分类器 checkpoint、scaler、两个 RM、拒答阈值以及逐样本预测记录。测试指标和图表应可从保存的预测记录重新生成。

在基线阶段统计 RM 训练集和 Validation 的正确／错误样本数。6,000 张可靠性训练图不等于 6,000 个错误样本；错误样本偏少时优先保留简单 LR，说明结果的不确定性。

### 9.2 区间估计与重复实验

计算资源允许时，对两个 RM 的指标差异作配对 bootstrap：以原图 ID 重采样，保持同一原图的不同受扰条件及各方法结果配对，再计算逐条件指标与宏平均差值。

此区间只反映固定分类器、划分及训练配置下的测试样本不确定性。若需要研究增强随机性，可额外使用多个增强种子重复 Experiment 2；单个分类器结果不能替代跨训练运行的稳定性证据。

### 9.3 三张核心实验图与失败案例

1. **Accuracy / ECE vs Severity：** 作为一张多面板图展示干扰影响和概率质量，Accuracy 只画共享分类器结果。
2. **AUROC Comparison：** 展示 MSP、Margin、RM-Clean、RM-Augmented 的逐条件结果或分组对比，并给出宏平均。
3. **Risk-Coverage Curve：** 展示干净及事先选定的代表性受扰条件；完整 12 条件数值进入结果表。

另展示约 6 个失败案例，包括高 MSP 错误、RM 成功识别的错误、RM 漏检的错误，以及被错误拒绝的正确预测。保留原图 ID、真实类别、预测类别、干扰条件和各方法分数。

代表性条件和案例分类规则在最终分析前记录；案例用于解释，整体结论依据完整测试表。允许所有主要结果为负，不因 RM 未优于 MSP 而追加复杂网络追求正结果。

## 10. 时间安排

以下日期均为 2026 年；展示的具体场次按课程安排确认。

| 时间 | 主要任务 | 阶段交付 |
| --- | --- | --- |
| 11.13–11.17 | 整理方案、数据集、Proposal | Proposal、项目计划 |
| 11.18–11.26 | 训练 ResNet-18，完成数据与评估 Pipeline | Classifier checkpoint、数据划分与配置 |
| 11.27–12.1 | 提取特征、训练 RM-Clean、验证基线 | Baseline Checkpoint、正确／错误样本统计 |
| 12.2–12.8 | RM-Augmented、冻结协议、完成两个实验 | 完整结果表、预测缓存 |
| 12.9–12.14 | 图表、错误分析、制作 PPT | 三张核心图、案例、Slides |
| 12.15 / 12.17 | Presentation | 展示与 Q&A |
| 12.18–12.20 | 整理报告、代码、README | Final Submission |

## 11. 最终交付与完成标准

### 代码

- CIFAR-10 / CIFAR-10-C DataLoader 与划分索引。
- CIFAR 适配版 ResNet-18。
- 可靠性特征提取与正确性标签生成。
- MSP / Margin 基线及 Logistic Regression RM。
- 模拟增强和加权训练。
- 统一评估、结果导出、绘图与拒答 Demo。

### 实验与课程材料

- Experiment 1：MSP / Margin vs Learned Reliability。
- Experiment 2：Clean vs Augmented Reliability Training。
- 三张核心实验图、完整指标表、约 6 个分类案例。
- Proposal、Baseline Checkpoint、Presentation、Final Report。
- README、环境与实验复现说明、AI-use Statement。

### 完成标准

1. 两个核心实验可按保存的配置和数据索引复现。
2. 所有方法共享冻结分类器，训练、验证和最终测试职责明确。
3. 同一输入能够输出类别、可靠性分数以及接受／人工检查决定。
4. 包含干净测试、选定受扰条件、主指标和拒答分析。
5. 对正面与负面结果均能给出与数据一致的解释，不要求 RM 必须超过基线。

## 12. 降级方案

时间不足时，按以下顺序控制范围：

1. 取消 MLP 及其他可选扩展。
2. 保留 ResNet-18、MSP、Margin、两个 Logistic Regression RM。
3. 必要时将测试缩小到三种 corruption × 三个 severity；须在查看最终测试结果前记录保留条件，并同步修改宏平均范围。
4. 保证两个实验、逐条件结果和 Risk-Coverage 分析完整。

如果 RM 未优于 MSP 或 Margin，直接分析训练错误样本量、特征信息、增强分布和分布偏移，不以更复杂网络作为默认补救。

## 13. 依据与参考资料

以下为两轮审计核查的原始论文、数据集发布说明及官方文档。具体的划分比例、样本权重对照、共享 scaler、默认 `C`、分箱数及 Demo coverage 是本项目的设计选择，不是这些来源规定的通用标准。项目直接依赖版本已记录于 [requirements.txt](../../../requirements.txt)，安装与环境检查见 [README](../../../README.md)；正式实验前另存完整环境快照，并在实施时验证对应 API。

1. Hendrycks & Gimpel. [A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks](https://arxiv.org/abs/1610.02136).
2. Guo et al. [On Calibration of Modern Neural Networks，§2](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf).
3. Ovadia et al. [Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html).
4. Hendrycks. [CIFAR-10-C 数据集发布说明](https://zenodo.org/records/2535967).
5. Hendrycks. [CIFAR-C 官方生成代码](https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_cifar_c.py).
6. Torchvision. [ResNet 官方源码](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/resnet.html).
7. PyTorch. [Evaluation Mode 与梯度模式的区别](https://docs.pytorch.org/docs/2.15/notes/autograd.html#evaluation-mode-nn-module-eval).
8. scikit-learn. [Common Pitfalls: Data Leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
9. scikit-learn. [Logistic Regression：目标函数、样本权重与正则化](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).
10. scikit-learn. [roc_auc_score：分数与正类约定](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html).
11. Geifman & El-Yaniv. [Selective Classification for Deep Neural Networks](https://arxiv.org/pdf/1705.08500).
12. Zhu et al. [Rethinking Confidence Calibration for Failure Prediction](https://arxiv.org/abs/2403.02886).
13. Liang et al. [Selective Classification Under Distribution Shifts，§3](https://openreview.net/pdf?id=dmxMGW6J7N).
