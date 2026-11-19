# 冻结分类器上的置信度头：相关工作、效果与本项目适配

日期：2026-11-15。本次为原始论文、补充材料与作者代码核查，未训练新模型、未改实验协议。问题是：已训练好的图像分类器，能否增加头来识别其分类错误，以及文献中这类方法的实际收益。

后续状态：本文保留研究阶段建议；小型表示头见[第五轮实验](../experiments/round05/results.md)。作者源码／发布权重核验及带独立编码器微调的 ResNet-18 适配见[第六轮方案](../experiments/round06/plan.md)。

**结论。** 可以。与当前任务最直接匹配的是 ConfidNet 一类后接置信度网络。当前 C-LR／C-HGB 本质上也在学习可靠性分数，但输入是六个摘要；完整 512 维隐藏表示上的头是尚未测试的不同输入方案。关键是输入信息、监督目标及哪些参数更新，不是层数本身。[本项目特征记录](../experiments/baseline/reliability-train-data.md)、[第四轮结果](../experiments/round04/results.md)

## 1. 如何接到现有分类器

```mermaid
flowchart LR
    X[图片] --> B[冻结的 ResNet-18]
    B --> H[512 维池化表示]
    H --> C[冻结的原十分类头]
    C --> Y[原类别预测]
    H --> R[新置信度头]
    R --> S[可靠性分数与拒答]
```

这是并联分支。训练新头时，原主干、分类头和 BatchNorm 状态固定；可以直接使用已缓存的池化表示。若把新层插入分类路径并更新主干，类别预测和错误集合也可能变化，实验需同时评价分类器和拒答效果。[本项目模型](../../src/models.py)、[特征提取与冻结检查](../../src/prepare_reliability_data.py)

两个常见监督目标：

- **正确性头**：目标为 `1[argmax p(x)=y]`，用 BCE 学习，概念上对应本项目现有 RM。
- **TCP 头**：目标为原分类器给真实类别的概率 `p(y|x)`，用 MSE 回归；真实标签只在训练时使用，测试时由网络预测 TCP。这是 ConfidNet 的核心。预测 TCP 不自动等于预测“分类正确概率”，其输出可用于排序，但不能直接假定已校准。[ConfidNet §2.1–2.2](https://arxiv.org/html/1910.04851v2#S2.SS2)

## 2. 最接近当前问题：ConfidNet

ConfidNet（NeurIPS 2019）读取倒数第二层表示。原 VGG 实现的头为 `512→400→400→400→400→1`。流程先训练头，再微调一份复制出的置信度编码器；原分类器保持不变，完整版不是仅增加一个共享小头的成本。[正文 §2.2–3.1](https://arxiv.org/html/1910.04851v2#S2.SS2)、[固定版本头代码](https://github.com/valeoai/ConfidNet/blob/57d4a056adab1eb75f4a54c73422e60751ea3709/confidnet/models/vgg16_selfconfid_classic.py#L61)、[独立编码器实现](https://github.com/valeoai/ConfidNet/blob/57d4a056adab1eb75f4a54c73422e60751ea3709/confidnet/models/vgg16_selfconfid_cloning.py#L17)

下表为原文 **CIFAR-10／VGG-16／干净测试**内部比较，MCP 即 MSP：

| 指标 | MCP/MSP | ConfidNet 完整版 |
| --- | ---: | ---: |
| 错误检测 AUROC | 0.9153 | 0.9212 |
| AUPR-Error | 45.36% | 49.94% |
| 90% 保留率下的接受风险 | 2.58% | 2.38% |

AUROC／AUPR 来自[正文 Table 1](https://arxiv.org/html/1910.04851v2#S3.SS2)；risk@90 来自[官方补充材料 ZIP](https://papers.nips.cc/paper_files/paper/2019/file/757f843a169cc678064d9530d12a1881-Supplemental.zip)中的 `Supplementary_Material_Addressing_Failure.pdf`，PDF 第 8 页 Table 6。风险绝对降低 0.20 个百分点，约 8% 相对降低。

**2026-11-15 核验补注：** 上述数字是论文报告值。作者发布的 epoch162 clone 权重复算 AUROC／AUPR 接近原文（MSP AUROC=0.915351，与表值相差约 0.000051；ConfidNet AUROC 与两项 AUPR 四舍五入一致），但按本项目“保留最低错误分数的 9,000/10,000 张、同分随机期望”定义，MSP／ConfidNet 接受错误为 327／318，risk@90 为 **3.6333%／3.5333%**，未复现补充表中的 2.58%／2.38%。已逐页核实原表确实标注 coverage=0.90；差异原因尚未确认，不把原表风险当成本项目复现结果。记录见[发布模型核验](../../outputs/experiments/round06/audits/confidnet-original-audit-20261115-204041-758282/summary.json)、[第六轮完整报告](../experiments/round06/results.md)。

**冻结头与完整版必须分开。** 同一补充 PDF 第 5 页 Table 2：仅训练头的 AUPR-Error 为 **46.44%**，再微调独立编码器为 **49.94%**；不能把上表完整版 AUROC／risk@90 赋给头单独训练。原配置约为 45,000 train＋5,000 validation＋10,000 test，置信度训练默认复用分类器训练集，与我们的独立 6,000 张 RM 集不同。[原配置](https://github.com/valeoai/ConfidNet/blob/57d4a056adab1eb75f4a54c73422e60751ea3709/confidnet/confs/selfconfid-classif.yaml)、[数据划分代码](https://github.com/valeoai/ConfidNet/blob/57d4a056adab1eb75f4a54c73422e60751ea3709/confidnet/loaders/loader.py#L84)

原仓库训练器会打印测试指标；适配本项目时应移除训练期测试访问，只按训练内验证选择模型。该实现事实本身不证明原作者用测试指标选模。[官方训练器](https://github.com/valeoai/ConfidNet/blob/57d4a056adab1eb75f4a54c73422e60751ea3709/confidnet/learners/selfconfid_learner.py#L98)

## 3. 联合训练的“加头／加拒答输出”

| 工作 | 做法 | 原分类器是否保持不变 | CIFAR-10、90% 保留率的论文结果 |
| --- | --- | --- | --- |
| SelectiveNet，ICML 2019 | 共享骨干上的分类头、选择头及辅助分类头；直接优化选择风险与覆盖率约束 | 否，联合训练表示和分类器 | SR/MSP 风险 **2.89±0.03%**，SelectiveNet **2.43±0.08%** |
| Deep Gamblers，NeurIPS 2019 | K 类输出扩为 K+1，新增拒答／保留输出，以组合分类及保留收益的损失训练 | 否，损失会改变分类器 | single-best 模型风险 **2.19±0.12%**；其表中 SR 为 **2.89%** |

SelectiveNet 数字来自[原论文 Table 2，PDF 第 5 页](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf#page=5)，模型为改造的 VGG-16＋BN＋dropout。它直接针对目标覆盖率训练，不能当作“冻结 ResNet-18 后只添一个头”的实验证据。

Deep Gamblers 数字来自[原论文 Table 4，PDF 第 8 页](https://proceedings.neurips.cc/paper_files/paper/2019/file/0c4b1eeb45c90b52bfb9d07943d855ab-Paper.pdf#page=8)。其全覆盖错误率已从对照的 **6.79%** 变为 **6.12%**，收益混合了分类器和拒答策略变化；表中 ± 根据相邻 reward 超参数估计，不是我们的配对 bootstrap 95% CI。[官方代码](https://github.com/Z-T-WANG/NIPS2019DeepGamblers)

DeVries & Taylor 的置信度分支也是相关思路，但原版联合训练且主要报告未知类别 OOD 检测。区分 CIFAR-10 与 LSUN／噪声的 AUROC，不能当作区分 CIFAR-10 分类正确／错误的 AUROC。[原论文 §2.2、§4.2](https://arxiv.org/pdf/1802.04865)、[作者项目](https://github.com/uoguelph-mlrg/confidence_estimation)

以上固定覆盖率风险也不意味着“干净验证冻结的阈值迁移后仍有 90% 覆盖”；后者需要另做阈值迁移实验。

## 4. 后续统一复评：有收益，但不普遍胜出

FD-Shifts（ICLR 2023）在统一失败检测协议中得到以下 CIFAR-10 结果，MSR 是 MSP 的别称：

| 方法 | 干净 AUROC | 受扰 AUROC | 干净 AURC | 受扰 AURC |
| --- | ---: | ---: | ---: | ---: |
| MSR/MSP | 0.937 | 0.865 | 0.00562 | 0.0930 |
| ConfidNet | 0.942 | 0.878 | 0.00532 | 0.0888 |

来源：[Table 9（AUROC）](https://arxiv.org/html/2211.15259v2#A7.T9)、[Table 1（原表 AURC×1000，此处已还原）](https://arxiv.org/html/2211.15259v2#S4.T1)。这里 ConfidNet 确实有小幅改善，不能概括为“学习头总是不如 MSP”。

该设置是 VGG-13，MSR／ConfidNet 分类准确率均为 94.3%；50,000 张训练，官方测试中 1,000 张用于验证、9,000 张用于测试，15 类干扰×5 强度，5 次运行。ConfidNet 包含置信度训练及后续微调，仍非头单独训练。总体研究中简单 softmax response 很强，但不能由跨任务总排名推断每个数据集上的胜负。[训练与划分](https://arxiv.org/html/2211.15259v2#A5)、[Table 8](https://arxiv.org/html/2211.15259v2#A7.T8)、[ConfidNet 实现差异 J.3](https://arxiv.org/html/2211.15259v2#A10.SS3)

另一项 ICLR 2023 研究在同一个已训练 SelectiveNet 上，把选择头替换为其分类输出的 softmax response：ImageNet100 的 90% 覆盖风险从 **9.44%** 到 **7.89%**，分类器不再改变。这说明某些联合方法的收益主要来自训练出的分类器，选择头本身未必最佳；它是 ImageNet100 结果，不是 CIFAR-10 数字。[Towards Better Selective Classification，Table 2](https://arxiv.org/html/2206.09034v3#S5.SS3.SSS1)

## 5. 其他路线：改训练或改分数，不一定增加头

- **FMFP** 用 SAM 与权重平均改变分类器训练。CIFAR-10／ResNet110 上原表 AUROC 从 **0.9013** 到 **0.9407**，AURC 从 **0.00952** 到 **0.00533**；分类准确率也从 94.30% 变为 94.36%。这是允许更新权重的路线，不能作为固定分类器上新头的直接对照。[Revisiting Confidence Estimation，Table III、§IV-B](https://arxiv.org/html/2403.02886v1#S4)
- **p-norm logit normalization** 是保持分类器不变的后处理。UAI 2024 对 84 个预训练 ImageNet 分类器评估：例如 EfficientNet-V2-XL 的 MSP NAURC 为 **0.4402**，归一化 MaxLogit 为 **0.1693**；但 VGG16 并非同样受益。这里是 NAURC，不是 AUROC，且数据是 ImageNet。[论文 Table 1](https://arxiv.org/html/2305.15508v4#S5.SS1)、[正式出版页面](https://proceedings.mlr.press/v244/cattelan24a.html)

这些工作说明要把“输入信息”“评分／损失”“分类器训练”分开研究，也要避免拿 OOD、校准或其他数据集上的数字替代当前错误检测结果。

## 6. 对本项目的建议（工程判断，尚未运行）

下一次最直接的实验可固定同一 ResNet-18 和 6,000 张 RM 训练集，比较：

| 对照 | 输入 | 训练目标 | 回答的问题 |
| --- | --- | --- | --- |
| 当前 C-LR | 六个摘要特征 | 正确性 BCE | 已有基线 |
| 完整表示线性头 | 512 维池化表示 | 正确性 BCE | 保留更多信息是否有用 |
| 小型 MLP 头 | 同样 512 维表示，如 512→64→1 | 正确性 BCE | 非线性头是否有额外价值 |
| 同型 TCP 头 | 同样 512 维表示和相同容量 | TCP 的 MSE | 软目标是否更适合 |

后三者不要混称为 ConfidNet 完整复现；特别是小头、独立 RM 划分和省略复制编码器微调都属于适配。若要报告正式 ConfidNet 基线，再单列作者结构与完整流程。

我们已有缓存可支持先训练冻结特征头，原图只需一次主模型前向加小头；这与现在稳定性特征的五次主模型前向、或再增加辅助模型不同。计算节省是结构上的判断，尚无实测延迟。

6,000 张干净 RM 样本仅有 296 个错误，512 维头存在过拟合风险，应控制容量与选参次数；在训练折内拟合预处理、按原图分组，先记录验证目标和比较规则。继续保留 MSP、Margin、Prototype-only，并同时比较 risk@90、AURC、AUROC；TCP 输出不直接按“正确概率”解释。此前测试集已使用，不能把反复开发后的同一批结果重新称为未见验证。[本项目训练数据](../experiments/baseline/reliability-train-data.md)、[最近的实验证据](../experiments/round04/results.md)

本文所有论文数字仅用于各论文内部比较，不是本项目复现值，也不能将不同分类器、错误率、数据划分、干扰种类和指标的数字拼成一张统一性能排行榜。
