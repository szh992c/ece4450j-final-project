# 第五轮结果：完整表示上的线性／MLP／TCP 头对照

2026-11-15。已完成[预定方案](plan.md)中的三个完整表示头、三个训练种子、嵌套分组 epoch 选择及六个条件的后续比较。**当前设定下，三个新头都未改善相对 C-LR 的 risk@90，保留 C-LR 作为探索对照。** MLP 的主要风险均值优于完整表示的线性头，但没有超过现有六摘要方案；TCP 相对 BCE 的主要风险差值区间均包含 0。

本轮 CIFAR-10.1／10.2 已在此前轮次使用，因此这里是已见数据上的后续比较，**不是新的独立测试**。它们未参与本轮 epoch、种子、结构或阈值选择；未下载新数据，也未更新原分类器、Demo 或课程提交包。

## 1. 完整对照及训练规则

| 方法 | 输入／结构 | 监督目标 | 参数量 |
| --- | --- | --- | ---: |
| Linear-BCE | 完整池化表示，512→1 | 原分类预测正确性，BCE | 513 |
| MLP-BCE | 512→64→1，ReLU、隐藏 dropout=0.1 | 原分类预测正确性，BCE | 32,897 |
| MLP-TCP | 与 MLP-BCE 相同 | 原分类器赋给真实类别的概率，sigmoid 后 MSE | 32,897 |

三个家族都只拟合原 6,000 张干净 RM 训练图片，296 个错误；每图权重 1，无类别重加权。头使用缓存中的完整 512 维表示。StandardScaler 只在各自训练折拟合，主 ResNet-18 和 BatchNorm 全程不训练。MLP-BCE／TCP 在相同 seed 下的初始权重完全相同。

AdamW lr=0.001、weight_decay=0.01、float32、每 epoch 一次全训练折更新；固定 seed=42／142／242，不选最佳 seed、不对输出做集成。保留 Constant、MSP、Margin、Entropy、DOCTOR、Prototype-only、C-LR、D-LR、C-HGB 九种旧对照，加九个新头实例，共 18 个评分方法。

外层五折、内层三折，按真实类别×正确性分层并按原图分组；干净／增强同图不跨折，拟合只用训练折干净视图。每个家族以三个 seed 和两个 held-out 视图的平均 risk@90，从 25／50／100／200 中选一个共享 epoch。完整 RM 训练集内部三折的最终选择为：**三个家族均为 200**；外层 MLP-BCE 有两折选 100，其余选择见保存记录。Validation 不参与 epoch 选择，只在最终模型确定后生成固定拒答阈值。

这不是 ConfidNet 完整复现：头更小，使用独立 RM 数据及本轮训练预算，省略了复制编码器微调。完整表示头也没有拼接原 logits／六个摘要，因此结果只对应这一预先声明的输入方案。

## 2. 训练内 OOF 结果

先在每个外层折内算指标，再等权汇总，不混排不同折的模型分数。新家族再对三个 seed 的指标取均值。

| 方法 | 干净 AUROC | 增强 AUROC | 干净 risk@90 | 增强 risk@90 |
| --- | ---: | ---: | ---: | ---: |
| C-LR（各折内重拟合） | 0.944169 | 0.903289 | 1.2775% | 10.3681% |
| Linear-BCE | 0.849194 | 0.793188 | 2.9933% | 12.4418% |
| MLP-BCE | 0.925534 | 0.870966 | 1.8638% | 11.6703% |
| MLP-TCP | 0.914025 | 0.863301 | 1.9502% | 11.5098% |

OOF 已显示当前头方案在主要指标上弱于 C-LR，不能把随后的差异只归因于外部数据变化。最终仍按方案完成全部比较，没有看到中途结果后扩展结构或搜索范围。

## 3. 保留 90% 时接受多少错误

下表新头为 **三个 seed 的均值±样本标准差**；小数来自多个独立训练模型的指标平均，不是接受了部分图片，也不是概率集成。基线使用同一冻结模型，因此不列训练种子标准差。每个 Validation 域保留 3,600 张，每个 CIFAR-10.1／10.2 域保留 1,800 张。

| 数据域 | MSP | Margin | C-LR | Linear-BCE | MLP-BCE | MLP-TCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 干净 Validation | 42 | 42 | 35 | 102.0±1.0 | 50.3±2.1 | 54.3±5.1 |
| 增强 Validation | 402 | 413 | 374 | 450.0±2.6 | 416.7±4.9 | 413.0±7.0 |
| CIFAR-10.1 干净 | 116 | 116 | 112 | 158.3±0.6 | 136.3±3.1 | 137.7±1.5 |
| CIFAR-10.1 增强 | 371 | 367 | 372 | 389.7±0.6 | 382.0±2.0 | 382.0±1.0 |
| CIFAR-10.2 干净 | 230 | 232 | 222 | 267.7±1.5 | 236.3±2.1 | 237.3±3.1 |
| CIFAR-10.2 增强 | 449 | 457 | 440 | 470.0±3.5 | 457.7±4.6 | 460.3±1.2 |

三个新头在六个条件下的接受错误数均值都高于 C-LR。MLP-BCE−C-LR 在六域的风险差值（百分点）如下；区间是配对样本不确定性，与上表的 seed 标准差不是同一个量：

| 数据域 | risk@90 差值，百分点 | 95% bootstrap CI，百分点 |
| --- | ---: | --- |
| 干净 Validation | +0.4259 | [0.1759, 0.7500] |
| 增强 Validation | +1.1852 | [0.6852, 1.7407] |
| CIFAR-10.1 干净 | +1.3519 | [0.6292, 2.0375] |
| CIFAR-10.1 增强 | +0.5556 | [−0.2037, 1.3333] |
| CIFAR-10.2 干净 | +0.7963 | [0.0185, 1.5185] |
| CIFAR-10.2 增强 | +0.9815 | [0.1481, 1.7963] |

除 CIFAR-10.1 增强域外，上述条件区间均高于 0；对已经反复使用的数据仍应按开发／后续比较解释。MLP-TCP−MLP-BCE 的六域 risk@90 区间全部包含 0，不能声称 TCP 目标在本轮稳定优于 BCE。

## 4. AUROC 与整体风险曲线

以下为各家族的平均 AUROC。全部单种子、旧对照、AURC、AP 与校准指标保存在完整 CSV／JSON；没有只保留获胜种子。

| 数据域 | MSP | Margin | C-LR | Linear-BCE | MLP-BCE | MLP-TCP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 干净 Validation | 0.926354 | 0.930876 | 0.942209 | 0.848697 | 0.933099 | 0.931300 |
| 增强 Validation | 0.890674 | 0.889594 | 0.902884 | 0.789913 | 0.870555 | 0.867002 |
| CIFAR-10.1 干净 | 0.884686 | 0.887473 | 0.896651 | 0.778526 | 0.866286 | 0.856320 |
| CIFAR-10.1 增强 | 0.849000 | 0.847466 | 0.851650 | 0.727157 | 0.814389 | 0.811665 |
| CIFAR-10.2 干净 | 0.838475 | 0.844054 | 0.851677 | 0.731249 | 0.818571 | 0.819910 |
| CIFAR-10.2 增强 | 0.815328 | 0.812972 | 0.821087 | 0.704850 | 0.788256 | 0.783402 |

MLP 比线性头好，说明非线性在该完整表示输入上有价值；但不能据此推出它比现有摘要特征方案更有效。也并非所有指标都变差：干净 Validation 的 MLP-BCE 平均 AURC 为 0.004294，低于 C-LR 的 0.004897，主要体现在较低覆盖率区域；其 risk@90 仍更差。完整曲线已保存，未因这一局部现象更换主要指标。

## 5. 固定阈值迁移与高置信错误

每个种子／方法都只用干净 Validation 的分数确定 90% 目标覆盖阈值，然后直接迁移。下表展示 CIFAR-10.2；新头仍为指标均值，不是集成决策。

| 方法 | 干净实际覆盖率 | 干净接受风险 | 增强实际覆盖率 | 增强接受风险 |
| --- | ---: | ---: | ---: | ---: |
| C-LR | 77.250% | 7.6375% | 62.400% | 12.3397% |
| Linear-BCE | 83.483% | 13.2542% | 73.617% | 22.6323% |
| MLP-BCE | 77.533% | 8.7705% | 65.117% | 15.2531% |
| MLP-TCP | 77.883% | 8.6662% | 65.183% | 15.8420% |

覆盖率和风险需要共同解释。TCP 头预测的是 TCP，不等于分类正确概率，所以本轮不为它报告正确性 ECE／binary log loss，而单列 TCP MSE。排序使用负输出 logit，避免 float32 sigmoid 饱和导致人为同分；同分接受规则和零接受风险 null 规则均保留。

在 CIFAR-10.2 的 94 个干净高置信错误中，90% 保留率下 Linear-BCE 平均拒绝 8.33 个，两个 MLP 都平均拒绝 1 个，C-LR 为 0；受扰域 105 个高置信错误中，线性头平均拒绝 8.33 个，MLP／C-LR 均为 0。线性头虽然捕获了更多这一子组的错误，却放过了更多其他错误，整体接受错误数更高。子组捕获不能代替主要风险指标。

## 6. 训练预算、验证与结论边界

- 这轮是三个小头家族、三个固定 seed 的受限对照。三个最终 epoch 都选到预定上限 200；训练 loss 在末段仍下降，**不能声称已经穷尽优化或证明所有完整表示头无效**。线性头也是在这一 AdamW／预算下训练，不是已经求到最优解的无预算逻辑回归结论。
- 仅使用干净 6,000 张中的 296 个错误，没有训练独立置信度编码器，没有拼接 logits／摘要，没有复现 ConfidNet 原结构和训练方案。不能用本轮结果否定原论文。
- 新头只需单个原图的主表示和轻量头；这是结构上的计算区别，本轮没有做线上单张延迟测试。实际开发阶段约 104 秒，包含嵌套 CV、选择和统计，不是部署推理延迟。
- 78 项测试与依赖检查通过，包括 BCE／TCP 目标、同初始化、RNG 保持、指标级 seed 平均、一个或全部 seed 零接受，以及结果条件缺失时拒绝审计。
- 45 个外层头与九个最终头按原设备重载，OOF／评估分数逐值一致；独立 NumPy 前向在声明的浮点容差内一致。抽查外层第 0 折 seed42 的三个头重训，参数逐值一致。内层候选核查完整集合、分区和保存指标的选优算术，未在审计中重训全部内层候选。
- 16,000 条六条件评估记录、每条 18 种评分方法的点指标／曲线、固定阈值与 seed 汇总核验通过；CV 和六域各 2,000 次 bootstrap 完整回放，并另对 CV 每域及评估每域每方法前 20 次做独立显式重采样复算。完整回放仍使用生产指标实现，不称全部抽样独立重写。
- 主分类器没有在本轮重新前向训练；来源摘要、缓存标签、池化表示与末层投影关系经过检查。不要把头的重载推理数量当作原图经过整个 ResNet 的重推理数量。
- 四张图已查看。区间不校正多重比较，只覆盖保存模型的样本不确定性；seed 波动另列，三次训练不足以覆盖全部训练不确定性。此前用过的外部数据不再是未见数据。

复核中修复了家族零接受风险字段丢失的 P2，并补齐审计条件集合、scaler 尺度和完整 epoch 网格检查。修复后按同设置复跑，原已观察的开发数值不变；早期运行和旧审计保留为历史版本。

**收尾建议：** 主要对照已补齐，当前继续采用 C-LR 作为探索对照，把本轮负结果、低覆盖率的局部现象和实现／数据限制纳入总结。按原计划，不在本轮继续增加层数、延长训练或寻找新数据以追求正结果。

## 7. 产物与复现

- [开发摘要](../../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/summary.json)、[CV 摘要](../../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/cv-summary.json)、[最终选择](../../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/final-selection.json)、[九个头](../../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/heads.pt)、[冻结协议](../../../outputs/experiments/round05/runs/reliability-round5-development-20261115-172552-446143/frozen-protocol.json)。
- [已见数据后续比较](../../../outputs/experiments/round05/runs/reliability-round5-followup-20261115-172901-913994/summary.json)、[所有模型指标](../../../outputs/experiments/round05/runs/reliability-round5-followup-20261115-172901-913994/all-model-metrics.csv)、[家族指标](../../../outputs/experiments/round05/runs/reliability-round5-followup-20261115-172901-913994/family-metrics.csv)。
- [开发审计](../../../outputs/experiments/round05/audits/reliability-round5-audit-20261115-173244-634367/summary.json)、[后续比较审计](../../../outputs/experiments/round05/audits/reliability-round5-audit-20261115-173244-665368/summary.json)。
- [六条件汇总表](../../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/summary-metrics.csv)、[高置信错误](../../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/high-confidence.csv)、[训练曲线](../../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/training-loss.png)。
- [Validation 曲线](../../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/validation-risk-coverage.png)、[CIFAR-10.1 曲线](../../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/cifar10_1-risk-coverage.png)、[CIFAR-10.2 曲线](../../../outputs/experiments/round05/analysis/reliability-round5-analysis-20261115-173426-754623/cifar10_2-risk-coverage.png)。阴影表示三个 seed 的范围，不是 95% CI。

```powershell
conda activate ece4450j
python -X utf8 -m scripts.run_confidence_heads --stage development --device cuda --bootstrap 2000
# 后续命令使用上一条新生成的目录；此处为本次采用目录。
python -X utf8 -m scripts.run_confidence_heads --stage followup --development-run outputs/reliability-round5-development-20261115-172552-446143 --device cuda
python -X utf8 -m scripts.audit_confidence_heads --run outputs/reliability-round5-development-20261115-172552-446143 --device cuda
python -X utf8 -m scripts.audit_confidence_heads --run outputs/reliability-round5-followup-20261115-172901-913994 --device cuda
python -X utf8 -m scripts.analyze_confidence_heads --development outputs/reliability-round5-development-20261115-172552-446143 --followup outputs/reliability-round5-followup-20261115-172901-913994
```

每次创建新目录并保留旧产物。源码和输入摘要必须匹配；精确重载／训练回放需与原来相同的设备及兼容环境。未对既有正式主实验或课程 ZIP 重打包。
