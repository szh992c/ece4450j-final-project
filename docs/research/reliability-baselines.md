# 可靠性实验的基线选择建议

日期：2026-11-14。本文记录原始论文核查与工程建议；未运行新增基线，也未变更已批准的[项目计划](../experiments/main/plan.md)。

建议先完成已有方法的基线，再比较 RM-Clean 与 RM-Augmented。最小组合为原计划中的 MSP、Logit Margin；建议增加 DOCTOR-α 的无需训练版本，Entropy 可作为低成本补充。ConfidNet 可用于后续学习型方法对照。

## 已核实的方法事实

设 `p = softmax(logits)`，以下统一写成“越大越可能出错”的分数。

| 方法 | 错误检测分数或学习目标 | 原始依据 |
| --- | --- | --- |
| MSP | `1 - max(p)`，不额外训练模型 | Hendrycks & Gimpel，[§3](https://arxiv.org/html/1610.02136v3#S3) |
| Logit Margin | `-(最大 logit - 第二大 logit)`，不额外训练模型 | Liang et al.，[§3.2、式 13](https://arxiv.org/html/2405.05160v2#S3.SS2)；这里采用 confidence margin，不是 geometric margin |
| Entropy | `-sum(p * log(p))`，不额外训练模型 | Liang et al.，[§2.2、式 7](https://arxiv.org/html/2405.05160v2#S2.SS2) |
| DOCTOR-α（TBB） | 令 `g = sum(p**2)`，分数为 `(1-g)/g` | Granese et al.，[§3.4、Definition 2 / 式 14，§4.1](https://proceedings.neurips.cc/paper/2021/file/2cb6b10338a7fc4117a80da24b582060-Paper.pdf#page=6) |
| ConfidNet | 从隐藏层特征学习分类器给真实类别的概率 TCP，使用置信度网络和均方误差 | Corbière et al.，[§2.1–2.2](https://arxiv.org/html/1910.04851v2) |

DOCTOR 的建议配置为论文中的 Totally Black Box：`T=1`，无输入扰动。DOCTOR-β 在这一配置下是 MSP 的单调变换，因此无需把它作为另一种独立排序基线；这是由论文式 14 得出的数学结论。DOCTOR 分数不直接解释为分类正确概率，也不直接用于概率 ECE。

ConfidNet 的原分类器可以始终冻结。完整流程先训练置信度网络，再微调复制出的置信度编码器；若只使用冻结特征版本，应明确标注省略编码器微调。TCP 与本项目 RM 的 0/1 正确性目标不同。[论文 §2.2](https://arxiv.org/html/1910.04851v2)、[官方训练说明](https://github.com/valeoai/ConfidNet#training)。

## 对本项目的建议

以下为工程判断，不是论文声称的通用结论。

- MSP 与 Margin 是已有工作基线，应先建立结果；不能只比较两个自定义 RM。RM-Clean 对 RM-Augmented 主要回答增强是否有帮助，无法单独说明相对已有方法的价值。
- DOCTOR-α 与本项目错误检测目标直接对应，所需概率可从同一次分类器前向计算获得，因此适合作为新增论文基线。Entropy 也可从同一缓存计算。
- 核心结果表建议包含 MSP、Margin、DOCTOR-α、RM-Clean、RM-Augmented；Entropy 可进入附表。增加方法的决定应在最终测试前确定。
- ConfidNet 适合作为可选学习型基线。它增加置信度网络训练、配置选择和验证工作；完整版本还涉及独立编码器。四个摘要特征的 LR 与完整隐藏向量的置信度网络同时存在信息量和模型容量差异，结果应说明这些差异。
- 若采用 ConfidNet，应在本项目分类器和数据协议下重训并标注适配；不能把论文中不同分类器和划分的数字直接放入同一受控比较。
- 课程项目可围绕受控比较、增强效果与失败案例形成结论；这套对照不足以声称提出新算法或超过所有已有方法。

## 建议执行顺序

1. 固定已训练好的 `best.pt`，对 Reliability Train 与 Validation 提取记录。除原计划四特征外，建议缓存完整十类 logits，以便复用计算上述分数。
2. 先在 4,000 张 Validation 上输出 MSP / Margin / DOCTOR-α（及可选 Entropy）的错误检测 AUROC、AURC 与 Risk-Coverage 曲线，核对正确／错误样本数。
3. 使用预留的 6,000 张 Reliability Train 训练 RM-Clean，加入相同验证表；再实施 RM-Augmented 对照。
4. 最终方法、增强、阈值和评估规则确定后，再统一评估 CIFAR-10 Test 与 12 个 CIFAR-10-C 条件。

沿用[项目计划 §3、§7–8](../experiments/main/plan.md)：所有方法共用相同分类器和样本，以分类错误为正类；Validation 用于开发，最终测试不用于调参。Margin、Entropy 和 DOCTOR 的原始分数只作排序比较，不直接当作正确概率计算 ECE。同一条件下各方法的原始分类准确率相同，主要比较发现错误与拒答的能力。

## 本地论文与用途

| 本地文件 | 对应原始论文 | 用途 |
| --- | --- | --- |
| [1910.04851v2.pdf](../references/1910.04851v2.pdf) | [Addressing Failure Prediction by Learning Model Confidence](https://arxiv.org/abs/1910.04851) | ConfidNet，可选学习型基线 |
| [2211.15259v2.pdf](../references/2211.15259v2.pdf) | [A Call to Reflect on Evaluation Practices for Failure Detection in Image Classification](https://arxiv.org/abs/2211.15259) | 失败检测评估方法依据；其摘要报告的基准结果也说明应认真保留简单 softmax response 对照 |
| [1903.12261v1.pdf](../references/1903.12261v1.pdf) | [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261) | 干扰基准来源，不是可靠性模型训练算法 |

本次仅核查原始论文与项目协议并提出建议；暂无本项目的基线指标或新增方法性能结论。
