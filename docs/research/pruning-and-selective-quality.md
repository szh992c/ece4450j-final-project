# 剪枝与拒答质量：其他方法的原文核查及后续建议

2026-11-17。**当前应优先借鉴跨出口信息复用与选择性风险训练，再考虑改变主干的动态跳块或通道剪枝。** SkipNet、BlockDrop、DepGraph 能改变计算成本，但论文中的准确率／FLOPs 收益不能证明本项目接受后错误风险改善。ZTW、BYOT 提供改善出口预测的办法；SelectiveNet 的目标更贴近固定覆盖率下的拒答质量。

本次是研究与建议：阅读原论文、作者代码并核对当前实现，没有安装新剪枝依赖、训练候选、修改模型或运行新的质量／性能实验。下文的适配设计不是已批准的第十轮计划，不改变第九轮停止决定。

[当前进度](../project-status.md) · [第九轮结果](../experiments/round09/results.md) · [前次提前退出核查](early-exit-and-low-cost-rm.md)

## 1. 当前证据支持解决什么问题

- 第九轮 D1 是 layer3 三个输出摘要上的 LR，目标为冻结最终分类器出错。其五折 M 比早期 MSP 低 0.333333 pp，但与末层 RM 组成策略后，最好的 Policy M 仅降低 0.148148 pp，未达到预定 0.20 pp 门槛。2% 策略在受扰域新拦下 8 个原 RM 接受的错误，为维持 90% 接受又补入 4 个错误，净收益为 4 个。来源：[结果与集合分解](../experiments/round09/results.md)。
- 高置信子组定义为 **layer3 MSP≥0.975、最终分类仍错误**。Policy 干净／受扰分别有 16／27 个这种错误，所有非零 D1 早拒策略都未提前拦下它们。完整 RM 在全体 10% 离线拒答预算下还漏过其中 9／24 个；受扰子组只占其全部漏错的 24/153，不能归因全部受扰风险。来源：[完整基线与子组](../../outputs/experiments/round09/analysis/early-error-round9-analysis-20261116-174900/baseline-comparisons.json)、[实际策略记录](../../outputs/experiments/round09/runs/early-error-round9-20261116-170600/stage-b/candidates.json)。
- D2 将输入增为 259 维后，训练／留出 M 为 5.087963%／7.222222%，没有通过筛查。增加模型容量是否有效需要新验证；现有数据不支持直接断定更大 MLP 会解决盲区。来源：[五折结果](../experiments/round09/results.md)。
- layer3 后仅剩约 24.17% 主干 MAC；在 90% 接受预算下，仅提前拒答即使门控免费，也最多减少约 2.42% 主干 MAC。这个约束不适用于大量图片提前返回类别或提前跳块，也不是端到端时延上限。来源：[结构核算](early-exit-and-low-cost-rm.md)、[第九轮预算](../experiments/round09/plan.md)。

据此，最直接的问题是：**哪些早期信号能增加对末层 RM 漏错的识别，以及训练目标能否把这些信号转化为同预算的净风险下降。** 改变阈值、改善概率校准和改变计算路径都不能单独保证这个结果。

## 2. 方法原理与适用范围

| 方法 | 已核验的原方法 | 对当前任务的适用性 | 重训与主要限制 |
| --- | --- | --- | --- |
| **SelectiveNet，ICML 2019** | 共享表示后设置分类 f、选择 g、辅助分类 h 三个头；联合最小化接受部分的预测损失与覆盖率不足惩罚 | 直接针对 risk–coverage 权衡；可参考其目标设计 | 原方法联合训练主干与各头，非现成早拒接口；冻结最终类别的改造只能学会拒绝，不能修复分类器。[论文 §2、§4–5](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf) |
| **ZTW，NeurIPS 2021** | 冻结预训练主干；后一个出口接收前一个出口 logits，阻断跨出口梯度，再训练加权几何集成 | 利用同一前向的预测历史，增加单个 layer3 摘要之外的信息 | 原方法提前返回类别；用于预测最终错误是本项目适配。共同错误仍可能高置信；增加出口会增加头与路由成本。[论文 §3、Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/149ef6419512be56a93169cd5e6fa8fd-Paper.pdf) |
| **BYOT，ICCV 2019** | 深头向浅头提供蒸馏；联合真实标签 CE、预测 KL 与特征提示 L2，训练主干与多个分类头 | 改善早层表示与浅层分类能力，原文包含 ResNet18 | 教师一致率不是错误检测能力；教师高置信错误也可能被传递。冻结主干只加 CE+KL 属于借鉴版。[论文 §3、Tables 1–3](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhang_Be_Your_Own_Teacher_Improve_the_Performance_of_Convolutional_Neural_ICCV_2019_paper.pdf) |
| **SkipNet，ECCV 2018** | gate 根据已有激活逐块选择执行或绕过，监督学习与策略梯度联合优化 | 能在多个位置减少残差块计算；最终仍输出类别 | 改变分类路径，需重新训练／评估；不能视为现有最终错误标签上的探针。公开 CIFAR 的部分 forward 先算块再乘 mask。[论文 §3–4](https://arxiv.org/pdf/1711.09485)、[作者 forward](https://github.com/ucbdrive/skipnet/blob/4825e53aaf72a505c3328cd89ad27533946d8a96/cifar/models.py#L438) |
| **BlockDrop，CVPR 2018** | 独立 policy CNN 从原图一次生成全部跳块决策；正确分类时奖励少用块，错误时惩罚；课程训练后联合微调 | 学习准确率与计算量权衡，能绕开单个晚出口的省算上限 | 需要新 policy、主干微调与真实条件执行；残差跨 stage 的 shortcut/downsample 仍需保留。[论文 §3–4](https://arxiv.org/pdf/1711.08393)、[作者条件路径](https://github.com/Tushar-N/blockdrop/blob/ec52b36d38dc21335df539ac24e51462c6012b5c/models/resnet.py#L26) |
| **DepGraph／Torch-Pruning，CVPR 2023** | 建模残差等层间依赖，以参数组物理删除通道；重要性规则可选，剪后微调 | 提供所有图片都更便宜的结构化压缩对照 | 不提供拒答能力；特征、类别预测和可靠性分数均可能改变，需重拟 RM 和校准。[论文](https://openaccess.thecvf.com/content/CVPR2023/html/Fang_DepGraph_Towards_Any_Structural_Pruning_CVPR_2023_paper.html)、[作者 ResNet18 示例](https://github.com/VainF/Torch-Pruning/blob/c3be4903186ddbf284c109dcb2147a380f26265e/README.md#L92) |

跳过残差块、删除通道、提前返回类别、提前最终拒答是四种不同输出／执行方式。方法的准确率、计算量或中间出口拒绝率不能混用成本项目的接受内风险、人工接管率和实测延迟。

### SelectiveNet 的目标怎样借鉴

原论文定义选择函数 g、覆盖率 φ(g)=E[g(x)] 和选择性风险：

`R(f,g) = E[loss(f(x),y) × g(x)] / E[g(x)]`，约束 `φ(g) ≥ c`。

训练以可微预测损失优化归一化风险，增加 `λ × max(0, c−mean(g))²`；同时用全样本辅助分类头 h 的损失避免表示只在早期选中的子集上学习。原论文训练的 CE 与测试的 0/1 接受错误仍是两个口径。来源：[论文 §2、§4.1–4.2](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf)。

对于冻结最终分类器的探针，可在训练内使用真实最终错误 `e_i=1[final(x_i)≠y_i]`，比较 BCE 与 `sum(g_i e_i)/sum(g_i) + coverage penalty`。这应标为 **SelectiveNet-inspired frozen-classifier gate**；仅改变 g，不具备原方法联合塑造主干表示的作用，不自动继承论文结果或风险保证。

这里 g 表示软接受分数：若 BCE 头输出 g，训练标签应为 `1−e`；若保留当前错误概率输出 `p_error`，选择性目标中使用 `g=1−p_error`。g 不因选择性训练就自动成为校准正确概率。

还有一个部署边界：**早期存活率不等于最终接受率**。如果早拒后还有末层 RM，训练／验证必须核对整个路线的最终接受集合。单独把早期 g 的目标设为 90%，再叠加末层拒答，不能宣称整体仍以 90% 覆盖运行。整体训练目标或校准规则需要在下一轮正式计划中明确，并先保留独立损失对照，避免同时改变多个因素。

作者发布代码与论文有需核对的差异：[selective_loss](https://github.com/geifmany/selectivenet/blob/a6d0a8fd33dae61da910b61a2aae93102d2d4869/models/cifar10_vgg_selectivenet.py#L217) 未显式除以 mean(g)；[calibrated_coverage 工具](https://github.com/geifmany/selectivenet/blob/a6d0a8fd33dae61da910b61a2aae93102d2d4869/selectivnet_utils.py#L23) 从默认预测集合取分位数，而论文 §5 要求独立验证集。实现时应按预先选定的公式和划分核验，不能把旧代码直接作为本项目正确校准流程。

### ZTW 与 BYOT 怎样帮助出口质量

ZTW 让后一个出口利用前一个出口的判断，并在 log-probability 空间学习加权集成。论文 §3 说明几何集成可以降低某个出口单独高置信答错对退出的影响；若多个出口共同错，它仍不能保证发现错误。其主干 wrapper 要求 `forward_generator` 等接口，不能直接把作者的自定义 ResNet 当作本项目 checkpoint。来源：[论文 §3](https://proceedings.neurips.cc/paper_files/paper/2021/file/149ef6419512be56a93169cd5e6fa8fd-Paper.pdf)、[作者 wrapper](https://github.com/gmum/Zero-Time-Waste/blob/8341f3a6215a88171427472534ef53a9385f8cd8/ztw_cv/architectures/early_exits/ztw.py#L61)。

可参考 layer2→layer3 的预测复用或同次前向的跨层分歧。在线门控只能使用已经算到的出口，不能读取尚未计算的最终 logits、最终 ConfidNet 或 early–final 分歧。这是拟议适配；本项目现有独立 SDN 头没有实现 ZTW cascade。[当前出口训练，第242行](../../scripts/run_early_exit_round7.py)、[当前路由，第26行](../../src/early_exit.py)。

BYOT 原方法联合训练整个网络。[作者当前仓库](https://github.com/ArchipLab-LinfengZhang/pytorch-self-distillation-final/blob/47ca93b6a60baaaf127a762e9f19bc70f4f0ffed/README.md#L3) 明确是期刊版本；[训练代码](https://github.com/ArchipLab-LinfengZhang/pytorch-self-distillation-final/blob/47ca93b6a60baaaf127a762e9f19bc70f4f0ffed/train.py#L149) 的特征适配实现与 ICCV 版本有差异。因此第一步若冻结主干，只比较真实标签 CE 与 CE+KL，需要称为蒸馏出口基线。教师错误不能靠教师一致性诊断；最终质量必须用真实类别计算。

### 动态跳块和通道剪枝的工程边界

SkipNet 的已读 CIFAR forward 在 `group*_layer*` 计算后再乘 mask；BlockDrop 作者明确把训练 batch mask 与 `forward_single` 区分，后者才按决策跳过块。跳块 mask、FLOPs 推算和真实省时是三个不同证据。跨 stage 仍执行 shortcut/downsample，不能用任意 identity 代替异形块。[SkipNet L438–472](https://github.com/ucbdrive/skipnet/blob/4825e53aaf72a505c3328cd89ad27533946d8a96/cifar/models.py#L438)、[BlockDrop L26–72](https://github.com/Tushar-N/blockdrop/blob/ec52b36d38dc21335df539ac24e51462c6012b5c/models/resnet.py#L26)。

BlockDrop 的微调优化器包含 policy 与 ResNet 两套参数：[finetune.py L196](https://github.com/Tushar-N/blockdrop/blob/ec52b36d38dc21335df539ac24e51462c6012b5c/finetune.py#L196)。其 ImageNet 表中的计算量下降与另一组硬件时延表应分开；SkipNet 的 gate FLOPs 和 BlockDrop 的 policy 成本也要计入。本项目没有运行这两套方法，不能报告预期的质量提升或加速百分比。

Torch-Pruning 官方有 torchvision ResNet18 依赖图与高层剪枝示例，建图时需启用 Autograd，保护最终十分类输出维度。当前 `eval().requires_grad_(False)` 的冻结路径不能原样用于依赖分析。删通道后，应重新生成特征、原型、错误标签并拟合 RM；不能继续把旧 RM／旧门槛当作新网络的有效校准。来源：[依赖图与高层 API](https://github.com/VainF/Torch-Pruning/blob/c3be4903186ddbf284c109dcb2147a380f26265e/README.md#L92)、[本项目 RM 输入，第19行](../../src/reliability_features.py)。本次只核对文档，未安装或验证本地版本兼容。

## 3. 建议的下一步对照

以下是工程建议，仍需新的有界计划、训练预算和预先固定的评价协议。

1. **先固定主分类器，检验增量信号**：原 SDN+D1 作为基线；增加两个深度的预测信息复用，保持相同最终错误目标；先单独验证输入改变是否增加末层 RM 漏错检出。对新输入控制维度、正则与训练／留出差距，不将 D2 的失败重新包装为已证明有效的新网络。
2. **相同输入比较训练目标**：BCE 与归一化选择性风险／覆盖惩罚各自形成候选；在训练内选轮，记录干净与受扰逐 epoch 曲线。为早拒＋末层 RM 明确总覆盖和补回集合的计数规则；不能只以 BCE、AP 或 ECE 最优选模型。
3. **出口能力单独对照**：真实标签 CE 与 CE+KL，验证是否能改善中间分类而非仅拟合教师。若使用 ZTW 训练 cascade，应与不复用预测的同结构头比较；不把多个组件同时带来的变化全部归给剪枝。
4. **冻结路线质量不足时再决定是否重训主干**：BYOT 联合训练，或 BlockDrop 式动态路径，是新的分类器实验。所有实际预测与错误标签重算，可靠性模型重新拟合；原完整分类器保留为配对参照。DepGraph 可作为更简单的整体压缩对照，但同样需要微调与重新校准。

优先指标继续是 **同一 90% 接受预算下的 M、干净／受扰 risk@90**。沿用第九轮开发尺度时可将 M 至少降低 0.20 pp、干净风险增加≤0.10 pp 作为待确认筛查值；新计划应明确是否沿用，不能事后因结果不理想放宽。另记录“新拦下原 RM 漏错−补回错误”、高置信最终错误召回配合正确图误拒、训练／留出差距。AP、AUROC、Brier、ECE 是辅助指标。

风险控制可参考已有 [RC-EENN 原文](https://arxiv.org/html/2405.20915v2)与[前次限定](early-exit-and-low-cost-rm.md)：阈值校准控制的是特定损失，不能创造缺失的错误排序信号，也不能直接保证漂移域的接受内风险。

质量通过后再测 resident CPU input→CPU decision 的完整延迟、P95、batch128 吞吐与实际跳过工作。使用同轮适当优化的完整 RM 为参照，统计 gate、额外出口和同步成本。已有数据均有历史使用；分组验证、重新增强或 bootstrap 不能变成新的独立确认，正式升级仍需要未用数据设计。[当前数据状态](../project-status.md)。

## 4. 本次来源与验证范围

核查使用原论文和作者仓库；以固定提交链接说明代码行为。读取的来源不是已安装／运行的第三方依赖。

| 作者仓库 | 本次固定提交 | 已读关键位置 |
| --- | --- | --- |
| ucbdrive/skipnet | `4825e53aaf72a505c3328cd89ad27533946d8a96` | CIFAR `models.py:438`、`train_rl.py:188` |
| Tushar-N/blockdrop | `ec52b36d38dc21335df539ac24e51462c6012b5c` | `models/resnet.py:26`、`finetune.py:196` |
| gmum/Zero-Time-Waste | `8341f3a6215a88171427472534ef53a9385f8cd8` | `ztw_cv/architectures/early_exits/ztw.py:61,87`、`architectures/resnets.py:73` |
| ArchipLab-LinfengZhang/pytorch-self-distillation-final | `47ca93b6a60baaaf127a762e9f19bc70f4f0ffed` | README期刊版本声明、`train.py:149` |
| geifmany/selectivenet | `a6d0a8fd33dae61da910b61a2aae93102d2d4869` | 三头结构、`selective_loss:217`、`selectivnet_utils.py:23` |
| VainF/Torch-Pruning | `c3be4903186ddbf284c109dcb2147a380f26265e` | README依赖图、Autograd、ResNet18与BasePruner示例 |

主线程另外下载论文到内存并抽取文本，交叉核对 SelectiveNet、BYOT、ZTW 目标；没有把论文结果移作本项目实测。PDF SHA-256 分别为 `121c044e3fc396f0b274a1bdbbddd1f73f016814ee76a7aed8a6898fb51388f9`、`49ec476fb2647014c6673a8f1d51ca7b07c417f31d23553d83ab2f9db0d2f501`、`022c274921a4f51c6808aa03d670500e47387a933121caf7258cfb70a991e68f`。背景核查独立阅读动态跳块、出口训练与选择性风险方法；当前实现与数值沿用已审计的实验产物。

未做：完整第三方实验复现、新训练、误差区间重算、PyTorch剪枝适配或 GPU时延。这里的优先级是工程判断，预期质量收益尚未证实。
