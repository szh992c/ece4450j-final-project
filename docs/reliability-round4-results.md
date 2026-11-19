# 第四轮结果：树融合与辅助分类器未稳定减少高覆盖率下的错误

2026-11-15。已完成[预先固定的完整方案](plan.md)：错误诊断、六特征 LR／浅层树的嵌套分组交叉验证、按门控触发的独立辅助分类器，以及冻结后的 CIFAR-10.2 新数据评估。

**本轮没有达到主要改进目标。** 相比既有 C-LR，新增候选没有在新数据上稳定减少 90% 保留率下的接受错误。Aux-LR 的外部干净 AUROC 有小幅增益，但没有转化为这一实际拒答收益；C-HGB 在开发集的排序改善未能外推。当前不替换既有正式主模型或 Demo。

**错误诊断揭示了什么。** “高置信错误”定义为主分类器 MSP≥0.99 且预测错误。异常界限只从干净 RM 训练集中正确且高置信的样本确定：Prototype Margin≤0.496982、概率下降≥0.002895、平均 JS≥0.000729，满足任意一个即计入描述性异常。

| 数据域 | 高置信错误数 | 其中至少一个信号异常 | 正确高置信样本中的异常数 | 高置信子组 JS AUROC | 子组 C-LR AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| RM 干净训练 | 52 | 34 | 417/5,177 | 0.900952 | 0.865043 |
| 干净 Validation | 21 | 11 | 269/3,426 | 0.891363 | 0.774414 |
| 模拟增强 Validation | 77 | 47 | 296/2,637 | 0.863609 | 0.805638 |
| RM 增强视图 | 129 | 76 | 521/3,991 | 0.854496 | 0.820051 |

这说明部分高置信错误的原型／稳定性信号已经异常，支持检查融合方式；它不是“按异常直接拒绝就一定更好”的证据，因为也会拒绝正确图片。训练域的 C 分数是拟合内描述，不能当作泛化成绩。全部 MSP、Entropy、Margin、原型、概率下降、JS 和 C 的子组 AUROC 及错误 ID／分数已保存。

在模拟增强 Validation 的同一 90% 保留率下，Margin 能拒绝而 C 接受的错误有 67 个；反向有 106 个，因此 C 总体接受错误比 Margin 少 39 个。只检查前一组会遗漏方法已有的收益。另按预定类别和原始记录顺序选了 12 张诊断图，未根据图像观感改标签。

**相同信息下的非线性融合。** HGB 为 HistGradientBoostingClassifier，仍只使用 C 的六个输入。外层五折、内层三折均按原图分组，同一原图的干净／增强视图不跨折；拟合只用训练折干净图片。LR scaler 在每个训练折重新拟合。HGB 仅搜索预定八组，未扩展网格或使用 Validation 选参数。

OOF 指标先在各外层折内计算，再等权汇总；下表不是把不同折模型的分数混在一起排序。

| OOF 方法 | 干净 AUROC | 增强 AUROC | 干净 risk@90 | 增强 risk@90 |
| --- | ---: | ---: | ---: | ---: |
| C-LR | 0.944328 | 0.903265 | 1.2405% | 10.4242% |
| C-HGB | 0.951498 | 0.906022 | 1.2405% | 10.4949% |
| Margin | 0.938233 | 0.894766 | 1.3331% | 10.9982% |

树−LR 的两个视图平均 risk@90 差值 95% CI 为 [−0.001204, 0.001759]；树−Margin 为 [−0.004814, −0.000840]。树只在 2/5 个外层折的平均 risk@90 优于 LR，增强域点估计也略差，因此未通过预定“稳定改善”门控，按计划启动辅助分支。最终 C-HGB 参数为 depth=3、min_samples_leaf=30、max_iter=100，来自完整 RM 训练集内部三折选择。

**独立辅助分类器。** 从 seed=314159 的独立初始化训练 CIFAR ResNet-20，16/32/64 通道、每级三个残差块、投影捷径，共 272,474 个参数。只使用原固定的 40,000 张 Classifier Train；固定 120 轮 SGD／cosine、batch=256、CUDA AMP，使用最后一轮，不用 RM、Validation 或外部数据选 checkpoint。实际耗时约 413 秒（6.9 分钟），训练增强视图准确率 99.6425%，权重重载逐值一致。

新增三个信号是辅助模型对主预测类别的支持概率、类别是否不一致、两模型概率分布的 JS。可靠性标签和最终分类类别仍来自原主模型。Aux-LR 为原 C 六特征加这三列的 LR；Aux-HGB 为同样九列的树模型，经同样的嵌套分组 CV 和八组网格选择，最终 depth=3、min_samples_leaf=100、max_iter=200。没有因为外部结果再改参数。

辅助模型的准确率低于主模型：干净／增强 Validation 为 91.75%／77.725%，主模型为 95.50%／83.95%；CIFAR-10.2 干净／增强为 78.25%／64.60%，主模型为 82.75%／70.55%。本轮验证的是这一个小模型的互补性，不代表所有辅助模型或集成方法。

**开发集结果。**

| 方法 | 干净 AUROC | 增强 AUROC | 干净接受错误@90 | 增强接受错误@90 |
| --- | ---: | ---: | ---: | ---: |
| MSP | 0.926354 | 0.890674 | 42 | 402 |
| Margin | 0.930876 | 0.889594 | 42 | 413 |
| Prototype-only | 0.941606 | 0.891578 | 41 | 418 |
| C-LR | 0.942209 | 0.902884 | 35 | 374 |
| D-LR | 0.943985 | 0.901983 | 36 | 379 |
| C-HGB | 0.952114 | 0.906022 | 35 | 373.6 |
| Aux-LR | 0.947730 | 0.903591 | 35 | 378 |
| Aux-HGB | 0.952427 | 0.902626 | 36 | 386 |

每域 4,000 张，保留 3,600 张。树分数可能同分，373.6 是对同分组随机排序的期望错误数，不是执行时接受了部分图片。C-HGB−C-LR 的干净 AUROC 增益 +0.009905，95% CI [0.001478, 0.020130]；增强 AURC 也改善 −0.002041，95% CI [−0.003995, −0.000499]。但两个域 risk@90 的差值区间均包含 0。

**新的独立数据：CIFAR-10.2。** 最终模型和阈值在 15:31:20 +08:00 冻结，之后才获取作者仓库 `cifar102_test.npz`。只使用其 2,000 张 test 图片，未使用 10,000 张 train；与原 CIFAR-10 60,000 张、已见 CIFAR-10.1 2,000 张及集合内部均无精确像素重复，2,000 张全部纳入。来源、固定 commit／Git blob／SHA-256 和有序纳入清单已保存，并由独立审计重建验证。近重复不由精确哈希保证。

本表使用的是全新的 CIFAR-10.2，不能把数值与上一轮 CIFAR-10.1 当成同一测试集上的前后变化。干净分类错误为 345 个，预定轻中度增强后为 589 个；两个视图共享同一批原图。

| 方法 | 干净 AUROC | 受扰 AUROC | 干净 AURC | 受扰 AURC | 干净接受错误@90 | 受扰接受错误@90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MSP | 0.838475 | 0.815328 | 0.053003 | 0.118713 | 230 | 449 |
| Margin | 0.844054 | 0.812972 | 0.049543 | 0.116280 | 232 | 457 |
| Prototype-only | 0.841277 | 0.810621 | 0.049739 | 0.116271 | 235 | 454 |
| C-LR | 0.851677 | 0.821087 | 0.047836 | 0.113518 | 222 | 440 |
| D-LR | 0.849114 | 0.818974 | 0.049129 | 0.114925 | 223 | 441 |
| C-HGB | 0.848648 | 0.819635 | 0.051897 | 0.115373 | 223 | 443 |
| Aux-LR | 0.856834 | 0.821883 | 0.046937 | 0.112493 | 222 | 447 |
| Aux-HGB | 0.851791 | 0.817422 | 0.050530 | 0.116192 | 224 | 454 |

每域保留 1,800 张。相对原 C-LR，C-HGB 在干净／受扰域多接受 1／3 个错误，Aux-LR 为 0／7 个；这些 risk@90 差值区间均包含 0，没有确认的主要指标改善。C-HGB 的外部干净 AURC 反而增加 +0.004061，95% CI [0.000320, 0.008475]。

Aux-LR 有一个真实但有限的正面结果：干净 AUROC 相比 C-LR 增加 +0.005158，95% CI [0.000693, 0.009518]；受扰增益 +0.000797 的区间 [−0.004350, 0.006114] 包含 0。相对 MSP，Aux-LR 的外部干净／受扰 AURC 均更低，但 risk@90 差值区间均包含 0。不能把所有指标都表述为失败，也不能仅凭 AUROC 改善就宣称实际拒答更好。

**固定阈值迁移。** 所有阈值只由干净 Validation 的 90% 目标覆盖率确定；新数据不重新选阈值，score≤cutoff 时接受，同分全接受。

| 外部域 | 方法 | 实际覆盖率 | 接受错误 | 拒绝正确 | 接受风险 |
| --- | --- | ---: | ---: | ---: | ---: |
| 干净 | C-LR | 77.25% | 118 | 228 | 7.6375% |
| 干净 | C-HGB | 78.20% | 130 | 221 | 8.3120% |
| 干净 | Aux-LR | 77.80% | 121 | 220 | 7.7763% |
| 干净 | Aux-HGB | 77.70% | 118 | 219 | 7.5933% |
| 受扰 | C-LR | 62.40% | 154 | 317 | 12.3397% |
| 受扰 | C-HGB | 63.35% | 171 | 315 | 13.4964% |
| 受扰 | Aux-LR | 62.00% | 163 | 334 | 13.1452% |
| 受扰 | Aux-HGB | 62.65% | 173 | 331 | 13.8069% |

C-HGB 相比 C-LR 的固定阈值风险增加，干净差值 +0.6745 个百分点，95% CI [0.1270, 1.2438]；受扰 +1.1567 个百分点，95% CI [0.4208, 1.9599]。同时覆盖率各增加 0.95 个百分点，必须共同解释。Aux-LR 的两域固定阈值风险差值区间包含 0。固定阈值表现没有支持全面升级到新候选。

**高置信错误与辅助信息的局限。** 下表为外部 MSP≥0.99 错误中被拒绝的数量／总数。

| 方法 | 干净@90 | 受扰@90 | 干净固定阈值 | 受扰固定阈值 |
| --- | --- | --- | --- | --- |
| C-LR | 0/94（0%） | 0/105（0%） | 1/94（1.06%） | 3/105（2.86%） |
| C-HGB | 0/94（0%） | 0/105（0%） | 4/94（4.26%） | 7/105（6.67%） |
| Aux-LR | 0/94（0%） | 0/105（0%） | 2/94（2.13%） | 3/105（2.86%） |
| Aux-HGB | 1/94（1.06%） | 0/105（0%） | 8/94（8.51%） | 9/105（8.57%） |

辅助模型只在 16/94 个干净高置信错误、23/105 个受扰高置信错误上与主模型预测不同；其余 78／82 个仍给出相同的错误类别。分歧信号有一定互补性，但远未覆盖大多数目标错误。捕获更多高置信错误也可能以漏掉其他错误为代价，不能只看子组捕获数。

**验证、成本与限制。**

- 71 项测试及依赖检查通过。新增检查覆盖原图分组、训练折 scaler、非线性交互、辅助信号方向、小模型梯度、随机裁剪／翻转复现及不修改输入。规范与方案两路复核发现的输入摘要、诊断字段和外部纳入审计问题均已修复。
- 两套嵌套 CV 的 10 个外层模型对（LR／HGB）重新拟合后 OOF 分数逐值一致，30 个内层分区互斥／覆盖检查通过。内层候选核验保存指标的算术与选优顺序，未在审计中重新训练全部内层候选；最终选参和训练代码经过复核。
- 两套 CV 的配对 bootstrap，以及四个开发／外部域各 2,000 次固定模型 bootstrap 完整回放一致；另对 CV 每域 20 次、评估每域每方法 20 次显式展开抽样，用独立秩和／风险实现核验。完整回放使用生产指标实现，不能称全部抽样都由独立算法重新计算。
- 两域合计 4,000 个外部视图（2,000 个独立原图）的主特征、辅助概率／分歧／JS 复算通过；独立检查每域 32 条查询的十类邻居平均距离。抽查外部主模型 1,280 次基础／变换推理及开发／外部辅助模型共 512 次推理，合计 1,792 次，logits 逐值一致；主模型和辅助模型 BatchNorm／参数状态不变。
- 外部 Git blob、旧数据摘要、完整有序纳入／排除清单和两域 ID／标签均独立核验。两张风险曲线与 12 张诊断案例图已查看，未逐张查看全部外部样本。
- C-HGB 不增加相对 C-LR 的分类器前向次数；Aux 模型需要主模型原图＋四视图，再加一次较小辅助模型前向。没有对单张线上延迟作基准测试。
- 所有区间是固定模型的 95% 配对 bootstrap 分位区间，未校正多重比较，不包括选模／重训不确定性。OOF 的重叠训练折也使其区间不能替代重复训练研究。既有 Validation 属于开发集；CIFAR-10.2 本轮首次用于测试，此后不能再作为未见选模证据。未复用 CIFAR-10.1 来挑选新模型。

**执行中的修正。** 辅助训练入口最初误读划分清单字段，在任何训练前已改为调用现有划分校验函数；失败目录保留。两次原始文件端点下载遇到断连／超时，随后通过 GitHub Git blob API 获取完全相同的固定对象，blob SHA-1 与 SHA-256 验证通过，下载路径记录在 `data/cifar10.2/download-source.json`。没有因此重新训练、改阈值或按外部结果改参数。

**后续判断。** 以高覆盖率下减少接受错误为目标，暂保留 C-LR。若报告重点是排序，可如实呈现 Aux-LR 的干净 AUROC 增益和计算代价；若继续改进，应先明确允许的覆盖率／风险取舍，并为后续模型另留独立评估数据。本轮仅检验这八组浅层树和一个较小辅助模型，不能推断所有非线性融合或独立分类器都无效。

**主要产物。**

- [诊断与非线性 CV 摘要](../../../outputs/experiments/round04/runs/reliability-round4-nonlinear-20261115-152224-905566/summary.json)、[完整诊断](../../../outputs/experiments/round04/runs/reliability-round4-nonlinear-20261115-152224-905566/diagnostic.json)、[错误逐图 CSV](../../../outputs/experiments/round04/runs/reliability-round4-nonlinear-20261115-152224-905566/diagnostic-errors.csv)。
- [辅助训练摘要](../../../outputs/experiments/round04/runs/reliability-round4-auxiliary-20261115-152324-474409/summary.json)、[开发评估](../../../outputs/experiments/round04/runs/reliability-round4-finish-20261115-153056-846355/summary.json)、[冻结协议](../../../outputs/experiments/round04/runs/reliability-round4-finish-20261115-153056-846355/frozen-protocol.json)。
- [外部评估](../../../outputs/experiments/round04/runs/reliability-round4-external-20261115-153734-369950/summary.json)、[来源与纳入清单](../../../outputs/experiments/round04/runs/reliability-round4-external-20261115-153734-369950/external-source.json)。
- [完整指标 CSV](../../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/metrics.csv)、[高置信错误 CSV](../../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/high-confidence.csv)、[辅助行为](../../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/auxiliary-behavior.json)。
- [开发曲线](../../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/development-risk-coverage.png)、[外部曲线](../../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/external-risk-coverage.png)、[12 张诊断图](../../../outputs/experiments/round04/analysis/reliability-round4-analysis-20261115-153856-797887/diagnostic-cases.png)。
- [开发／CV 审计](../../../outputs/experiments/round04/audits/reliability-round4-audit-20261115-153224-665387/summary.json)、[外部审计](../../../outputs/experiments/round04/audits/reliability-round4-audit-20261115-153856-932264/summary.json)。

复现本轮（各命令都会创建新目录；后续参数应使用各自刚生成的路径，下面保留本次路径供直接回放）：

```powershell
conda activate ece4450j
python -m scripts.run_reliability_round4 --stage nonlinear --device cuda
# 仅当 nonlinear 摘要 auxiliary_required=true 时运行辅助训练。
python -m scripts.train_auxiliary_round4 --nonlinear-run outputs/reliability-round4-nonlinear-20261115-152224-905566 --device cuda
python -m scripts.run_reliability_round4 --stage finish --nonlinear-run outputs/reliability-round4-nonlinear-20261115-152224-905566 --auxiliary-run outputs/reliability-round4-auxiliary-20261115-152324-474409 --device cuda
# 完成 finish、模型和阈值冻结后再获取新测试文件；此步用于原始端点不稳定时。
python -m scripts.fetch_cifar102
python -m scripts.run_reliability_round4 --stage external --development-run outputs/reliability-round4-finish-20261115-153056-846355 --device cuda
python -m scripts.audit_reliability_round4 --run outputs/reliability-round4-finish-20261115-153056-846355 --device cuda
python -m scripts.audit_reliability_round4 --run outputs/reliability-round4-external-20261115-153734-369950 --device cuda
```

若门控不需要辅助模型，finish 命令省略 `--auxiliary-run`。审计入口接受完成的 finish／external 目录，nonlinear 的 CV 通过 finish 审计。原模型、原实验源码和课程材料包均保留。
