# 第三轮结果：增强训练未带来稳定增益，固定阈值存在明显覆盖率迁移

2026-11-15。已按[预先记录的顺序与方案](plan.md)完成增强训练比较、固定阈值迁移和 CIFAR-10.1 独立验证。**本轮不支持将 C-Clean 替换为 C-Augmented。** D-Clean 在外部干净域的排序更好，C-Clean 在外部受扰域的 AUROC 更好；高置信错误捕获仍很有限。既有正式主模型、Demo 和课程提交包未替换。

**实际训练了什么。** ResNet-18 及 BatchNorm 状态保持冻结。只新拟合一个六特征 C-Augmented LR；C-Clean、D-Clean 及干净 6,000 张训练数据拟合的 scaler 原样复用。新模型使用这 6,000 个原图各一个干净视图和一个既有轻中度增强视图，各占 0.5 权重，总权重 6,000。干净视图有 296 个错误，增强视图有 971 个错误；12,000 条训练记录仍只对应 6,000 个原图。四个稳定性探测视图只生成特征，不单独构成训练样本。

增强种类、强度和种子均未搜索。C 的输入仍是 MSP、Entropy、Logit Margin、Prototype Margin、原预测类别概率下降和平均 JS divergence；D 额外包含两列连续距离。LR 保持 C=1、L2、lbfgs、无 class_weight、max_iter=2000、tol=1e-8。

**第一步：增强训练的收益。** 下面两列均为既有 Validation 的开发结果，不能当作新的独立测试。

| 方法 | 干净 Validation AUROC | 模拟增强 Validation AUROC | 干净 AURC | 模拟增强 AURC |
| --- | ---: | ---: | ---: | ---: |
| C-Clean | 0.942209 | 0.902884 | 0.004897 | 0.032424 |
| C-Augmented | 0.940625 | 0.903267 | 0.005081 | 0.032451 |
| D-Clean | 0.943985 | 0.901983 | 0.004681 | 0.032489 |
| Prototype-only | 0.941606 | 0.891578 | 0.004001 | 0.033645 |

C-Augmented−C-Clean 的干净 AUROC 差值为 −0.001584，95% CI [−0.003127, −0.000237]；干净 AURC 变差 +0.000184，95% CI [0.000049, 0.000366]。模拟增强 AUROC 差值只有 +0.000383，95% CI [−0.000496, 0.001246]，AURC 差值区间也包含 0。保留 90% 图片时，模拟增强域接受错误从 374 降到 372，风险差值区间包含 0。

**第二步：冻结阈值后直接迁移。** 各方法只用干净 Validation 的第 3,600 小错误分数确定阈值；之后始终接受 score≤阈值，同分全部接受。以下是实际部署式决定，不是在每个新域重新凑到 90% 覆盖率。

| 数据域 | 方法 | 实际覆盖率 | 接受错误 | 拒绝正确 | 接受风险 |
| --- | --- | ---: | ---: | ---: | ---: |
| 干净 Validation，4,000 张 | C-Clean | 90.000% | 35 | 255 | 0.9722% |
| 干净 Validation，4,000 张 | C-Augmented | 90.000% | 36 | 256 | 1.0000% |
| 模拟增强 Validation，4,000 张 | C-Clean | 74.400% | 126 | 508 | 4.2339% |
| 模拟增强 Validation，4,000 张 | C-Augmented | 74.275% | 119 | 506 | 4.0054% |
| CIFAR-10.1 干净，2,000 张 | C-Clean | 79.050% | 50 | 250 | 3.1626% |
| CIFAR-10.1 干净，2,000 张 | C-Augmented | 79.050% | 50 | 250 | 3.1626% |
| CIFAR-10.1 干净，2,000 张 | D-Clean | 78.850% | 48 | 252 | 3.0438% |
| CIFAR-10.1 增强，2,000 张 | C-Clean | 62.600% | 108 | 347 | 8.6262% |
| CIFAR-10.1 增强，2,000 张 | C-Augmented | 62.700% | 109 | 346 | 8.6922% |
| CIFAR-10.1 增强，2,000 张 | D-Clean | 62.750% | 111 | 347 | 8.8446% |

在既有模拟增强 Validation 上，C-Augmented 少接受 7 个错误，95% CI [−13, −2]；接受风险降低 0.2285 个百分点，95% CI [−0.4206, −0.0688]，同时覆盖率下降 0.125 个百分点。这个局部收益没有在外部新原图上复现。干净域选出的阈值不保证受扰域或新数据仍保留 90%，也不保证接受风险维持约 1%。

Constant 的分数全相同，同分全部接受使它在固定阈值下覆盖 100%；其固定覆盖率排序指标仍按组内随机次序的期望计算。七种方法的全部混淆矩阵、precision／recall／F1 和风险区间保存在各域 `metrics.json`，不是另行优化阈值获得的结果。

**第三步：首次使用的外部原图。** CIFAR-10.1 v6 来自[作者仓库固定版本](https://github.com/modestyachts/CIFAR-10.1/tree/d9982abb0bfc4846b8d13a11e66b887d946205d0)，共 2,000 张、每类 200 张。项目文档／代码中未找到此前使用记录，本次执行在 14:46:19 +08:00 写入模型／阈值冻结协议，开发阶段完成后才在外部阶段下载和加载图片／标签。文件通过固定 Git blob SHA-1 校验并另存 SHA-256；与原 CIFAR-10 的全部 60,000 张以及外部集合内部均未发现精确像素重复。

外部干净分类准确率为 89.05%（219 个错误），预定增强后为 74.55%（509 个错误）。增强视图使用 seed=20261116，两个域共享相同 2,000 个原图；它们是配对条件，不是 4,000 个独立新样本。外部标签只用于评估，未用于训练、特征构造、阈值选择或调参。

| 方法 | CIFAR-10.1 干净 AUROC | CIFAR-10.1 增强 AUROC | 干净 AURC | 增强 AURC |
| --- | ---: | ---: | ---: | ---: |
| MSP | 0.884686 | 0.849000 | 0.023940 | 0.082986 |
| Margin | 0.887473 | 0.847466 | 0.022899 | 0.084152 |
| Prototype-only | 0.888834 | 0.846989 | 0.021627 | 0.082390 |
| C-Clean | 0.896651 | 0.851650 | 0.021665 | 0.082575 |
| C-Augmented | 0.895921 | 0.851455 | 0.021839 | 0.082664 |
| D-Clean | 0.898782 | 0.850449 | 0.021040 | 0.082028 |

主要比较 C-Augmented−C-Clean：干净 AUROC 差值 −0.000731，95% CI [−0.002027, 0.000492]；增强差值 −0.000195，95% CI [−0.001699, 0.001405]。两域固定阈值风险差值的区间均包含 0。增强训练没有得到可确认的额外收益，也不能由此断言两模型完全等效。

D-Clean−C-Clean 的外部干净 AUROC 差值为 +0.002131，95% CI [0.000625, 0.003731]，AURC 也更低；C-Clean−D-Clean 的外部增强 AUROC 差值为 +0.001200，95% CI [0.000035, 0.002375]，但 AURC 及接受风险没有同样明确的优势。C-Clean 相对 Prototype-only 的外部干净 AUROC 改善 +0.007817，95% CI [0.001519, 0.014502]；外部增强改善 +0.004661，区间 [−0.001937, 0.011070] 包含 0。

也不能忽略简单置信度：外部增强域固定阈值下 MSP 接受 104 个错误、覆盖 62.4%、风险 8.3333%；C-Clean 接受 108 个错误、覆盖 62.6%、风险 8.6262%。这些点估计不支持“C 在所有指标上都优于 MSP”；本轮未预设该对比的差值区间，未据此挑选新赢家。

**高置信错误依然是瓶颈。** 以下是 MSP≥0.99 的错误中，被固定阈值拒绝的数量／总数及比例。

| 数据域 | C-Clean | C-Augmented | D-Clean |
| --- | --- | --- | --- |
| 干净 Validation | 0/21（0%） | 0/21（0%） | 0/21（0%） |
| 模拟增强 Validation | 0/77（0%） | 0/77（0%） | 0/77（0%） |
| CIFAR-10.1 干净 | 3/36（8.33%） | 2/36（5.56%） | 3/36（8.33%） |
| CIFAR-10.1 增强 | 4/68（5.88%） | 1/68（1.47%） | 3/68（4.41%） |

在每域都精确保留 90% 的另一种比较中，上述三种模型在四域均未拒绝任何高置信错误。外部固定阈值下捕获少量错误伴随着更低覆盖率，不能解释为这一问题已经解决。

**概率质量与排序需要分开解释。** C-Augmented 的既有干净 Validation ECE 从 0.010803 上升到 0.022338，而模拟增强 ECE 从 0.036329 降到 0.018937。外部干净／增强 ECE 分别从 0.023300／0.085891 降到 0.019305／0.063005，log loss 也略低，但外部排序与拒答错误数未相应改善。这些是点估计；没有为 ECE 或 log loss 声称显著改善。保存的 PR 指标使用 Average Precision（AP），不是梯形积分 PR-AUC。

**验证与边界。**

- 66 项测试、依赖检查通过；原图总权重、重复视图保持原目标、scaler 冻结、阈值同分／迁移／零接受和配对抽样均有测试。C-Clean／D-Clean 在原 14,000 条训练／验证查询上的分数与第二轮逐值一致。
- 两阶段独立审计均通过：12,000 条评估记录、七种方法的分数与完整风险曲线复算，四域各 2,000 次 bootstrap 完整回放；每域每方法另做 20 次显式展开重采样复核。两域共享原图计数，模型 JSON 手算、加权重新拟合及干净阈值复算一致。
- 对新增 10,000 个基础视图，从 logits 独立复算置信度与稳定性，并用池化特征复算原型差；每组 32 条查询独立检验十类最近 20 邻居的平均距离。每组按原顺序取 128 张，基础＋四变换合计 1,920 次重推理，像素哈希及 logits 逐值一致。分类器参数和 BatchNorm 状态不变。
- 规范复核发现并修复审计脚本对历史缓存缺少实际文件校验的 P2 问题，新增篡改缓存的回归测试；修复后两阶段审计重新通过。生产实验代码、模型、阈值和数值结果未改。完整 bootstrap 使用生产实现回放，另每域每方法 20 次使用独立显式重采样算法核验。
- 开发和外部正式运行分别约 24.48、18.38 秒，含本次必要缓存检查／统计等；外部耗时含下载。这不是单张线上延迟。C 仍需每张图片五次前向计算，本轮未减少成本。
- 两张汇总图已查看，曲线、阈值点、标题与图例完整。未逐张人工检查图片；精确像素哈希不排除近重复，近重复清理依赖作者数据构建过程。
- 区间为按真实类别分层、按原图配对的 95% bootstrap 分位区间；未校正多重比较，只覆盖固定模型与固定阈值的样本不确定性，不覆盖重训和开发选择。已有 Validation 继续属于开发集；CIFAR-10.1 是本项目本轮首次使用的外部数据，此后不能继续称为未见选模集。未重新评估既有官方 CIFAR-10/CIFAR-10-C 主实验。

**后续判断。** 当前保留 C-Clean 和 D-Clean 两个候选，暂不升级到 C-Augmented。若继续研究，优先在开发数据内分析高置信错误、设计固定阈值的风险／覆盖目标；新的模型选择需要再保留独立评估数据。本轮结论是“这套轻中度增强不足以继续改善 C 的排序”，不是“任何增强训练都无效”。

**产物与复现。**

- [开发阶段摘要](../../../outputs/experiments/round03/runs/reliability-round3-development-20261115-144608-113741/summary.json)、[模型参数](../../../outputs/experiments/round03/runs/reliability-round3-development-20261115-144608-113741/models.json)、[冻结协议](../../../outputs/experiments/round03/runs/reliability-round3-development-20261115-144608-113741/frozen-protocol.json)。
- [外部阶段摘要](../../../outputs/experiments/round03/runs/reliability-round3-external-20261115-144901-075313/summary.json)、[完整指标](../../../outputs/experiments/round03/runs/reliability-round3-external-20261115-144901-075313/metrics.csv)、[外部数据来源与摘要](../../../outputs/experiments/round03/runs/reliability-round3-external-20261115-144901-075313/external-source.json)。
- [开发汇总图](../../../outputs/experiments/round03/runs/reliability-round3-development-20261115-144608-113741/risk-coverage.png)、[外部汇总图](../../../outputs/experiments/round03/runs/reliability-round3-external-20261115-144901-075313/risk-coverage.png)。
- [开发独立审计](../../../outputs/experiments/round03/audits/reliability-round3-audit-20261115-145327-945749/summary.json)、[外部独立审计](../../../outputs/experiments/round03/audits/reliability-round3-audit-20261115-145327-868362/summary.json)。
- [实现](../../../src/round3_reliability.py)、[阶段运行入口](../../../scripts/run_reliability_round3.py)、[独立审计入口](../../../scripts/audit_reliability_round3.py)。

```powershell
conda activate ece4450j
python -m scripts.run_reliability_round3 --stage development --device cuda --bootstrap 2000
# 将下行路径替换为上一条命令新生成的开发结果目录；本次已保存的目录如下。
python -m scripts.run_reliability_round3 --stage external --development-run outputs/reliability-round3-development-20261115-144608-113741 --device cuda
python -m scripts.audit_reliability_round3 --run outputs/reliability-round3-development-20261115-144608-113741 --device cuda
python -m scripts.audit_reliability_round3 --run outputs/reliability-round3-external-20261115-144901-075313 --device cuda
python -m unittest discover -s tests -v
```

每次运行创建新目录，拒绝覆盖旧结果。外部阶段使用协议内的 bootstrap 数量、模型和阈值；`--bootstrap` 用于开发阶段。精确重推理要求与本次相同的 CUDA 环境。数据下载位于 `data/cifar10.1-v6/`，遵循仓库现有忽略规则。
