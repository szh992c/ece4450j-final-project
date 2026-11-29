# SURE 改进候选与先例核查

调研与复核完成于 2026-11-28 至 2026-11-29。用户提出在引用 SURE 的基础上修改训练或增加模块。本记录保留候选设计时的文献核查、预测诊断和实验建议。随后第十七轮完成了 12,000 张 Train 上的两种子八组消融，组合相对受扰 CE 的 M 增加 0.7477 pp，干净 accuracy 下降 1.1920 pp，完整训练筛选未通过。仅同图正确性排序相对 SURE 的 M 下降 1.6306 pp，干净 accuracy 平均下降 0.0128 pp。后续实测与固定协议见[第十七轮结果](../experiments/round17/README.md)。

## 结论与贡献归属

2026-11-29 按用户决定，SURE 在项目中作为文献 baseline。C25-A 为收益有限的既有项目方案，最终主方法待进一步验证。第十七轮的配对受扰监督与正确性排序作为组合改进探索，已有组件引用原作者，项目工作记录具体适配、配对设计和八组增量消融。完整组合未通过预设门槛，仅排序的结果仍限于两个种子的小规模历史 Validation。[项目当前定位](../project-status.md#方法定位)

建议优先测试配对受扰监督与跨视图正确性排序，让同一原图的正确预测视图获得更高置信度。SURE、RegMixup、CRL、SAM、SWA、AugMix 和选择性风险训练均有明确先例，方法中采用的模块应逐项引用。组合是否形成有价值的新贡献，需要最近先例核查、增量消融和跨扰动验证支持。[SURE](https://arxiv.org/html/2403.00543#S3)、[CRL](https://proceedings.mlr.press/v119/moon20a.html)、[AugMix](https://arxiv.org/html/1912.02781#S3)、[SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html)

原团队已在 2026-03-04 的预印本中提出 SURE+，采用 RegMixup、RegPixMix、Friendly SAM 和 EMA/ReBN，并移除 CRL 与余弦分类头。这些改动已有直接先例。作者仓库 README 将 F-SAM 描述为 Fisher information guided，论文正文、参考文献及项目页使用 Friendly Sharpness-Aware Minimization，本记录采用论文中的称谓。正式适配需进一步核对优化器源码与固定 commit。[SURE+ 正文与附录 E](https://arxiv.org/html/2603.03903#S4)、[作者代码](https://github.com/Intellindust-AI-Lab/SUREPlus)、[作者项目页](https://intellindust-ai-lab.github.io/projects/SUREPlus/)

## 当前实现与已有失败的诊断

源码的 `sure_loss` 使用普通 crop/flip 视图的 CE 和累计正确历史 CRL，再加独立 RegMixup CE。历史按训练 ID 记录，随机增强共用同一 ID 的累计正确次数。训练包含完整 SAM 两步，每步有原图与 Mixup 两次前向。实际训练目标共计 CE、RegMixup 和 CRL 三项。候选实验需要显式加入配对受扰监督，保存各视图的正确性并检查更新时机。[SURE 实现](../../src/sure_training.py)、[实际固定配方](../experiments/round16/plan.md)、[配对评价实现](../../src/round16_evaluation.py)

本次重新读取 15 个评价阶段、45 份 NPZ，校验原 manifest 摘要和源 CIFAR 标签，从 logits 或保存的类别概率独立生成预测、错误、排序、接受集合、risk@90 与 AURC，40 万次预测事件的公开指标均一致。原 CIFAR-10-C 缓存的两个槽位保存同一受扰视图，本次每个条件只计算一次。每个 seed 有 10,000 张原图，risk@90 接受 9,000 张，同分使用原项目的固定 ID SHA-256 排序。[公开指标](../experiments/round16/evidence/metrics.csv)、[原预测阶段](../../outputs/experiments/round16/runs/comparison-20261126/evaluation/)

| 历史条件 | MSP accuracy | SURE accuracy | MSP risk@90 | SURE risk@90 | SURE−MSP risk，pp | MSP Excess-AURC | SURE Excess-AURC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 干净 | 94.7280% | 95.8000% | 1.7178% | 1.0133% | −0.7044 | 0.005159 | 0.002406 |
| CIFAR-10 配对受扰 | 84.1900% | 86.3260% | 10.7333% | 8.4311% | −2.3022 | 0.020976 | 0.013125 |
| Gaussian noise，强度 1 | 79.8280% | 79.2540% | 15.5822% | 15.8111% | +0.2289 | 0.035451 | 0.032308 |
| Gaussian noise，强度 3 | 38.4220% | 36.6300% | 59.7800% | 61.1289% | +1.3489 | 0.197446 | 0.170938 |

表中为五个 seed 的等权均值。Excess-AURC 本次新增为描述性诊断，采用比例单位。对每个模型自己的错误集合，将全部正确预测排在错误之前得到离散 oracle 曲线，计算实际 AURC 与 oracle AURC 的差，再跨 seed 平均。该诊断尚未计算区间。高斯噪声条件的 accuracy 下降和 Excess-AURC 改善同时出现，支持同时测试分类鲁棒性与高覆盖率排序，具体收益仍需新实验测量。[AURC 定义实现](../../src/round16_evaluation.py)、[原始阶段](../../outputs/experiments/round16/runs/comparison-20261126/evaluation/)

另在 seed 142、242 的历史 CINIC selection 上，对现有 SURE logits 做固定 p=2 的归一化 MaxLogit 排序。每 seed、每视图 33,710 张原图，接受 30,339 张，校验两个阶段 manifest、logits 和源标签后复算。MSP 的两 seed 平均 M 为 27.7646%，归一化 MaxLogit 为 27.8651%，变化 +0.1005 pp。该已发表评分规则的固定版本在此次开发诊断中退步，保留这个负结果。训练期 LogitNorm 的机制需要另外评价。[评分先例](https://proceedings.mlr.press/v244/cattelan24a.html)、[历史开发 logits](../../outputs/experiments/round16/runs/comparison-20261126/evaluation/selection/)

## 相关方法与可借鉴机制

| 原方法 | 已核实机制 | 本项目适用性与贡献边界 | 原文 |
| --- | --- | --- | --- |
| SURE，CVPR 2024 | CE、RegMixup、累计训练正确次数的 CRL、余弦头、SAM、SWA | 已完成项目适配与五 seed 历史比较，算法贡献归原作者 | [正文](https://arxiv.org/html/2403.00543#S3) |
| CRL，ICML 2020 | 根据历史正确频率约束不同样本的置信度相对次序 | 已包含于 SURE，新增设计需说明视图监督、配对和目标变化 | [论文](https://proceedings.mlr.press/v119/moon20a.html) |
| AugMix，ICLR 2020 | 同图多条增强链混合，以及原图和两个增强视图的 JSD 一致性 | 可仅变换现有 Train 图片，普通 AugMix/JSD 作为直接对照。原文已报告 AugMix 与 Mixup 同用时的退步，需要控制相互作用 | [方法与消融](https://arxiv.org/html/1912.02781#S3)、[代码](https://github.com/google-research/augmix) |
| RankMixup，ICCV 2023 | 使用原图与 Mixup 图的置信度次序及混合系数次序代替混合标签监督 | 跨视图排序有最近先例。拟议变化是保留标签的受扰视图、正确性决定排序方向，并检查反向正确性情况 | [正文 3.2–3.4](https://arxiv.org/html/2308.11990#S3) |
| SelectiveNet，ICML 2019 | 共享骨干的分类、选择和辅助分类头，优化接受样本上的分类损失与覆盖率约束 | 可作为次选模块来源，固定 90% 覆盖目标需单列。增加头和覆盖损失已有先例 | [论文](https://proceedings.mlr.press/v97/geifman19a.html) |
| ConfidNet，NeurIPS 2019 | 预测真实类别概率 TCP，先训练头再微调复制的置信度编码器 | 本项目已有历史适配。单纯新增正确性/TCP 头的先例明确，需利用配对视图监督并与原头作公平对照 | [原文](https://arxiv.org/html/1910.04851v2#S2)、[项目历史核查](confidence-heads-and-related-work.md) |
| LogitNorm，ICML 2022 | 在训练 CE 中对整条 logit 向量做 L2 归一化 | 余弦头归一化特征和权重，整条 logit 向量的范数仍可变化，二者作用位置不同。收益需实测，当前固定 p=2 后处理结果退步 | [正文 3.2、5](https://arxiv.org/html/2205.09310#S3)、[代码](https://github.com/hongxin001/logitnorm_ood) |
| OpenMix，CVPR 2023 | 将 ID 与 outlier 混合，增加第 K+1 个 reject 输出 | 主实验用 300K RandImages，论文也测试 Gaussian/Rademacher/Blob 合成 outlier。采用合成版本时需明确版本，十类接口和监督方式需另作适配 | [正文 4、附录 A.1](https://arxiv.org/html/2303.17093#S4) |
| SURE+，2026 预印本 | RegPixMix、Friendly SAM、EMA/ReBN，线性头和去除 CRL | 作为直接先例及未来效果基线。公开配方包含 PixMix 辅助图集，其来源和生成依赖需要核查后判断数据约定 | [正文与附录 E](https://arxiv.org/html/2603.03903#S4)、[作者仓库](https://github.com/Intellindust-AI-Lab/SUREPlus) |

本次文献查询覆盖上述原论文与作者来源，最近先例检索的范围仍有限。检索命中 DARTS 等相关几何训练工作，但直接 PDF 获取返回 403，尚未完整核查。原论文的成果大小保持各自数据集与指标定义。本项目当前证据来自 CIFAR-10、历史 CINIC/STL 和固定受扰评价。[DARTS 作者来源](https://mentis.info/publications/darts-distance-aware-robust-training-for-selective-classification/)

## 首选候选的具体训练目标

从 Train 的原图生成普通弱增强 x_w 和保留类别语义的受扰视图 x_a，均使用同一真标签 y。受扰强度、类型和随机种子需在实验前固定，并检查真实输入是否保留语义。使用单一十类模型前向取得 logits z_w、z_a，经 softmax 得到类别概率 p_w、p_a，定义 s_v=max_k p_v(k) 和正确性 c_v=1[argmax_k p_v(k)=y]，正确性标记在反向传播中停止梯度。

在 SURE 总损失上增加受扰 CE 和按正确性定向的配对排序，探索目标为

```text
L = L_SURE + alpha * CE(z_a, y) + beta * L_pair
L_pair = mean_i |c_w-c_a| * max(0, m - (c_w-c_a)*(s_w-s_a))
```

c_w 与 c_a 不同时，排序方向由正确视图决定。弱视图预测错误而受扰视图正确时，方向反转。两视图正确性相同时，配对项为零。该目标是拟议的 CRL 跨视图适配，需要检验足够有效配对、0/1 标记噪声及对主分类器的影响。跨图片 CRL 已约束一部分正确与错误的排序，后续消融应同时比较同图配对与普通跨图配对，检验结构带来的增量。[原始 CRL](https://proceedings.mlr.press/v119/moon20a.html)、[RankMixup 的跨视图先例](https://arxiv.org/html/2308.11990#S3)

这里的贡献假设是，保留类别的配对受扰监督加正确性定向排序，可以改善扰动下的分类和 90% 覆盖率风险。alpha、beta、margin 和启用时机尚未固定。建议让新增配对目标的 SAM 两步复用本批弱/受扰视图及第一步停止梯度的正确性标记，每步重新计算可微置信度。原 RegMixup 的两步独立抽样继续按当前配方执行。正确性记录在两步结束后更新一次，并保存视图 RNG 与恢复状态。受扰前向带来的 BatchNorm 更新行为及 SWA 的 Train-only 重算策略也需固定。上述为候选的新实验决定。[现有 SAM、SWA 和恢复实现](../../src/sure_training.py)

推理只输入当前图片，使用该候选分类器的十类答案和 MSP 排序。按设计推理包含一次主模型前向，实际训练时间与推理成本待测。候选训练阶段增加受扰视图的前向与反向。

### 必要的增量对照

| 实验项 | 增加的机制 | 要验证的问题 |
| --- | --- | --- |
| 当前 SURE | 第十六轮固定完整配方 | 同 seed 质量参照 |
| SURE + 受扰 CE | 相同标签的配对受扰监督 | 分类鲁棒性本身带来多少收益 |
| SURE + 受扰 CE + 普通 JSD | 普通概率一致性 | 已有一致性机制能达到的效果 |
| SURE + 受扰 CE + 弱视图高置信排序 | 同样受扰视图，预设弱视图置信度更高 | 与 RankMixup 思路接近的固定次序对照 |
| SURE + 受扰 CE + 正确性定向跨视图排序 | 首选候选 | 正确性决定方向是否提供增量 |
| 同样正确性目标的跨图片排序 | 用当前批次正确/错误标记做普通跨图配对 | 同图配对结构是否提供增量 |

增强视图和训练步数应在可比项中对齐，记录额外前向、有效配对比例及梯度范数。两 seed 初筛的主要参照应为当前 SURE，同时检查新增排序相对仅受扰 CE 的增量。收益幅度由实测决定。

## 次选候选的训练目标

参考 SelectiveNet，在 SURE 表示上接一个小型 sigmoid 选择头 g(h)，以同一分类器的普通与受扰预测优化选择风险和覆盖率约束。每视图的探索目标为

```text
L_select = sum_i g_i * CE_i / sum_i g_i
           + lambda * max(0, 0.90 - mean_i g_i)^2
L = L_SURE + alpha * mean_view L_select
```

全样本 SURE 损失继续为每张 Train 图片提供分类监督。该两头适配与原 SelectiveNet 三头设计的差异需要在实现时记录，主分类器也会改变。训练中的 CE 使用 logits，选择头权重需要梯度，真标签仅参与 Train 监督。需要对照同型 BCE 正确性头、TCP 头，以及同一个训练完分类器的 MSP 排序。后者检验增量来自训练后的分类器还是选择分支。选择头输出是否校准需要另外测量。[SelectiveNet 原方法](https://proceedings.mlr.press/v97/geifman19a.html)、[Towards Better Selective Classification](https://arxiv.org/html/2206.09034v3#S4)

次选增加共享小头的参数和推理计算，成本尚未实测。先完成首选的增量判断再决定是否实施次选，以控制候选数量。

## 开发与确认安排

1. 首轮在现有近重复组隔离的 Train/Validation 上用 seed 142、242 开发，所有增强来自 Train，SWA BatchNorm 仅使用 Train。比较 checkpoint 的规则需在开训前固定，首轮可沿用最早最高干净 Validation accuracy。
2. 开发扩展可沿用工程幅度门槛，但参照改为当前同 seed SURE。候选平均 M 至少降低 0.20 pp、干净 accuracy 平均下降至多 0.10 pp 后，再考虑 seed 342、442、542。该门槛是本记录的建议，待新协议固定。
3. 首选和普通受扰 CE 的差值、每 seed 的值与区间共同决定新增排序是否有增量。通过扩展只说明候选整体值得补测。
4. 各方法用自己的最终答案生成错误，分别按 ceil(coverage*N) 计算接受集合，同时报告 accuracy、risk@80/90/95、AURC、Excess-AURC、高置信错误及有效配对比例。Excess-AURC 定义采用本记录的离散 oracle。
5. 历史 CINIC/STL 和已分析的高斯噪声条件已影响本轮候选设计，后续报告继续称历史比较。新的扰动家族或独立图片需先核查来源、类别映射与近重复，冻结配置和确认协议后评价。
6. 新实验的配置、视图种子、训练曲线、权重、原始 logits、接受集合、成本和失败记录按仓库现有结构保存。确定执行后再创建独立轮次的计划及代码入口。

## 诊断复算方式

以下片段从已有保存数组复算每视图的 risk@90、AURC 和离散 Excess-AURC。普通 MSP 使用 `class_probabilities`，SURE 从 `sure-logits.npz` 的 `logits` 做 float64 softmax。固定 p=2 后处理使用 `confidence = z.max(-1) / np.linalg.norm(z, axis=-1)`，按每视图独立排序，然后取两个视图的 risk@90 平均。读取前用各阶段 `summary.json` 中的 `manifest_sha256` 核验 manifest，再用 manifest 所列 SHA-256 核验 NPZ。[原始评价目录](../../outputs/experiments/round16/runs/comparison-20261126/evaluation/)

```python
import hashlib
import math
import numpy as np

# ids、targets 为 [N]，probability 为单视图 [N, 10]。
# probability 可由 logits 按 float64 softmax 生成。
def diagnose(ids, targets, probability, confidence):
    predictions = probability.argmax(axis=1)
    errors = predictions != targets
    n = len(ids)
    keys = np.array([
        hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest()
        for i in ids
    ])
    order = np.lexsort((keys, -confidence))
    accepted = order[:math.ceil(0.9 * n)]
    curve = errors[order].cumsum(dtype=np.int64) / np.arange(1, n + 1)
    error_count = int(errors.sum())
    correct_count = n - error_count
    oracle = np.concatenate((
        np.zeros(correct_count),
        np.arange(1, error_count + 1) / np.arange(correct_count + 1, n + 1),
    ))
    return {
        'accuracy': float((~errors).mean()),
        'risk_at_90': float(errors[accepted].mean()),
        'aurc': float(curve.mean()),
        'excess_aurc': float(curve.mean() - oracle.mean()),
    }
```

以 `cifar-clean` 的两个实际视图，以及 `gaussian_noise-1`、`gaussian_noise-3` 的一个实际视图，对 seed 142、242、342、442、542 分别运行。诊断中高斯噪声的重复槽位只取一次，表格按 seed 等权平均。源标签来自已通过 manifest 校验的 `outputs/experiments/round14/runs/sources-20261121/cifar-origins.npz`，按保存的 IDs 索引对齐。后处理开发诊断使用同目录的 `cinic-train-included.json` 核验原图 ID 与类别。[数据来源目录](../../outputs/experiments/round14/runs/sources-20261121/)

## 本次核验范围

本次完成原论文和作者来源核查、现有源码阅读、45 份 NPZ／15 个阶段与源 CIFAR 标签的独立复算，以及两 seed 历史开发 logits 的固定后处理诊断。Excess-AURC 区间、候选损失实现、候选短训练和正式训练均待执行。research 技能要求的隔离后台核查因工具参数解析错误未成功启动，本次由主代理直接完成原文核查。SURE+ 的 README 与论文在 F-SAM 描述上的差异保留于本记录，正式实现前继续核对源码。
